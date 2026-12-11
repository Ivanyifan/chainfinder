import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from chainfinder import pipeline
from chainfinder.engine import SearchEngine, build_passages
from chainfinder.llm_runner import (
    ModelAPIError,
    ModelConfigError,
    ModelInvalidJSONError,
    ModelRefusalError,
    ModelTimeoutError,
    call_model as runner_call_model,
    execute_jobs as runner_execute_jobs,
)
from chainfinder.retrieval_eval import retrieve_ranked_documents
from chainfinder.server import Application
from student_tasks import model_runner_todo, relation_view_todo, retrieval_eval_todo


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_sample_project(root: Path) -> Path:
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "pipeline" / "prompts").mkdir(parents=True, exist_ok=True)
    (root / "pipeline" / "schemas").mkdir(parents=True, exist_ok=True)

    for rel in (
        "pipeline/prompts/extract.md",
        "pipeline/prompts/verify.md",
        "pipeline/prompts/relevance.md",
        "pipeline/schemas/extraction.schema.json",
        "pipeline/schemas/verification.schema.json",
        "pipeline/schemas/relevance.schema.json",
    ):
        (root / rel).write_bytes((PROJECT_ROOT / rel).read_bytes())

    corpus = [
        {
            "id": "doc_order",
            "title": "GridForge receives transformer order",
            "url": "https://example.com/gridforge-order",
            "published_date": "2025-03-28",
            "company": "GridForge",
            "source_type": "official_announcement",
            "accessed_at": "2026-11-22T00:00:00+00:00",
            "text": (
                "GridForge received an order from Prairie Grid Utility to supply transformers. "
                "Delivery is planned for 2028.\n\n"
                "Additional substation maintenance background without new contracts."
            ),
        },
        {
            "id": "doc_proposed",
            "title": "VoltCore explores turbine memorandum",
            "url": "https://example.com/voltcore-proposed",
            "published_date": "2025-04-10",
            "company": "VoltCore",
            "source_type": "official_announcement",
            "accessed_at": "2026-11-22T00:00:00+00:00",
            "text": "VoltCore proposed to supply gas turbines to Prairie Grid Utility under a tentative plan.",
        },
    ]
    entities = [
        {"name": "GridForge", "aliases": ["GridForge Inc."]},
        {"name": "Prairie Grid Utility", "aliases": ["Prairie Grid"]},
        {"name": "VoltCore", "aliases": []},
    ]
    config = {
        "pipeline_version": "1.0",
        "annotation_mode": "llm_only",
        "run_id": "test-run-001",
        "corpus_path": "data/corpus.json",
        "entities_path": "data/entities.json",
        "runs_dir": "pipeline/runs",
        "chunking": {"max_words": 180, "overlap_words": 25},
        "retrieval": {
            "pooling": "union_for_development_pilot",
            "methods": ["bm25", "tfidf"],
            "top_k": 5,
            "seeds": [
                {"id": "s1", "query": "transformers GridForge", "company": None},
                {"id": "s2", "query": "gas turbines VoltCore", "company": None},
            ],
        },
        "extraction": {"unit": "retrieved_passages", "max_characters": 40000, "temperature": 0},
        "verification": {"blind_to_extractor_rationale": True, "require_exact_evidence": True},
        "models": {
            "extractor": {"provider": "openai", "model": "gpt-test-extract"},
            "verifier": {"provider": "anthropic", "model": "claude-test-verify"},
        },
        "execution": {"network_enabled": False, "max_model_calls": 20, "max_retries": 2},
    }
    (root / "data" / "corpus.json").write_text(json.dumps(corpus), encoding="utf-8")
    (root / "data" / "entities.json").write_text(json.dumps(entities), encoding="utf-8")
    cfg_path = root / "pipeline" / "config.json"
    cfg_path.write_text(json.dumps(config), encoding="utf-8")
    return cfg_path


class ModelRunnerTests(unittest.TestCase):
    def test_cache_key_stability_and_candidate_sensitivity(self):
        schema = {"type": "object", "required": ["verdict"]}
        prompt = "Verify relation."
        cfg = {"provider": "openai", "model": "gpt-4.1-2025-04-14", "role": "verifier"}
        job_a = {
            "job_id": "d1:r0000:verify",
            "stage": "verify",
            "doc_id": "d1",
            "candidate_id": "d1:r0000",
            "input": {
                "document": {"metadata": {"url": "https://example.com/a"}, "text": "GridForge supplies Prairie."},
                "candidate": {
                    "supplier": "GridForge",
                    "customer": "Prairie Grid Utility",
                    "relation_type": "supply",
                    "event_status": "announced_order",
                    "product": "transformers",
                    "evidence_quote": "GridForge supplies Prairie.",
                },
            },
        }
        job_b = json.loads(json.dumps(job_a))
        job_b["input"]["candidate"]["event_status"] = "completed_delivery"

        key_1 = model_runner_todo.make_cache_key(job_a, cfg, prompt, schema)
        key_2 = model_runner_todo.make_cache_key(job_a, {**cfg, "api_key": "secret-should-not-matter"}, prompt, schema)
        key_3 = model_runner_todo.make_cache_key(job_b, cfg, prompt, schema)
        key_4 = model_runner_todo.make_cache_key(job_a, {**cfg, "model": "gpt-4.1-mini"}, prompt, schema)

        self.assertEqual(key_1, key_2)
        self.assertNotEqual(key_1, key_3)
        self.assertNotEqual(key_1, key_4)

    def test_call_model_providers_and_error_separation(self):
        job = {"job_id": "j1", "stage": "extract", "input": {"document": {"text": "hello"}}}
        schema = {"type": "object", "required": ["relations"]}
        secret = "sk-very-secret-test-key-999"

        def ok_openai(url, headers, payload, timeout):
            self.assertEqual(headers["Authorization"], f"Bearer {secret}")
            return 200, {
                "model": "gpt-4.1-2025-04-14",
                "choices": [{"message": {"content": '{"relations": []}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
            }

        res = runner_call_model(job, {"provider": "openai", "model": "gpt-4.1"}, "prompt", schema, secret, http_post=ok_openai)
        self.assertEqual(res["output"], {"relations": []})
        self.assertEqual(res["model_id"], "openai/gpt-4.1-2025-04-14")
        self.assertEqual(res["usage"]["total_tokens"], 17)
        self.assertNotIn(secret, json.dumps(res))

        def ok_anthropic(url, headers, payload, timeout):
            self.assertEqual(headers["x-api-key"], secret)
            return 200, {
                "model": "claude-sonnet-4",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": '```json\n{"relations": []}\n```'}],
                "usage": {"input_tokens": 10, "output_tokens": 4},
            }

        res_a = runner_call_model(job, {"provider": "anthropic", "model": "claude-sonnet-4"}, "prompt", schema, secret, http_post=ok_anthropic)
        self.assertEqual(res_a["output"], {"relations": []})
        self.assertEqual(res_a["usage"]["total_tokens"], 14)

        def ok_gemini(url, headers, payload, timeout):
            self.assertEqual(headers["x-goog-api-key"], secret)
            self.assertNotIn(secret, url)
            return 200, {
                "modelVersion": "gemini-2.5-flash",
                "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": '{"relations": []}'}]}}],
                "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 3, "totalTokenCount": 11},
            }

        res_g = runner_call_model(job, {"provider": "gemini", "model": "gemini-2.5-flash"}, "prompt", schema, secret, http_post=ok_gemini)
        self.assertEqual(res_g["output"], {"relations": []})
        self.assertEqual(res_g["usage"]["total_tokens"], 11)

        with self.assertRaises(ModelInvalidJSONError):
            runner_call_model(
                job, {"provider": "openai", "model": "m"}, "prompt", schema, secret,
                http_post=lambda u, h, p, t: (200, {"choices": [{"message": {"content": "not json"}}]}),
            )

        with self.assertRaises(ModelRefusalError):
            runner_call_model(
                job, {"provider": "openai", "model": "m"}, "prompt", schema, secret,
                http_post=lambda u, h, p, t: (200, {"choices": [{"message": {"refusal": "cannot comply"}}]}),
            )

        with self.assertRaises(ModelTimeoutError):
            def raise_timeout(u, h, p, t):
                raise ModelTimeoutError("timed out")
            runner_call_model(job, {"provider": "openai", "model": "m"}, "prompt", schema, secret, http_post=raise_timeout)

        with self.assertRaises(ModelAPIError) as caught:
            def raise_api(u, h, p, t):
                raise ModelAPIError(f"bad key {secret}", status_code=401, retryable=False)
            runner_call_model(job, {"provider": "openai", "model": "m"}, "prompt", schema, secret, http_post=raise_api)
        self.assertNotIn(secret, str(caught.exception))

        with self.assertRaises(ModelConfigError):
            runner_call_model(job, {"provider": "openai", "model": "m"}, "prompt", schema, "")

    def test_execute_jobs_cache_timeout_budget_and_end_to_end_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = _make_sample_project(root)
            prep = pipeline.prepare(cfg_path, project_root=root)
            run_dir = Path(prep["run_dir"])
            secret = "sk-never-save-this-secret"

            call_count = {"extract": 0, "verify": 0}

            def fake_extract_caller(job, cfg, prompt, schema, api_key):
                call_count["extract"] += 1
                self.assertEqual(api_key, secret)
                if job["doc_id"] == "doc_order":
                    return {
                        "model_id": "openai/gpt-test-extract",
                        "output": {
                            "relations": [{
                                "supplier": "GridForge",
                                "customer": "Prairie Grid Utility",
                                "relation_type": "supply",
                                "event_status": "announced_order",
                                "product": "transformers",
                                "evidence_quote": "GridForge received an order from Prairie Grid Utility to supply transformers.",
                            }]
                        },
                        "raw_response": {"ok": True},
                        "usage": {"input_tokens": 100, "output_tokens": 30, "total_tokens": 130},
                    }
                return {
                    "model_id": "openai/gpt-test-extract",
                    "output": {
                        "relations": [{
                            "supplier": "VoltCore",
                            "customer": "Prairie Grid Utility",
                            "relation_type": "supply",
                            "event_status": "proposed",
                            "product": "gas turbines",
                            "evidence_quote": "VoltCore proposed to supply gas turbines to Prairie Grid Utility under a tentative plan.",
                        }]
                    },
                    "raw_response": {"ok": True},
                    "usage": {"input_tokens": 80, "output_tokens": 25, "total_tokens": 105},
                }

            with mock.patch.dict(os.environ, {"OPENAI_API_KEY": secret}, clear=False):
                summary1 = runner_execute_jobs(
                    run_dir, "extract_jobs.jsonl", "extractor_responses.jsonl",
                    "extractor", {"provider": "openai", "model": "gpt-test-extract"},
                    {"max_calls": 10, "max_retries": 1, "retry_backoff_seconds": 0},
                    caller=fake_extract_caller,
                )
            self.assertEqual(summary1["status"], "complete")
            self.assertTrue(summary1["response_file_written"])
            self.assertEqual(call_count["extract"], 2)

            resp_lines = (run_dir / "extractor_responses.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(resp_lines), 2)
            for line in resp_lines:
                obj = json.loads(line)
                self.assertEqual(set(obj.keys()), {"job_id", "model_id", "output"})

            for path in run_dir.rglob("*"):
                if path.is_file():
                    self.assertNotIn(secret, path.read_text(encoding="utf-8", errors="ignore"))

            summary_cached = runner_execute_jobs(
                run_dir, "extract_jobs.jsonl", "extractor_responses_cached.jsonl",
                "extractor", {"provider": "openai", "model": "gpt-test-extract"},
                {"max_calls": 10, "max_retries": 0, "retry_backoff_seconds": 0},
                caller=fake_extract_caller,
            )
            self.assertEqual(summary_cached["status"], "complete")
            self.assertEqual(summary_cached["cache_hits"], 2)
            self.assertEqual(summary_cached["api_calls"], 0)
            self.assertEqual(call_count["extract"], 2)

            pipeline.import_extractions(run_dir, run_dir / "extractor_responses.jsonl")

            def timeout_caller(job, cfg, prompt, schema, api_key):
                raise ModelTimeoutError("request timed out")

            with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": secret}, clear=False):
                failed_summary = runner_execute_jobs(
                    run_dir, "verify_jobs.jsonl", "verifier_responses_failed.jsonl",
                    "verifier", {"provider": "anthropic", "model": "claude-test-verify"},
                    {"max_calls": 10, "max_retries": 1, "retry_backoff_seconds": 0},
                    caller=timeout_caller,
                    sleep_fn=lambda _: None,
                )
            self.assertEqual(failed_summary["status"], "failed")
            self.assertFalse(failed_summary["response_file_written"])
            self.assertFalse((run_dir / "verifier_responses_failed.jsonl").exists())
            self.assertTrue(all(err["error_type"] == "timeout" for err in failed_summary["errors"]))

            def fake_verify_caller(job, cfg, prompt, schema, api_key):
                call_count["verify"] += 1
                cand = job["input"]["candidate"]
                return {
                    "model_id": "anthropic/claude-test-verify",
                    "output": {
                        "verdict": "supported",
                        "direction_correct": True,
                        "event_status_supported": True,
                        "evidence_quote": cand["evidence_quote"],
                        "reason": "Quote directly establishes supplier, customer, and event status.",
                    },
                    "raw_response": {"ok": True},
                    "usage": {"input_tokens": 90, "output_tokens": 20, "total_tokens": 110},
                }

            with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": secret}, clear=False):
                verify_summary = runner_execute_jobs(
                    run_dir, "verify_jobs.jsonl", "verifier_responses.jsonl",
                    "verifier", {"provider": "anthropic", "model": "claude-test-verify"},
                    {"max_calls": 10, "max_retries": 1, "retry_backoff_seconds": 0},
                    caller=fake_verify_caller,
                )
            self.assertEqual(verify_summary["status"], "complete")
            final_status = pipeline.import_verifications(run_dir, run_dir / "verifier_responses.jsonl")
            self.assertEqual(final_status["status"], "complete")
            self.assertEqual(final_status["counts"]["machine_relations"], 1)
            self.assertEqual(final_status["counts"]["quarantined"], 1)


class RelationViewTests(unittest.TestCase):
    def _build_completed_run(self, root: Path, empty_relations: bool = False) -> Path:
        cfg_path = _make_sample_project(root)
        prep = pipeline.prepare(cfg_path, project_root=root)
        run_dir = Path(prep["run_dir"])

        if empty_relations:
            ext_rows = [
                {"job_id": "doc_order:extract", "model_id": "openai/m1", "output": {"relations": []}},
                {"job_id": "doc_proposed:extract", "model_id": "openai/m1", "output": {"relations": []}},
            ]
            (run_dir / "ext.jsonl").write_text("\n".join(json.dumps(r) for r in ext_rows) + "\n", encoding="utf-8")
            pipeline.import_extractions(run_dir, run_dir / "ext.jsonl")
            (run_dir / "ver.jsonl").write_text("", encoding="utf-8")
            pipeline.import_verifications(run_dir, run_dir / "ver.jsonl")
            return run_dir

        ext_rows = [
            {
                "job_id": "doc_order:extract",
                "model_id": "openai/m1",
                "output": {
                    "relations": [{
                        "supplier": "GridForge",
                        "customer": "Prairie Grid Utility",
                        "relation_type": "supply",
                        "event_status": "announced_order",
                        "product": "transformers",
                        "evidence_quote": "GridForge received an order from Prairie Grid Utility to supply transformers.",
                    }]
                },
            },
            {
                "job_id": "doc_proposed:extract",
                "model_id": "openai/m1",
                "output": {"relations": []},
            },
        ]
        (run_dir / "ext.jsonl").write_text("\n".join(json.dumps(r) for r in ext_rows) + "\n", encoding="utf-8")
        pipeline.import_extractions(run_dir, run_dir / "ext.jsonl")
        ver_rows = [{
            "job_id": "doc_order:r0000:verify",
            "model_id": "anthropic/v1",
            "output": {
                "verdict": "supported",
                "direction_correct": True,
                "event_status_supported": True,
                "evidence_quote": "GridForge received an order from Prairie Grid Utility to supply transformers.",
                "reason": "Order is explicitly stated.",
            },
        }]
        (run_dir / "ver.jsonl").write_text("\n".join(json.dumps(r) for r in ver_rows) + "\n", encoding="utf-8")
        pipeline.import_verifications(run_dir, run_dir / "ver.jsonl")
        return run_dir

    def test_load_run_results_distinguishes_all_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            root_incomplete = Path(tmp) / "inc"
            cfg = _make_sample_project(root_incomplete)
            prep = pipeline.prepare(cfg, project_root=root_incomplete)
            incomplete_data = relation_view_todo.load_run_results(prep["run_dir"])
            self.assertEqual(incomplete_data["state"], "incomplete")
            self.assertEqual(incomplete_data["machine_relations"], [])

            root_empty = Path(tmp) / "emp"
            empty_dir = self._build_completed_run(root_empty, empty_relations=True)
            empty_data = relation_view_todo.load_run_results(empty_dir)
            self.assertEqual(empty_data["state"], "complete_empty")
            self.assertEqual(empty_data["machine_relations"], [])

            root_ok = Path(tmp) / "ok"
            ok_dir = self._build_completed_run(root_ok, empty_relations=False)
            ok_data = relation_view_todo.load_run_results(ok_dir)
            self.assertEqual(ok_data["state"], "complete")
            self.assertEqual(len(ok_data["machine_relations"]), 1)

            (ok_dir / "machine_relations.json").write_text("[]", encoding="utf-8")
            failed_data = relation_view_todo.load_run_results(ok_dir)
            self.assertEqual(failed_data["state"], "failed")
            self.assertFalse(failed_data["integrity_ok"])

    def test_cards_and_passage_scoped_attachment_and_server_integration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = self._build_completed_run(root, empty_relations=False)
            loaded = relation_view_todo.load_run_results(run_dir)

            mutated_rel = json.loads(json.dumps(loaded["machine_relations"]))
            mutated_rel[0]["provenance"]["url"] = "https://hallucinated.invalid/fake"
            cards = relation_view_todo.make_relation_cards(mutated_rel, loaded["documents"])
            self.assertEqual(len(cards), 1)
            card = cards[0]
            self.assertEqual(card["source_url"], "https://example.com/gridforge-order")
            self.assertEqual(card["published_date"], "2025-03-28")
            self.assertEqual(card["event_status"], "announced_order")
            self.assertNotEqual(card["event_status"], "completed_delivery")
            self.assertEqual(card["extractor_model_id"], "openai/m1")
            self.assertEqual(card["verifier_model_id"], "anthropic/v1")

            passages_doc_order = [p for p in loaded["passages"] if p["doc_id"] == "doc_order"]
            self.assertEqual(len(passages_doc_order), 2)
            original_copy = json.loads(json.dumps(passages_doc_order))
            attached = relation_view_todo.attach_cards_to_hits(passages_doc_order, cards)
            self.assertEqual(passages_doc_order, original_copy)
            self.assertEqual(len(attached[0]["relations"]), 1)
            self.assertEqual(len(attached[1]["relations"]), 0)
            self.assertEqual(attached[1]["other_document_relations_count"], 1)

            app = Application.from_run(run_dir)
            st = app.status()
            self.assertEqual(st["relation_mode"], "llm_run")
            self.assertEqual(st["llm_run"]["state"], "complete")
            resp = app.search({"q": ["transformers"], "company": ["GridForge"], "relation": ["downstream"]})
            self.assertEqual(resp["relation_mode"], "llm_run")
            self.assertEqual(resp["total_returned"], 1)
            self.assertEqual(resp["results"][0]["relations"][0]["verification_status"], "llm_supported")


class RetrievalEvalTests(unittest.TestCase):
    def test_acceptance_cases_metric_examples(self):
        cases = json.loads((PROJECT_ROOT / "student_tasks" / "acceptance_cases.json").read_text(encoding="utf-8"))
        for case in cases["metric_examples"]:
            with self.subTest(case=case["name"]):
                result = retrieval_eval_todo.score_query(case["document_ids"], case["judgments"])
                exp = case["expected"]
                if exp["p_at_5"] is None:
                    self.assertIsNone(result["p_at_5"])
                    self.assertFalse(result["p_at_5_eligible"])
                else:
                    self.assertAlmostEqual(result["p_at_5"], exp["p_at_5"])
                    self.assertTrue(result["p_at_5_eligible"])
                if exp["mrr_at_10"] is None:
                    self.assertIsNone(result["mrr_at_10"])
                    self.assertFalse(result["mrr_at_10_eligible"])
                else:
                    self.assertAlmostEqual(result["mrr_at_10"], exp["mrr_at_10"])
                    self.assertTrue(result["mrr_at_10_eligible"])

    def test_rank_documents_tie_breaking_and_deep_dedup(self):
        hits = []
        for i in range(12):
            hits.append({"id": f"doc_dup:p{i:04d}", "doc_id": "doc_dup", "score": 10.0 - i * 0.1})
        for i in range(1, 11):
            hits.append({"id": f"doc_{i:02d}:p0000", "doc_id": f"doc_{i:02d}", "score": 5.0 if i <= 2 else 4.0 - i * 0.1})

        ranked = retrieval_eval_todo.rank_documents(hits, limit=10)
        self.assertEqual(len(ranked), 10)
        self.assertEqual(ranked[0]["doc_id"], "doc_dup")
        self.assertEqual(ranked[0]["score"], 10.0)
        self.assertEqual(ranked[1]["doc_id"], "doc_01")
        self.assertEqual(ranked[2]["doc_id"], "doc_02")

        docs = [
            {"id": f"d{i}", "title": f"T{i}", "text": ("transformer " * 220) if i == 0 else "transformer supply"}
            for i in range(12)
        ]
        passages = build_passages(docs, max_words=20, overlap_words=2)
        engine = SearchEngine(passages, [])
        deep_ranked = retrieve_ranked_documents(engine, "transformer", method="bm25", limit=10)
        self.assertEqual(len(deep_ranked), 10)
        self.assertEqual(len({r["doc_id"] for r in deep_ranked}), 10)

    def test_blind_judgment_pool_hides_methods_ranks_and_notes(self):
        documents = [
            {
                "id": f"d{i}",
                "title": f"Doc {i}",
                "text": f"Official body {i}",
                "published_date": "2025-01-01",
                "url": f"https://example.com/{i}",
                "notes": "SECRET RESEARCH NOTE",
                "expected_supplier": "LEAKED_SUPPLIER",
            }
            for i in range(15)
        ]
        rankings = {
            "bm25": [{"doc_id": f"d{i}", "score": 10 - i} for i in range(12)],
            "tfidf": [{"doc_id": f"d{i}", "score": 10 - i} for i in range(5, 15)],
        }
        query = {
            "query_id": "main01",
            "query_text": "power transformers",
            "expected_supplier": "SHOULD_NOT_LEAK",
            "notes": "SHOULD_NOT_LEAK",
        }
        pool1 = retrieval_eval_todo.build_blind_judgment_pool(query, rankings, documents, seed=410)
        pool2 = retrieval_eval_todo.build_blind_judgment_pool(query, rankings, documents, seed=410)
        self.assertEqual(pool1, pool2)
        self.assertEqual(len(pool1), 15)
        self.assertEqual(len({job["doc_id"] for job in pool1}), 15)
        for job in pool1:
            serialized = json.dumps(job["input"])
            self.assertNotIn("bm25", serialized)
            self.assertNotIn("tfidf", serialized)
            self.assertNotIn("SECRET RESEARCH NOTE", serialized)
            self.assertNotIn("LEAKED_SUPPLIER", serialized)
            self.assertNotIn("SHOULD_NOT_LEAK", serialized)
            self.assertEqual(job["input"]["label_granularity"], "document")

    def test_paired_summary_intersection_and_empty_samples(self):
        per_query = [
            {
                "query_id": "q1",
                "bm25": retrieval_eval_todo.score_query(["a", "b", "c", "d", "e"], {"a": 1, "b": 0, "c": 0, "d": 0, "e": 0}),
                "tfidf": retrieval_eval_todo.score_query(["b", "a", "c", "d", "e"], {"a": 1, "b": 0, "c": 0, "d": 0, "e": 0}),
            },
            {
                "query_id": "q2",
                "bm25": retrieval_eval_todo.score_query(["a", "b", "c", "d", "e"], {"a": 1, "b": 1, "c": 0, "d": 0, "e": 0}),
                "tfidf": retrieval_eval_todo.score_query(["a", "x", "c", "d", "e"], {"a": 1, "x": None, "c": 0, "d": 0, "e": 0}),
            },
        ]
        summary = retrieval_eval_todo.summarize_paired_results(per_query)
        self.assertEqual(summary["total_queries"], 2)
        mrr = summary["metrics"]["mrr_at_10"]
        self.assertEqual(mrr["paired_eligible_count"], 1)
        self.assertEqual(mrr["paired_unknown_count"], 1)
        self.assertAlmostEqual(mrr["paired_means"]["bm25"], 1.0)
        self.assertAlmostEqual(mrr["paired_means"]["tfidf"], 0.5)
        self.assertEqual(mrr["per_method"]["bm25"]["eligible_count"], 2)
        self.assertEqual(mrr["per_method"]["tfidf"]["eligible_count"], 1)

        empty_summary = retrieval_eval_todo.summarize_paired_results([])
        self.assertIsNone(empty_summary["metrics"]["p_at_5"]["paired_means"]["bm25"])
        self.assertEqual(empty_summary["metrics"]["p_at_5"]["paired_means_display"]["bm25"], "N/A")


if __name__ == "__main__":
    unittest.main()
