"""Synthetic fixtures only: these tests do not simulate real LLM execution."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from chainfinder.pipeline import import_extractions, import_verifications, prepare, status


class OfflinePipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        for name in ("data", "pipeline/prompts", "pipeline/schemas"):
            (self.root / name).mkdir(parents=True)
        self.text = "SYNTHETIC TEST FIXTURE. Acme received an order from Beta for transformers."
        self.document = {
            "id": "synthetic", "text": self.text, "title": "SYNTHETIC TEST FIXTURE",
            "url": "https://example.invalid/synthetic", "company": "Acme",
            "source_type": "synthetic_test_fixture", "published_date": "2026-01-01",
            "accessed_at": "2026-10-22", "expected_supplier": "DO NOT LEAK",
        }
        self.write_json("data/corpus.json", [self.document])
        self.write_json("data/entities.json", [{"name": "Acme", "aliases": []}, {"name": "Beta", "aliases": []}])
        for name in ("extract", "verify"):
            (self.root / f"pipeline/prompts/{name}.md").write_text("Synthetic test prompt only.", encoding="utf-8")
        for name in ("extraction", "verification"):
            self.write_json(f"pipeline/schemas/{name}.schema.json", {"type": "object"})
        self.config = {
            "run_id": "synthetic-test", "corpus_path": "data/corpus.json",
            "entities_path": "data/entities.json", "runs_dir": "pipeline/runs",
            "execution": {"network_enabled": False},
            "retrieval": {
                "methods": ["bm25", "tfidf"], "top_k": 1,
                "seeds": [{"id": "transformer-query", "query": "transformers", "company": None}],
            },
            "models": {"extractor": {"model": None}, "verifier": {"model": None}},
        }
        self.write_json("pipeline/config.json", self.config)
        prepare(Path("pipeline/config.json"), project_root=self.root)
        self.run = self.root / "pipeline/runs/synthetic-test"
        self.relation = {
            "supplier": "Acme", "customer": "Beta", "relation_type": "supply",
            "event_status": "announced_order", "product": "transformers",
            "evidence_quote": "Acme received an order from Beta for transformers.",
        }
        self.extract_response = {
            "job_id": "synthetic:extract", "model_id": "synthetic-fixture-model-not-a-real-call",
            "output": {"relations": [self.relation]},
        }
        self.verify_response = {
            "job_id": "synthetic:r0000:verify", "model_id": "synthetic-fixture-verifier-not-a-real-call",
            "output": {
                "verdict": "supported", "direction_correct": True, "event_status_supported": True,
                "evidence_quote": self.relation["evidence_quote"], "reason": "Synthetic fixture explicitly states the order.",
            },
        }

    def write_json(self, path, value):
        (self.root / path).write_text(json.dumps(value), encoding="utf-8")

    def responses(self, rows, name="responses.jsonl"):
        path = self.root / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def test_synthetic_end_to_end_preserves_provenance_and_machine_labels(self):
        state = status(self.run)
        self.assertTrue(state["integrity_ok"])
        self.assertEqual(state["model_configuration_status"], "pending")
        self.assertFalse(state["stages"]["extraction"]["all_artifacts_present"])
        frozen_config = json.loads((self.run / "config.json").read_text())
        self.assertEqual(frozen_config["run_id"], "synthetic-test")
        self.assertEqual(frozen_config["execution"]["max_model_calls"], 100)
        self.assertEqual(frozen_config["execution"]["max_retries"], 2)
        self.assertIn("config.json", json.loads((self.run / "manifest.json").read_text())["artifacts"])
        job = json.loads((self.run / "extract_jobs.jsonl").read_text())
        self.assertNotIn("expected_supplier", job["input"]["document"]["metadata"])
        self.assertEqual(job["input"]["document"]["context_scope"], "retrieved_passages")
        import_extractions(self.run, self.responses([self.extract_response]))
        verify_job = json.loads((self.run / "verify_jobs.jsonl").read_text())
        self.assertNotIn("extraction", verify_job["input"]["candidate"])
        self.assertNotIn("confidence", verify_job["input"]["candidate"])
        final = import_verifications(self.run, self.responses([self.verify_response], "verify.jsonl"))
        self.assertEqual(final["counts"]["machine_relations"], 1)
        self.assertTrue(final["integrity_ok"])
        row = json.loads((self.run / "machine_relations.json").read_text())[0]
        self.assertEqual(row["label_source"], "llm")
        self.assertEqual(row["verification_status"], "llm_supported")
        self.assertEqual(row["candidate_id"], "synthetic:r0000")
        provenance = row["provenance"]
        self.assertEqual(self.text[provenance["char_start"]:provenance["char_end"]], self.relation["evidence_quote"])
        self.assertEqual(provenance["passage_ids"], ["synthetic:p0000"])

    def test_mock_response_identity_is_preserved_without_mock_config(self):
        self.extract_response['model_id'] = 'mock/test-extractor'
        self.verify_response['model_id'] = 'mock/test-verifier'
        import_extractions(self.run, self.responses([self.extract_response]))
        final = import_verifications(self.run, self.responses([self.verify_response], 'verify.jsonl'))
        row = json.loads((self.run / 'machine_relations.json').read_text())[0]
        self.assertEqual(row['label_source'], 'mock')
        self.assertEqual(row['verification_status'], 'mock_supported')
        self.assertTrue(final['simulation'])
        self.assertEqual(final['label_source'], 'mock')

    def test_mock_verifier_cannot_produce_llm_supported_record(self):
        import_extractions(self.run, self.responses([self.extract_response]))
        self.verify_response['model_id'] = 'mock/test-verifier'
        final = import_verifications(self.run, self.responses([self.verify_response], 'verify.jsonl'))
        row = json.loads((self.run / 'machine_relations.json').read_text())[0]
        self.assertEqual(row['label_source'], 'mock')
        self.assertEqual(row['verification_status'], 'mock_supported')
        self.assertTrue(final['simulation'])

    def test_prepare_never_overwrites_run_and_rejects_network_enabled(self):
        with self.assertRaises(FileExistsError):
            prepare(Path("pipeline/config.json"), project_root=self.root)
        self.config["execution"]["network_enabled"] = True
        self.write_json("pipeline/config.json", self.config)
        with self.assertRaises(ValueError):
            prepare(Path("pipeline/config.json"), run_id="other", project_root=self.root)
        self.assertFalse((self.root / "pipeline/runs/other").exists())

    def test_effective_config_freezes_overrides_and_budget_without_credential_fields(self):
        self.config["execution"].update({"max_model_calls": 17, "max_retries": 0})
        self.config["models"]["extractor"]["api_key"] = "synthetic-not-a-real-secret"
        self.config["evaluation"] = {"target_queries": 20, "label_source": "llm_silver"}
        self.write_json("pipeline/config.json", self.config)
        prepare(Path("pipeline/config.json"), run_id="override", project_root=self.root)
        frozen = json.loads((self.root / "pipeline/runs/override/config.json").read_text())
        self.assertEqual(frozen["run_id"], "override")
        self.assertEqual(frozen["execution"]["max_model_calls"], 17)
        self.assertEqual(frozen["execution"]["max_retries"], 0)
        self.assertEqual(frozen["evaluation"]["target_queries"], 20)
        self.assertNotIn("api_key", frozen["models"]["extractor"])

    def test_missing_duplicate_unknown_jobs_and_blank_model_rejected_atomically(self):
        unknown = copy.deepcopy(self.extract_response)
        unknown["job_id"] = "unknown"
        blank_model = copy.deepcopy(self.extract_response)
        blank_model["model_id"] = " "
        for rows in ([], [self.extract_response, self.extract_response], [unknown], [blank_model]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                import_extractions(self.run, self.responses(rows))
            self.assertFalse((self.run / "extractions.json").exists())
            self.assertFalse((self.run / "verify_jobs.jsonl").exists())

    def test_bad_entities_types_and_invented_evidence_rejected(self):
        changes = [
            {"supplier": "Unknown"}, {"supplier": "Beta"}, {"product": 4},
            {"evidence_quote": "Acme supplied rocket engines."},
            {"evidence_quote": ""}, {"event_status": "human_verified"},
            {"relation_type": "ownership"}, {"confidence": 0.9},
        ]
        for change in changes:
            response = copy.deepcopy(self.extract_response)
            response["output"]["relations"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                import_extractions(self.run, self.responses([response]))
            self.assertFalse((self.run / "extractions.json").exists())

    def test_no_relations_can_complete_without_fake_verifier_responses(self):
        response = copy.deepcopy(self.extract_response)
        response["output"]["relations"] = []
        import_extractions(self.run, self.responses([response]))
        final = import_verifications(self.run, self.responses([], "empty.jsonl"))
        self.assertEqual(final["counts"]["verify_jobs"], 0)
        self.assertEqual(final["counts"]["machine_relations"], 0)

    def test_schema_duplicate_and_length_limits_are_enforced(self):
        duplicate = copy.deepcopy(self.extract_response)
        duplicate["output"]["relations"].append(copy.deepcopy(self.relation))
        oversized = copy.deepcopy(self.extract_response)
        oversized["output"]["relations"][0]["product"] = "x" * 1001
        excessive = copy.deepcopy(self.extract_response)
        excessive["output"]["relations"] = [copy.deepcopy(self.relation) for _ in range(51)]
        for response in (duplicate, oversized, excessive):
            with self.subTest(response=response), self.assertRaises(ValueError):
                import_extractions(self.run, self.responses([response]))
            self.assertFalse((self.run / "extractions.json").exists())

    def test_same_hash_is_idempotent_different_import_is_rejected(self):
        path = self.responses([self.extract_response])
        first = import_extractions(self.run, path)
        before = (self.run / "extractions.json").read_bytes()
        self.assertEqual(import_extractions(self.run, path), first)
        changed = copy.deepcopy(self.extract_response)
        changed["model_id"] = "different-synthetic-model"
        with self.assertRaises(ValueError):
            import_extractions(self.run, self.responses([changed]))
        self.assertEqual((self.run / "extractions.json").read_bytes(), before)

    def test_supported_requires_true_flags_exact_quote_and_boolean_types(self):
        import_extractions(self.run, self.responses([self.extract_response]))
        changes = [
            {"direction_correct": False}, {"event_status_supported": False},
            {"direction_correct": "true"}, {"evidence_quote": "Invented support."},
            {"evidence_quote": ""},
            {"verdict": []}, {"reason": "x" * 601},
        ]
        for change in changes:
            response = copy.deepcopy(self.verify_response)
            response["output"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                import_verifications(self.run, self.responses([response], "verify.jsonl"))
            self.assertFalse((self.run / "machine_relations.json").exists())
            self.assertFalse((self.run / "quarantine.json").exists())

    def test_supported_proposals_remain_quarantined(self):
        response = copy.deepcopy(self.extract_response)
        response["output"]["relations"][0]["event_status"] = "proposed"
        import_extractions(self.run, self.responses([response]))
        result = import_verifications(self.run, self.responses([self.verify_response], "verify.jsonl"))
        self.assertEqual(result["counts"]["machine_relations"], 0)
        row = json.loads((self.run / "quarantine.json").read_text())[0]
        self.assertEqual(row["quarantine_reason"], "event_status_proposed_not_accepted")

    def test_uncertain_verdict_accepts_empty_quote_and_is_quarantined(self):
        import_extractions(self.run, self.responses([self.extract_response]))
        response = copy.deepcopy(self.verify_response)
        response["output"].update({"verdict": "uncertain", "direction_correct": False, "event_status_supported": False, "evidence_quote": ""})
        result = import_verifications(self.run, self.responses([response], "verify.jsonl"))
        self.assertEqual(result["counts"]["quarantined"], 1)

    def test_modified_snapshot_blocks_import_and_status_reports_corruption(self):
        (self.run / "documents.json").write_text("[]", encoding="utf-8")
        self.assertFalse(status(self.run)["integrity_ok"])
        with self.assertRaises(ValueError):
            import_extractions(self.run, self.responses([self.extract_response]))
        self.assertFalse((self.run / "extractions.json").exists())

    def test_retrieval_limits_context_deduplicates_methods_and_rejects_unseen_quotes(self):
        visible = "Acme received an order from Beta for transformers. Transformers transformers."
        hidden = "Acme supplied batteries to Beta. Transformers appeared in a long unrelated discussion about office furniture staff holidays travel budgets cafeterias parking and stationery."
        self.document["text"] = visible + "\n\n" + hidden
        self.write_json("data/corpus.json", [self.document])
        prepare(Path("pipeline/config.json"), run_id="retrieval-test", project_root=self.root)
        run = self.root / "pipeline/runs/retrieval-test"
        job = json.loads((run / "extract_jobs.jsonl").read_text())
        self.assertEqual(job["input"]["document"]["text"], visible)
        self.assertNotIn(hidden, json.dumps(job["input"]))
        self.assertEqual(len(job["input"]["retrieved_passages"]), 1)
        self.assertEqual(len(job["retrieval_hits"]), 2)
        retrieval = json.loads((run / "retrieval_results.json").read_text())
        self.assertEqual(len(retrieval), 2)
        self.assertTrue(all(len(search["results"]) == 1 for search in retrieval))
        self.assertTrue(all(search["results"][0]["rank"] == 1 for search in retrieval))
        bad_response = copy.deepcopy(self.extract_response)
        bad_response["output"]["relations"][0]["evidence_quote"] = hidden
        with self.assertRaisesRegex(ValueError, "retrieved passage"):
            import_extractions(run, self.responses([bad_response]))
        self.assertFalse((run / "extractions.json").exists())
        import_extractions(run, self.responses([self.extract_response]))
        verify_job = json.loads((run / "verify_jobs.jsonl").read_text())
        self.assertEqual(verify_job["input"]["document"], job["input"]["document"])
        self.assertEqual(verify_job["input"]["retrieved_passages"], job["input"]["retrieved_passages"])
        bad_verification = copy.deepcopy(self.verify_response)
        bad_verification["output"]["evidence_quote"] = hidden
        with self.assertRaisesRegex(ValueError, "retrieved passage"):
            import_verifications(run, self.responses([bad_verification], "verify.jsonl"))
        self.assertFalse((run / "machine_relations.json").exists())

    def test_zero_retrieval_hits_creates_no_jobs_and_completes_empty_imports(self):
        self.config["retrieval"]["seeds"][0]["query"] = "unfindablequasar"
        self.write_json("pipeline/config.json", self.config)
        prepared = prepare(Path("pipeline/config.json"), run_id="no-hits", project_root=self.root)
        run = self.root / "pipeline/runs/no-hits"
        self.assertEqual(prepared["counts"]["extract_jobs"], 0)
        self.assertEqual(prepared["counts"]["retrieved_passages"], 0)
        self.assertEqual((run / "extract_jobs.jsonl").read_text(), "")
        empty = self.responses([], "empty.jsonl")
        import_extractions(run, empty)
        completed = import_verifications(run, empty)
        self.assertEqual(completed["counts"]["machine_relations"], 0)

    def test_context_limit_applies_after_retrieval_and_never_silently_truncates(self):
        visible = "Acme received an order from Beta for transformers."
        self.document["text"] = visible + "\n\n" + "Unrelated hidden content. " * 100
        self.write_json("data/corpus.json", [self.document])
        self.config["extraction"] = {"max_characters": len(visible)}
        self.write_json("pipeline/config.json", self.config)
        prepared = prepare(Path("pipeline/config.json"), run_id="long-original", project_root=self.root)
        self.assertEqual(prepared["counts"]["extract_jobs"], 1)
        self.config["extraction"]["max_characters"] = len(visible) - 1
        self.write_json("pipeline/config.json", self.config)
        with self.assertRaisesRegex(ValueError, "Retrieved context"):
            prepare(Path("pipeline/config.json"), run_id="too-small", project_root=self.root)
        self.assertFalse((self.root / "pipeline/runs/too-small").exists())

    def test_missing_retrieval_seeds_is_rejected_without_full_text_fallback(self):
        self.config.pop("retrieval")
        self.write_json("pipeline/config.json", self.config)
        with self.assertRaises(ValueError):
            prepare(Path("pipeline/config.json"), run_id="no-seeds", project_root=self.root)


if __name__ == "__main__":
    unittest.main()
