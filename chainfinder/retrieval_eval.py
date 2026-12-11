from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Iterable

from . import pipeline
from .engine import SearchEngine, build_passages


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RELEVANCE_PROMPT_FILE = "pipeline/prompts/relevance.md"
RELEVANCE_SCHEMA_FILE = "pipeline/schemas/relevance.schema.json"


def _doc_id_from_item(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, dict) and item.get("doc_id"):
        return str(item["doc_id"])
    raise ValueError(f"Expected document id string or dict with doc_id, got {type(item).__name__}")


def rank_documents(passage_hits: Iterable[dict[str, Any]], limit: int = 10) -> list[dict[str, Any]]:
    if type(limit) is not int or limit < 0:
        raise ValueError("limit must be a nonnegative integer")
    if limit == 0:
        return []

    best_by_doc: dict[str, dict[str, Any]] = {}
    counts_by_doc: dict[str, int] = {}

    for hit in passage_hits:
        if not isinstance(hit, dict):
            raise ValueError("Each passage hit must be a dict")
        doc_id = str(hit.get("doc_id") or "").strip()
        if not doc_id:
            raise ValueError("Each passage hit must have a nonempty doc_id")
        score = hit.get("score")
        if not isinstance(score, (int, float)) or isinstance(score, bool):
            raise ValueError(f"Invalid score for passage in document {doc_id}")
        score_val = float(score)
        passage_id = str(hit.get("id") or hit.get("passage_id") or "")
        counts_by_doc[doc_id] = counts_by_doc.get(doc_id, 0) + 1

        existing = best_by_doc.get(doc_id)
        if existing is None or score_val > existing["score"] or (
            score_val == existing["score"] and passage_id < existing["best_passage_id"]
        ):
            best_by_doc[doc_id] = {
                "doc_id": doc_id,
                "score": score_val,
                "best_passage_id": passage_id,
                "title": str(hit.get("title") or ""),
                "url": str(hit.get("url") or ""),
                "company": str(hit.get("company") or ""),
                "published_date": str(hit.get("published_date") or ""),
            }

    ranked = sorted(best_by_doc.values(), key=lambda row: (-row["score"], row["doc_id"]))
    output: list[dict[str, Any]] = []
    for rank, row in enumerate(ranked[:limit], 1):
        output.append({
            **row,
            "rank": rank,
            "passage_count": counts_by_doc[row["doc_id"]],
        })
    return output


def retrieve_ranked_documents(
    engine: SearchEngine,
    query: str,
    method: str = "bm25",
    limit: int = 10,
    company: str | None = None,
) -> list[dict[str, Any]]:
    deep_limit = max(len(engine.passages), limit, 1)
    passage_hits = engine.search(query, method=method, limit=deep_limit, company=company)
    return rank_documents(passage_hits, limit=limit)


def _index_documents(documents: Iterable[dict[str, Any]] | dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    if isinstance(documents, dict):
        return {str(k): v for k, v in documents.items() if isinstance(v, dict)}
    indexed: dict[str, dict[str, Any]] = {}
    for doc in documents:
        if isinstance(doc, dict) and doc.get("id"):
            indexed[str(doc["id"])] = doc
    return indexed


def _extract_query_fields(query: str | dict[str, Any]) -> tuple[str, str]:
    if isinstance(query, str):
        text = query.strip()
        if not text:
            raise ValueError("query must be nonempty")
        qid = "q_" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        return qid, text
    if isinstance(query, dict):
        text = str(query.get("query_text") or query.get("query") or "").strip()
        if not text:
            raise ValueError("query dict must include nonempty 'query_text' or 'query'")
        qid = str(query.get("query_id") or query.get("id") or "").strip()
        if not qid:
            qid = "q_" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        return qid, text
    raise ValueError("query must be a string or dict")


def build_blind_judgment_pool(
    query: str | dict[str, Any],
    rankings: dict[str, Iterable[Any]],
    documents: Iterable[dict[str, Any]] | dict[str, dict[str, Any]],
    seed: int = 410,
    *,
    top_k: int = 10,
    random_extra: int = 0,
) -> list[dict[str, Any]]:
    if not isinstance(rankings, dict) or not rankings:
        raise ValueError("rankings must be a nonempty dict mapping method name to ranked documents")
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if type(random_extra) is not int or random_extra < 0:
        raise ValueError("random_extra must be a nonnegative integer")

    query_id, query_text = _extract_query_fields(query)
    docs_by_id = _index_documents(documents)

    pooled_ids: list[str] = []
    seen: set[str] = set()
    for method_name in sorted(rankings.keys()):
        entries = list(rankings[method_name])[:top_k]
        for entry in entries:
            doc_id = _doc_id_from_item(entry)
            if doc_id not in docs_by_id:
                raise ValueError(f"Ranked document '{doc_id}' not found in documents snapshot")
            if doc_id not in seen:
                seen.add(doc_id)
                pooled_ids.append(doc_id)

    pooled_ids.sort()
    rng = random.Random(f"{seed}:{query_id}")

    if random_extra > 0:
        out_of_pool = sorted(doc_id for doc_id in docs_by_id if doc_id not in seen)
        sample_count = min(random_extra, len(out_of_pool))
        if sample_count > 0:
            pooled_ids.extend(rng.sample(out_of_pool, sample_count))

    rng.shuffle(pooled_ids)

    jobs: list[dict[str, Any]] = []
    for index, doc_id in enumerate(pooled_ids):
        doc = docs_by_id[doc_id]
        jobs.append({
            "job_id": f"{query_id}:judge:{index:04d}",
            "stage": "relevance",
            "query_id": query_id,
            "doc_id": doc_id,
            "seed": seed,
            "prompt_file": RELEVANCE_PROMPT_FILE,
            "response_schema_file": RELEVANCE_SCHEMA_FILE,
            "input": {
                "query": query_text,
                "label_granularity": "document",
                "document": {
                    "id": doc_id,
                    "title": str(doc.get("title") or ""),
                    "text": str(doc.get("text") or ""),
                    "published_date": str(doc.get("published_date") or ""),
                    "url": str(doc.get("url") or ""),
                    "company": str(doc.get("company") or ""),
                    "source_type": str(doc.get("source_type") or ""),
                },
            },
        })
    return jobs


def _normalize_judgment(value: Any, doc_id: str) -> int | None:
    if value is None:
        return None
    if type(value) is int and value in (0, 1):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "relevant":
            return 1
        if lowered == "not_relevant":
            return 0
        if lowered in {"uncertain", "unknown"}:
            return None
    raise ValueError(f"Invalid judgment value for document '{doc_id}': {value!r}")


def score_query(
    document_ids: Iterable[Any],
    judgments: dict[str, Any],
    *,
    retrieval_completed: bool = True,
) -> dict[str, Any]:
    if not isinstance(judgments, dict):
        raise ValueError("judgments must be a dict mapping doc_id to 1, 0, or None")

    doc_ids = [_doc_id_from_item(item) for item in document_ids]
    if len(set(doc_ids)) != len(doc_ids):
        raise ValueError("document_ids must not contain duplicates")

    if not doc_ids and not retrieval_completed:
        return {
            "p_at_5": None,
            "mrr_at_10": None,
            "p_at_5_eligible": False,
            "mrr_at_10_eligible": False,
            "p_at_5_reason": "retrieval_not_completed",
            "mrr_at_10_reason": "retrieval_not_completed",
            "p_at_5_unknown_doc_ids": [],
            "mrr_at_10_unknown_doc_ids": [],
            "returned_count": 0,
        }

    top5 = doc_ids[:5]
    top10 = doc_ids[:10]

    top5_labels = [(doc_id, _normalize_judgment(judgments.get(doc_id), doc_id)) for doc_id in top5]
    top10_labels = [(doc_id, _normalize_judgment(judgments.get(doc_id), doc_id)) for doc_id in top10]

    top5_unknown = [doc_id for doc_id, label in top5_labels if label is None]
    top10_unknown = [doc_id for doc_id, label in top10_labels if label is None]

    if top5_unknown:
        p_at_5: float | None = None
        p_at_5_eligible = False
        p_at_5_reason: str | None = "unknown_judgment_in_top_5"
    else:
        relevant_top5 = sum(1 for _, label in top5_labels if label == 1)
        p_at_5 = relevant_top5 / 5.0
        p_at_5_eligible = True
        p_at_5_reason = "empty_ranking" if not doc_ids else "ok"

    if top10_unknown:
        mrr_at_10: float | None = None
        mrr_at_10_eligible = False
        mrr_at_10_reason: str | None = "unknown_judgment_in_top_10"
    else:
        rr = 0.0
        for rank, (_, label) in enumerate(top10_labels, 1):
            if label == 1:
                rr = 1.0 / rank
                break
        mrr_at_10 = rr
        mrr_at_10_eligible = True
        mrr_at_10_reason = "empty_ranking" if not doc_ids else "ok"

    return {
        "p_at_5": p_at_5,
        "mrr_at_10": mrr_at_10,
        "p_at_5_eligible": p_at_5_eligible,
        "mrr_at_10_eligible": mrr_at_10_eligible,
        "p_at_5_reason": p_at_5_reason,
        "mrr_at_10_reason": mrr_at_10_reason,
        "p_at_5_unknown_doc_ids": top5_unknown,
        "mrr_at_10_unknown_doc_ids": top10_unknown,
        "returned_count": len(doc_ids),
    }


def _normalize_per_query_rows(
    per_query_results: Iterable[dict[str, Any]] | dict[str, dict[str, Any]],
) -> tuple[list[tuple[str, dict[str, dict[str, Any]]]], list[str]]:
    rows: list[tuple[str, dict[str, dict[str, Any]]]] = []
    method_names_set: set[str] = set()

    if isinstance(per_query_results, dict):
        items = list(per_query_results.items())
        for qid, entry in items:
            if not isinstance(entry, dict):
                raise ValueError(f"Entry for query '{qid}' must be a dict")
            method_map = entry["methods"] if isinstance(entry.get("methods"), dict) else entry
            methods_only = {k: v for k, v in method_map.items() if isinstance(v, dict)}
            method_names_set.update(methods_only.keys())
            rows.append((str(qid), methods_only))
    else:
        for index, entry in enumerate(per_query_results):
            if not isinstance(entry, dict):
                raise ValueError("Each item in per_query_results must be a dict")
            qid = str(entry.get("query_id") or entry.get("id") or f"q{index}")
            if isinstance(entry.get("methods"), dict):
                methods_only = {k: v for k, v in entry["methods"].items() if isinstance(v, dict)}
            else:
                methods_only = {
                    k: v for k, v in entry.items()
                    if k not in {"query_id", "id", "query", "split"} and isinstance(v, dict)
                }
            method_names_set.update(methods_only.keys())
            rows.append((qid, methods_only))

    if {"bm25", "tfidf"}.issubset(method_names_set):
        methods = ["bm25", "tfidf"] + sorted(method_names_set - {"bm25", "tfidf"})
    else:
        methods = sorted(method_names_set)
    return rows, methods


def _is_metric_eligible(score_entry: dict[str, Any] | None, metric: str) -> bool:
    if not isinstance(score_entry, dict):
        return False
    val = score_entry.get(metric)
    eligible_key = f"{metric}_eligible"
    if eligible_key in score_entry and not score_entry[eligible_key]:
        return False
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def summarize_paired_results(
    per_query_results: Iterable[dict[str, Any]] | dict[str, dict[str, Any]],
) -> dict[str, Any]:
    rows, methods = _normalize_per_query_rows(per_query_results)
    total_queries = len(rows)

    if total_queries > 0 and len(methods) < 2:
        raise ValueError("Paired comparison requires at least two retrieval methods")
    if not methods:
        methods = ["bm25", "tfidf"]
    method_a, method_b = methods[0], methods[1]

    metrics_summary: dict[str, Any] = {}
    for metric in ("p_at_5", "mrr_at_10"):
        per_method: dict[str, Any] = {}
        for method in (method_a, method_b):
            eligible_vals = [
                float(m_map[method][metric])
                for _, m_map in rows
                if _is_metric_eligible(m_map.get(method), metric)
            ]
            eligible_count = len(eligible_vals)
            unknown_count = total_queries - eligible_count
            mean_val = sum(eligible_vals) / eligible_count if eligible_count else None
            coverage = eligible_count / total_queries if total_queries else None
            per_method[method] = {
                "eligible_count": eligible_count,
                "unknown_count": unknown_count,
                "coverage": coverage,
                "mean_all_eligible": mean_val,
                "mean_all_eligible_display": f"{mean_val:.4f}" if mean_val is not None else "N/A",
            }

        paired_query_ids: list[str] = []
        vals_a: list[float] = []
        vals_b: list[float] = []
        wins_a = 0
        wins_b = 0
        ties = 0

        for qid, m_map in rows:
            if _is_metric_eligible(m_map.get(method_a), metric) and _is_metric_eligible(m_map.get(method_b), metric):
                va = float(m_map[method_a][metric])
                vb = float(m_map[method_b][metric])
                paired_query_ids.append(qid)
                vals_a.append(va)
                vals_b.append(vb)
                if va > vb:
                    wins_a += 1
                elif vb > va:
                    wins_b += 1
                else:
                    ties += 1

        paired_count = len(paired_query_ids)
        paired_unknown_count = total_queries - paired_count
        paired_coverage = paired_count / total_queries if total_queries else None
        mean_a = sum(vals_a) / paired_count if paired_count else None
        mean_b = sum(vals_b) / paired_count if paired_count else None
        diff = (mean_a - mean_b) if (mean_a is not None and mean_b is not None) else None

        metrics_summary[metric] = {
            "total_queries": total_queries,
            "paired_eligible_count": paired_count,
            "paired_unknown_count": paired_unknown_count,
            "paired_coverage": paired_coverage,
            "paired_query_ids": paired_query_ids,
            "paired_means": {
                method_a: mean_a,
                method_b: mean_b,
            },
            "paired_means_display": {
                method_a: f"{mean_a:.4f}" if mean_a is not None else "N/A",
                method_b: f"{mean_b:.4f}" if mean_b is not None else "N/A",
            },
            "paired_diff": diff,
            "paired_diff_label": f"{method_a} - {method_b}",
            "paired_diff_display": f"{diff:+.4f}" if diff is not None else "N/A",
            "wins": {
                method_a: wins_a,
                method_b: wins_b,
                "ties": ties,
            },
            "per_method": per_method,
        }

    return {
        "label_source": "llm_silver",
        "total_queries": total_queries,
        "methods": [method_a, method_b],
        "metrics": metrics_summary,
    }


def read_judge_responses(jobs_file: Path, responses_file: Path) -> tuple[dict, list[str]]:
    """Join the runner output to its blind document pool before assigning scores."""
    jobs = pipeline._read_jsonl(jobs_file.read_bytes(), "judge jobs")
    job_ids = [pipeline._string(job.get("job_id"), "job_id") for job in jobs]
    if len(set(job_ids)) != len(jobs):
        raise ValueError("Duplicate job_id in judgment pool")
    responses = pipeline._responses(responses_file.read_bytes(), set(job_ids))
    judgments = {}
    models = set()
    for job in jobs:
        job_id = job["job_id"]
        query_id = pipeline._string(job.get("query_id"), "query_id")
        doc_id = pipeline._string(job.get("doc_id"), "doc_id")
        payload = pipeline._object(job.get("input"), "job input")
        document = pipeline._object(payload.get("document"), "input document")
        if (job.get("stage") != "relevance" or payload.get("label_granularity") != "document"
                or document.get("id") != doc_id or document.get("context_scope") == "retrieved_passages"):
            raise ValueError(f"{job_id}: expected a matching full document for relevance scoring")
        body = pipeline._string(document.get("text"), "document text")
        labels = judgments.setdefault(query_id, {})
        if doc_id in labels:
            raise ValueError(f"{job_id}: duplicate query/document pair")
        response = responses[job_id]
        output = pipeline._object(response["output"], job_id, {"label", "reason", "evidence_quote"})
        label = output["label"]
        if label not in ("relevant", "not_relevant", "uncertain"):
            raise ValueError(f"{job_id}: invalid relevance label")
        reason = pipeline._string(output["reason"], f"{job_id} reason")
        quote = pipeline._string(output["evidence_quote"], f"{job_id} evidence_quote", nonempty=label == "relevant")
        if len(reason) > 600 or len(quote) > 4000 or (quote and quote not in body):
            raise ValueError(f"{job_id}: invalid reason length or evidence quote")
        labels[doc_id] = _normalize_judgment(label, doc_id)
        models.add(response["model_id"])
    return judgments, sorted(models)


def _load_queries(path: Path) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(raw, dict) and isinstance(raw.get("queries"), list):
        return raw["queries"]
    if isinstance(raw, list):
        return raw
    raise ValueError("Queries JSON must be a list or an object with a 'queries' list")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Document-level retrieval pooling and paired silver-label evaluation")
    commands = parser.add_subparsers(dest="command", required=True)

    pool_cmd = commands.add_parser("build-pool")
    pool_cmd.add_argument("--corpus", type=Path, required=True)
    pool_cmd.add_argument("--entities", type=Path, required=True)
    pool_cmd.add_argument("--queries", type=Path, required=True)
    pool_cmd.add_argument("--output-jobs", type=Path, required=True)
    pool_cmd.add_argument("--output-rankings", type=Path, required=True)
    pool_cmd.add_argument("--seed", type=int, default=410)
    pool_cmd.add_argument("--top-k", type=int, default=10)
    pool_cmd.add_argument("--random-extra", type=int, default=2)

    score_cmd = commands.add_parser("score")
    score_cmd.add_argument("--rankings", type=Path, required=True)
    score_cmd.add_argument("--judgments", type=Path, required=True)
    score_cmd.add_argument("--jobs", type=Path, help="Original blind pool JSONL when --judgments is runner response JSONL")
    score_cmd.add_argument("--output", type=Path, required=True)

    args = parser.parse_args(argv)

    if args.command == "build-pool":
        documents = json.loads(args.corpus.read_text(encoding="utf-8-sig"))
        entities = json.loads(args.entities.read_text(encoding="utf-8-sig"))
        queries = _load_queries(args.queries)
        passages = build_passages(documents)
        engine = SearchEngine(passages, entities)

        all_jobs: list[dict[str, Any]] = []
        rankings_out: list[dict[str, Any]] = []
        for q in queries:
            qid, qtext = _extract_query_fields(q)
            company = q.get("focus_company") or q.get("company")
            bm25_ranked = retrieve_ranked_documents(engine, qtext, method="bm25", limit=args.top_k, company=company)
            tfidf_ranked = retrieve_ranked_documents(engine, qtext, method="tfidf", limit=args.top_k, company=company)
            method_rankings = {"bm25": bm25_ranked, "tfidf": tfidf_ranked}
            pool_jobs = build_blind_judgment_pool(
                q, method_rankings, documents, seed=args.seed, top_k=args.top_k, random_extra=args.random_extra
            )
            all_jobs.extend(pool_jobs)
            rankings_out.append({
                "query_id": qid,
                "query_text": qtext,
                "company": company,
                "bm25": [row["doc_id"] for row in bm25_ranked],
                "tfidf": [row["doc_id"] for row in tfidf_ranked],
            })

        args.output_jobs.parent.mkdir(parents=True, exist_ok=True)
        args.output_jobs.write_text(
            "".join(json.dumps(job, ensure_ascii=False, sort_keys=True) + "\n" for job in all_jobs),
            encoding="utf-8",
        )
        args.output_rankings.parent.mkdir(parents=True, exist_ok=True)
        args.output_rankings.write_text(
            json.dumps(rankings_out, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({"queries": len(queries), "judge_jobs": len(all_jobs)}, indent=2))
    else:
        rankings_data = json.loads(args.rankings.read_text(encoding="utf-8-sig"))
        model_ids = []
        if args.jobs:
            judgments_by_query, model_ids = read_judge_responses(args.jobs, args.judgments)
        else:
            judgments_by_query = json.loads(args.judgments.read_text(encoding="utf-8-sig"))
        per_query = []
        for row in rankings_data:
            qid = row["query_id"]
            q_judgments = judgments_by_query.get(qid, {})
            per_query.append({
                "query_id": qid,
                "bm25": score_query(row.get("bm25", []), q_judgments),
                "tfidf": score_query(row.get("tfidf", []), q_judgments),
            })
        report = {
            "summary": summarize_paired_results(per_query),
            "per_query": per_query,
        }
        if args.jobs:
            report["summary"]["judge_models"] = model_ids
            if any(pipeline._is_mock_model(model) or model.startswith("MOCK-REVIEW-") for model in model_ids):
                report["summary"]["label_source"] = "mock"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
