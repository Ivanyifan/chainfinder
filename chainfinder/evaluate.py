"""Transparent document-retrieval diagnostics, not an independent benchmark.

Passage rankings are deduplicated by document ID before scoring. A query is
skipped when any of its labeled sources has no nonempty source text in the
index. Developer seed labels are deliberately reported as incomplete judgments.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


METHODS = ("bm25", "tfidf")
NON_SOURCE_TYPES = frozenset({
    "demo", "synthetic", "synthetic_demo", "demo_synthetic", "synthetic_fixture",
    "metadata", "metadata_only", "source_metadata", "manifest_only", "placeholder",
})
LIMITATIONS = [
    "These queries and known relevant source IDs are developer seed labels, "
    "selected from the source manifest rather than independently annotated queries.",
    "Complete human relevance judgments and an independent held-out test set "
    "have not been completed. Unlabeled documents are treated as nonrelevant "
    "for this diagnostic only; they may actually be relevant.",
    "These scores must not be used as research conclusions or evidence that "
    "one retrieval method is generally better than another.",
    "Precision@k uses a fixed denominator of k, even if fewer than k documents "
    "are returned. With one labeled relevant document, its maximum is 1/k.",
    "Reciprocal rank uses the entire returned, deduplicated document ranking; "
    "it is not truncated at k. Passage order determines each document's first rank.",
    "Queries with any unavailable labeled source are skipped, not assigned "
    "zero or evaluated against a reduced set of relevance labels.",
    "These diagnostics assess retrieval only. Relationship extraction accuracy "
    "and evidence support still require separate human annotation and evaluation.",
]


def _usable_source(passage: dict) -> bool:
    """Reject empty passages and explicitly marked synthetic/metadata records."""
    source_text = passage.get("text")
    if not isinstance(source_text, str) or not source_text.strip():
        return False
    source_type = str(passage.get("source_type") or "").strip().casefold()
    if source_type in NON_SOURCE_TYPES or "synthetic" in source_type:
        return False
    if passage.get("is_synthetic") is True or passage.get("synthetic") is True:
        return False
    return bool(str(passage.get("doc_id") or "").strip())


def _read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def _validate_qrels(qrels: dict) -> list[dict]:
    if not isinstance(qrels, dict) or not isinstance(qrels.get("queries"), list):
        raise ValueError("qrels must be an object containing a queries list")
    seen_ids = set()
    validated = []
    for row in qrels["queries"]:
        if not isinstance(row, dict):
            raise ValueError("Each query must be an object")
        query_id = row.get("id")
        query = row.get("query")
        labels = row.get("relevant_doc_ids")
        if not isinstance(query_id, str) or not query_id.strip() or query_id in seen_ids:
            raise ValueError("Each query must have a unique, nonempty string id")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"Query {query_id!r} must contain nonempty query text")
        if not isinstance(labels, list) or any(
            not isinstance(doc_id, str) or not doc_id.strip() for doc_id in labels
        ):
            raise ValueError(f"Query {query_id!r} must have a list of source document IDs")
        seen_ids.add(query_id)
        validated.append({
            "id": query_id,
            "query": query.strip(),
            "relevant_doc_ids": list(dict.fromkeys(labels)),
        })
    return validated


def evaluate(engine: Any, qrels: dict, k: int = 5) -> dict:
    """Compare BM25 and TF-IDF against explicitly qualified seed judgments.

    ``engine`` exposes ``passages`` and ``search(query, method, limit)``. All
    passages are requested so repeated passages cannot crowd a relevant document
    out of the top-k document ranking. Rankings are taken as returned by the
    engine; scores are not sorted again. Missing-source queries are excluded
    from both methods' aggregate denominators and listed individually.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")
    queries = _validate_qrels(qrels)
    if not hasattr(engine, "passages"):
        raise ValueError("engine must expose passages to verify source availability")
    passages = list(engine.passages)
    available_ids = {
        str(passage["doc_id"]) for passage in passages
        if isinstance(passage, dict) and _usable_source(passage)
    }
    rows = []
    scores = {method: [] for method in METHODS}
    # The production engine emits at most one result per indexed passage.
    retrieval_limit = max(len(passages), 1)
    for query in queries:
        gold = set(query["relevant_doc_ids"])
        missing = sorted(gold - available_ids)
        row = {
            **query,
            "status": "evaluated",
            "missing_doc_ids": missing,
            "methods": {},
        }
        if not gold or missing:
            row["status"] = "skipped"
            row["skip_reason"] = "no_relevance_labels" if not gold else "labeled_source_text_unavailable"
            rows.append(row)
            continue

        for method in METHODS:
            returned = engine.search(query["query"], method=method, limit=retrieval_limit)
            ranking = []
            seen = set()
            for hit in returned:
                doc_id = str(hit.get("doc_id") or "")
                # Synthetic/metadata-only documents cannot inflate this corpus
                # diagnostic, even if an engine stub returns them in its hits.
                if doc_id not in available_ids or doc_id in seen:
                    continue
                seen.add(doc_id)
                ranking.append(doc_id)
            relevant_at_k = len(set(ranking[:k]) & gold)
            first_relevant_rank = next(
                (rank for rank, doc_id in enumerate(ranking, 1) if doc_id in gold), None
            )
            precision = relevant_at_k / k
            reciprocal_rank = 1 / first_relevant_rank if first_relevant_rank else 0.0
            metrics = {
                "precision_at_k": precision,
                "reciprocal_rank": reciprocal_rank,
                "first_relevant_rank": first_relevant_rank,
                "relevant_in_top_k": relevant_at_k,
                "returned_documents": len(ranking),
                "ranked_doc_ids": ranking,
            }
            row["methods"][method] = metrics
            scores[method].append(metrics)
        rows.append(row)

    aggregate = {}
    for method in METHODS:
        metrics = scores[method]
        aggregate[method] = {
            "evaluated_queries": len(metrics),
            "precision_at_k": (
                sum(item["precision_at_k"] for item in metrics) / len(metrics)
                if metrics else None
            ),
            "mrr": (
                sum(item["reciprocal_rank"] for item in metrics) / len(metrics)
                if metrics else None
            ),
        }
    evaluated = sum(row["status"] == "evaluated" for row in rows)
    return {
        "evaluation_type": "developer_seed_diagnostic_not_independent_test",
        "description": str(qrels.get("description") or ""),
        "label_provenance": str(qrels.get("provenance") or "unspecified"),
        "complete_human_judgments": False,
        "independent_test_set": False,
        "k": k,
        "ranking_unit": "unique_document",
        "precision_denominator": k,
        "reciprocal_rank_scope": "all_returned_unique_documents",
        "available_source_documents": len(available_ids),
        "queries_total": len(rows),
        "queries_evaluated": evaluated,
        "queries_skipped": len(rows) - evaluated,
        "aggregate": aggregate,
        "queries": rows,
        "limitations": list(LIMITATIONS),
    }


def evaluate_corpus(
    corpus_path: str | Path,
    entities_path: str | Path,
    qrels_path: str | Path,
    output_path: str | Path,
    k: int = 5,
) -> dict:
    """Load local JSON/JSONL documents, evaluate, and save an auditable report.

    JSON corpora may be document lists or objects with a ``documents`` list.
    Each document must contain actual ``text``; the source manifest alone is
    intentionally insufficient. Entities may be a list or an ``entities`` object.
    """
    from .engine import SearchEngine, build_passages

    corpus_path = Path(corpus_path)
    if corpus_path.suffix.casefold() == ".jsonl":
        with corpus_path.open("r", encoding="utf-8-sig") as handle:
            documents = [json.loads(line) for line in handle if line.strip()]
    else:
        corpus = _read_json(corpus_path)
        documents = corpus.get("documents") if isinstance(corpus, dict) else corpus
    if not isinstance(documents, list):
        raise ValueError("corpus must be a document list or an object with documents")
    entities = _read_json(entities_path)
    if isinstance(entities, dict):
        entities = entities.get("entities")
    if not isinstance(entities, list):
        raise ValueError("entities must be a list or an object with entities")
    engine = SearchEngine(build_passages(documents), entities)
    report = evaluate(engine, _read_json(qrels_path), k=k)
    report["inputs"] = {
        "corpus": str(corpus_path),
        "entities": str(entities_path),
        "qrels": str(qrels_path),
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return report
