from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from chainfinder.retrieval_eval import (
    build_blind_judgment_pool as _build_blind_judgment_pool,
    rank_documents as _rank_documents,
    retrieve_ranked_documents,
    score_query as _score_query,
    summarize_paired_results as _summarize_paired_results,
)


def rank_documents(passage_hits, limit=10):
    return _rank_documents(passage_hits, limit=limit)


def build_blind_judgment_pool(query, rankings, documents, seed=410):
    return _build_blind_judgment_pool(query, rankings, documents, seed=seed)


def score_query(document_ids, judgments):
    return _score_query(document_ids, judgments)


def summarize_paired_results(per_query_results):
    return _summarize_paired_results(per_query_results)
