"""Metric semantics checked against hand-computed stub rankings."""

import unittest

from chainfinder.evaluate import evaluate


class StubSearchEngine:
    def __init__(self, passages, rankings):
        self.passages = passages
        self.rankings = rankings
        self.calls = []

    def search(self, query, method="bm25", limit=10):
        self.calls.append((query, method, limit))
        return self.rankings.get((query, method), [])[:limit]


def passage(doc_id, suffix="0", text="Actual source words.", source_type="official_announcement"):
    return {"id": f"{doc_id}:p{suffix}", "doc_id": doc_id, "text": text, "source_type": source_type}


def qrels(*queries):
    return {
        "description": "Hand-computed unit-test relevance labels.",
        "provenance": "developer_seed_labels_not_independent_test",
        "queries": [
            {"id": f"q{index}", "query": query, "relevant_doc_ids": gold}
            for index, (query, gold) in enumerate(queries, 1)
        ],
    }


class EvaluateTests(unittest.TestCase):
    def test_duplicate_passages_do_not_fill_document_ranks(self):
        docs = [passage("noise", str(index)) for index in range(7)]
        docs += [passage("gold"), passage("other")]
        engine = StubSearchEngine(docs, {
            ("find", "bm25"): docs,
            ("find", "tfidf"): [docs[-2], *docs[:-2], docs[-1]],
        })
        report = evaluate(engine, qrels(("find", ["gold"])))
        bm25 = report["queries"][0]["methods"]["bm25"]
        self.assertEqual(bm25["ranked_doc_ids"], ["noise", "gold", "other"])
        self.assertEqual(bm25["precision_at_k"], 1 / 5)
        self.assertEqual(bm25["reciprocal_rank"], 1 / 2)
        self.assertEqual(report["aggregate"]["tfidf"]["mrr"], 1)
        self.assertTrue(all(limit == len(docs) for _, _, limit in engine.calls))

    def test_precision_uses_five_even_when_only_one_document_returns(self):
        docs = [passage("gold")]
        engine = StubSearchEngine(docs, {(query, method): docs for query in ["find"] for method in ["bm25", "tfidf"]})
        report = evaluate(engine, qrels(("find", ["gold"])))
        self.assertEqual(report["aggregate"]["bm25"]["precision_at_k"], 0.2)
        self.assertEqual(report["aggregate"]["bm25"]["mrr"], 1.0)

    def test_reciprocal_rank_is_not_truncated_at_five(self):
        docs = [passage(f"d{index}") for index in range(1, 7)]
        engine = StubSearchEngine(docs, {("find", method): docs for method in ["bm25", "tfidf"]})
        result = evaluate(engine, qrels(("find", ["d6"])))["queries"][0]["methods"]["bm25"]
        self.assertEqual(result["precision_at_k"], 0)
        self.assertEqual(result["first_relevant_rank"], 6)
        self.assertAlmostEqual(result["reciprocal_rank"], 1 / 6)

    def test_missing_or_empty_gold_sources_are_skipped_not_scored(self):
        docs = [passage("present"), passage("empty", text=" \n ")]
        rankings = {("ok", method): [docs[0]] for method in ["bm25", "tfidf"]}
        engine = StubSearchEngine(docs, rankings)
        report = evaluate(engine, qrels(
            ("ok", ["present"]),
            ("missing", ["absent"]),
            ("empty", ["empty"]),
            ("partial", ["present", "absent"]),
        ))
        self.assertEqual(report["queries_evaluated"], 1)
        self.assertEqual(report["queries_skipped"], 3)
        self.assertEqual(report["aggregate"]["bm25"]["precision_at_k"], 0.2)
        self.assertEqual(report["queries"][1]["missing_doc_ids"], ["absent"])
        self.assertEqual(report["queries"][2]["missing_doc_ids"], ["empty"])
        self.assertEqual(report["queries"][3]["status"], "skipped")
        self.assertTrue(all(query == "ok" for query, _, _ in engine.calls))

    def test_synthetic_source_with_matching_id_cannot_satisfy_gold(self):
        docs = [passage("gold", source_type="synthetic_demo")]
        engine = StubSearchEngine(docs, {})
        report = evaluate(engine, qrels(("find", ["gold"])))
        self.assertEqual(report["queries_evaluated"], 0)
        self.assertEqual(report["queries_skipped"], 1)
        self.assertIsNone(report["aggregate"]["bm25"]["precision_at_k"])
        self.assertIsNone(report["aggregate"]["bm25"]["mrr"])
        self.assertEqual(engine.calls, [])
        self.assertFalse(report["independent_test_set"])
        self.assertFalse(report["complete_human_judgments"])

    def test_empty_ranking_is_a_real_zero_for_available_source(self):
        engine = StubSearchEngine([passage("gold")], {})
        report = evaluate(engine, qrels(("find", ["gold"])))
        metrics = report["queries"][0]["methods"]["bm25"]
        self.assertEqual(metrics["precision_at_k"], 0)
        self.assertEqual(metrics["reciprocal_rank"], 0)
        self.assertIsNone(metrics["first_relevant_rank"])
        self.assertEqual(report["queries_evaluated"], 1)

    def test_mrr_averages_queries_not_relevant_hits(self):
        docs = [passage("a"), passage("b"), passage("c")]
        rankings = {
            (query, method): ordering
            for method in ["bm25", "tfidf"]
            for query, ordering in [("first", docs), ("third", docs)]
        }
        engine = StubSearchEngine(docs, rankings)
        report = evaluate(engine, qrels(("first", ["a"]), ("third", ["c"])))
        self.assertAlmostEqual(report["aggregate"]["bm25"]["mrr"], (1 + 1 / 3) / 2)
        self.assertEqual(report["aggregate"]["bm25"]["evaluated_queries"], 2)

    def test_invalid_cutoffs_fail_explicitly(self):
        engine = StubSearchEngine([], {})
        for invalid in [0, -1, True, 1.5]:
            with self.subTest(k=invalid), self.assertRaises(ValueError):
                evaluate(engine, qrels(), k=invalid)


if __name__ == "__main__":
    unittest.main()
