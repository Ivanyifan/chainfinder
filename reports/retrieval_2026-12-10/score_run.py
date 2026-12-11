"""Score frozen rankings against blind, full-document model judgments."""
import json
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def rows(name):
    return [json.loads(line) for line in (ROOT / name).read_text(encoding="utf-8").splitlines()]


def score_run(review=False):
    from chainfinder.retrieval_eval import score_query

    design = read("design.json")
    queries = design["queries"]
    query_info = {q["query_id"]: q for q in queries}
    jobs = {row["job_id"]: row["input"] for row in rows("jobs.jsonl")}
    responses = {row["job_id"]: row["output"] for row in rows("silver_responses.jsonl")}
    labels = {q["query_id"]: {} for q in queries}
    issues = []
    for doc_id, job in jobs.items():
        response = responses.get(doc_id, {})
        for n, q in enumerate(queries, 1):
            code = f"Q{n:02}"
            result = response.get(code)
            valid = (isinstance(result, list) and len(result) == 2
                     and result[0] in ("R", "N", "U") and isinstance(result[1], str))
            label = None
            if valid:
                label, quote = result
                if label == "R":
                    valid = bool(quote.strip()) and quote in job["full_document"]
                else:
                    valid = quote == ""
            if not valid:
                issues.append([doc_id, q["query_id"], result])
            labels[q["query_id"]][doc_id] = {"R": 1, "N": 0, "U": None}[label] if valid else None

    report = {"label_source": "llm_silver", "validation_issues": issues, "splits": {}}
    if review:
        review_keys = read("review_map.json")
        decisions, = rows("review_response.jsonl")
        decisions = decisions["output"]
        if set(review_keys) != set(decisions):
            raise ValueError("Incomplete second pass")
        disagreements = []
        for key, (qid, doc_id) in review_keys.items():
            verdict, quote = decisions[key]
            if labels[qid][doc_id] != 1:
                raise ValueError("Unexpected review pair")
            if verdict != "R" or not quote.strip() or quote not in jobs[doc_id]["full_document"]:
                disagreements.append({"query_id": qid, "doc_id": doc_id, "second_pass": verdict})
                labels[qid][doc_id] = None
        report["disagreements_or_unverified_quotes"] = disagreements
        # Source audit after scoring. Both models cited a deal explicitly naming
        # Crusoe for the query requiring an unnamed private customer.
        if labels["probe03"]["gev_crusoe_20250722"] == 1:
            labels["probe03"]["gev_crusoe_20250722"] = None
            report["posthoc_evidence_audit"] = {"query_id": "probe03", "doc_id": "gev_crusoe_20250722",
                "reason": "The cited deal explicitly identifies Crusoe. The quote does not support the unnamed-buyer constraint."}
    for split, rankings in read("rankings.json").items():
        docs = list(jobs) if split == "full" else design["heldout_docs"]
        counts = Counter()
        per_query = []
        for query_id, methods in rankings.items():
            judgments = {d: labels[query_id][d] for d in docs}
            counts.update(judgments.values())
            answer = "answerable" if 1 in judgments.values() else (
                "unknown" if None in judgments.values() else "no_answer"
            )
            scores = {m: score_query(doc_ids, judgments) for m, doc_ids in methods.items()}
            per_query.append(dict(query_id=query_id, query_text=query_info[query_id]["query_text"],
                                  focus_company=query_info[query_id]["focus_company"], answer_status=answer,
                                  relevant_docs=[d for d, label in judgments.items() if label == 1],
                                  unknown_docs=[d for d, label in judgments.items() if label is None],
                                  first_relevant_rank={m: next((i for i, d in enumerate(ranking, 1)
                                                                if judgments[d] == 1), None)
                                                       for m, ranking in methods.items()},
                                  scores=scores))
        summary = {}
        for metric in ("p_at_5", "mrr_at_10"):
            eligible = [q for q in per_query if q["answer_status"] == "answerable"
                        and all(s[metric] is not None for s in q["scores"].values())]
            summary[metric] = {"paired_queries": [q["query_id"] for q in eligible],
                               "means": {m: mean(q["scores"][m][metric] for q in eligible)
                                         if eligible else None for m in ("bm25", "tfidf")}}
        report["splits"][split] = dict(
            documents=len(docs), queries=len(rankings), relevant=counts[1], nonrelevant=counts[0],
            unknown=counts[None], judgment_coverage=(counts[1] + counts[0]) / counts.total(),
            answer_counts=dict(Counter(q["answer_status"] for q in per_query)),
            no_answer_with_hits={m: sum(q["answer_status"] == "no_answer" and
                                        q["scores"][m]["returned_count"] > 0 for q in per_query)
                                 for m in ("bm25", "tfidf")},
            metrics=summary, per_query=per_query)
    prefix = "reviewed_" if review else ""
    for name, value in [(prefix + "judgments.json", labels), (prefix + "scores.json", report)]:
        (ROOT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT.parents[1]))
    output = score_run(review="--review" in sys.argv)
    for split, result in output["splits"].items():
        print(split, {k: v for k, v in result.items() if k != "per_query"})
