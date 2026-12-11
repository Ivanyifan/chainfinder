import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from chainfinder.relation_view import load_run_results, make_relation_cards
from chainfinder.retrieval_eval import build_blind_judgment_pool, main, read_judge_responses
from chainfinder.server import Application


class JudgeImportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.jobs_path = self.root / "jobs.jsonl"
        self.responses_path = self.root / "responses.jsonl"
        documents = [{"id": "d1", "text": "Alpha supplies Beta."}, {"id": "d2", "text": "Other news."}]
        self.jobs = build_blind_judgment_pool({"query_id": "q1", "query": "Alpha"}, {"bm25": ["d1", "d2"]}, documents)
        self.responses = [
            {"job_id": j["job_id"], "model_id": "mock/judge", "output": {
                "label": "relevant" if j["doc_id"] == "d1" else "uncertain",
                "evidence_quote": "Alpha supplies Beta." if j["doc_id"] == "d1" else "",
                "reason": "Test fixture.",
            }} for j in reversed(self.jobs)
        ]
        self.write_rows(self.jobs_path, self.jobs)

    def write_rows(self, path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def test_reordered_responses_score_through_cli(self):
        self.write_rows(self.responses_path, self.responses)
        labels, models = read_judge_responses(self.jobs_path, self.responses_path)
        self.assertEqual(labels, {"q1": {"d1": 1, "d2": None}})
        self.assertEqual(models, ["mock/judge"])
        rankings = self.root / "rankings.json"
        rankings.write_text('[{"query_id":"q1","bm25":["d1"],"tfidf":["d1"]}]')
        report = self.root / "report.json"
        with contextlib.redirect_stdout(io.StringIO()):
            main(["score", "--jobs", str(self.jobs_path), "--judgments", str(self.responses_path),
                  "--rankings", str(rankings), "--output", str(report)])
        result = json.loads(report.read_text())
        self.assertEqual(result["summary"]["label_source"], "mock")
        self.assertEqual(result["per_query"][0]["bm25"]["mrr_at_10"], 1.0)

    def test_rejects_unmatched_duplicate_or_missing_responses(self):
        for rows in [self.responses[:-1], self.responses + self.responses[:1],
                     [dict(self.responses[0], job_id="other"), self.responses[1]]]:
            with self.subTest(rows=rows):
                self.write_rows(self.responses_path, rows)
                with self.assertRaises(ValueError):
                    read_judge_responses(self.jobs_path, self.responses_path)

    def test_rejects_invented_quotes_and_invalid_output(self):
        for changes in [{"evidence_quote": "invented"}, {"label": "relevant", "evidence_quote": " "},
                        {"reason": ""}, {"label": "yes"}, {"extra": True}]:
            with self.subTest(changes=changes):
                first = self.responses[0]
                rows = [dict(first, output={**first["output"], **changes}), self.responses[1]]
                self.write_rows(self.responses_path, rows)
                with self.assertRaises(ValueError):
                    read_judge_responses(self.jobs_path, self.responses_path)

    def test_simulation_visible_in_status_and_card(self):
        status = {"run_id": "demo", "simulation": True, "label_source": "mock", "integrity_ok": True}
        with patch("chainfinder.relation_view.pipeline.status", return_value=status):
            run = load_run_results(self.root)
            api_run = Application.from_run(self.root).status()["llm_run"]
        self.assertTrue(run["simulation"])
        self.assertTrue(api_run["simulation"])
        self.assertEqual(api_run["label_source"], "mock")
        cards = make_relation_cards([{"doc_id": "d1", "label_source": "mock",
                                      "verification_status": "mock_supported"}], {})
        self.assertEqual(cards[0]["display_badge"], "Simulated verification")
