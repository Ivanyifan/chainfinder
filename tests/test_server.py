import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from chainfinder.server import Application, make_handler


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = Application.from_files(demo=True)
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cls.app))
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def get(self, path):
        return urlopen(self.base + path, timeout=5)

    def test_status_labels_synthetic_corpus(self):
        with self.get("/api/status") as response:
            status = json.load(response)
        self.assertEqual(status["dataset"], "demo")
        self.assertEqual(status["documents"], 6)

    def test_search_returns_evidence_and_direction(self):
        with self.get("/api/search?q=transformers&company=GridForge&relation=downstream") as response:
            body = json.load(response)
        self.assertGreater(body["total_returned"], 0)
        result = body["results"][0]
        self.assertEqual(result["doc_id"], "demo_transformers")
        self.assertEqual(result["relations"][0]["customer"], "Prairie Grid Utility")
        self.assertEqual(result["relations"][0]["status"], "needs_review")
        self.assertIn("char_start", result)

    def test_parameter_errors_are_json_400(self):
        for query in ["q=x&method=unknown", "q=x&limit=51", "q=x&limit=no", "q=x&relation=upstream", "q=x&q=y", "q=" + "a" * 501]:
            with self.subTest(query=query[:80]):
                with self.assertRaises(HTTPError) as caught:
                    self.get("/api/search?" + query)
                self.assertEqual(caught.exception.code, 400)
                self.assertIn("error", json.load(caught.exception))

    def test_path_traversal_cannot_read_corpus(self):
        for path in ["/static/../data/demo_corpus.json", "/data/demo_corpus.json", "/static/%2e%2e/data/demo_corpus.json"]:
            with self.assertRaises(HTTPError) as caught:
                self.get(path)
            self.assertEqual(caught.exception.code, 404)

    def test_host_rebinding_rejected(self):
        request = Request(self.base + "/api/status", headers={"Host": "attacker.example"})
        with self.assertRaises(HTTPError) as caught:
            urlopen(request, timeout=5)
        self.assertEqual(caught.exception.code, 403)

    def test_static_assets_and_content_policy(self):
        for path in ["/", "/static/app.js", "/static/styles.css"]:
            with self.get(path) as response:
                self.assertEqual(response.status, 200)
                self.assertIn("script-src 'self'", response.headers["Content-Security-Policy"])
                self.assertGreater(len(response.read()), 100)


if __name__ == "__main__":
    unittest.main()
