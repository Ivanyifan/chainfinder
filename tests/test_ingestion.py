import hashlib
import io
import json
from email.message import Message
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from chainfinder.ingestion import fetch_document, fetch_manifest, parse_html


ARTICLE = ("Example Equipment received an order from Example Utility to supply "
           "three high-voltage transformers for the new distribution station. "
           "The project is scheduled for delivery next year.")
SOURCE = {
    "id": "example", "title": "Real article", "url": "https://example.org/news",
    "published_date": "2025-02-01", "company": "Example Equipment",
    "source_type": "official_announcement", "expected_supplier": "DO NOT LEAK",
    "expected_customer": "DO NOT LEAK", "relation_note": "FAKE LABEL BODY",
}


def response_for(payload, content_type="text/html; charset=utf-8", length=None):
    response = MagicMock()
    response.__enter__.return_value = response
    response.geturl.return_value = SOURCE["url"]
    response.headers = Message()
    response.headers["Content-Type"] = content_type
    if length is not None:
        response.headers["Content-Length"] = str(length)
    response.read.side_effect = io.BytesIO(payload).read
    return response


class ParseHtmlTests(unittest.TestCase):
    def test_article_priority_and_chrome_removal(self):
        html = ("<html><head><title>Head junk</title><script>ignore()</script></head>"
                "<body><nav>Menu item</nav><main><p>Related material outside article</p>"
                f"<article><h1>Order</h1><p>{ARTICLE}</p><!-- secret comment -->"
                "<style>not text</style><script>not text</script><aside>Ad</aside>"
                "<footer>Copyright</footer><form>Subscribe</form></article></main>"
                "<footer>Boilerplate</footer></body></html>")
        self.assertEqual(parse_html(html), "Order\n" + ARTICLE)

    def test_main_fallback_ignores_hidden_and_role_navigation(self):
        html = (f"<body><p>outside</p><main><p>{ARTICLE}</p>"
                "<div hidden>secret</div><div aria-hidden='true'>hidden</div>"
                "<div role='navigation'>nav</div><button>subscribe</button>"
                "</main></body>")
        self.assertEqual(parse_html(html), ARTICLE)

    def test_body_fallback_and_character_references(self):
        self.assertEqual(parse_html("<body><header>Header</header><p>A &amp; B<br>C</p>"
                                    "<p>nested <b>bold</b> text</p></body>"),
                         "A & B\nC\nnested bold text")

    def test_void_tag_does_not_suppress_following_content(self):
        self.assertEqual(parse_html("<body><input hidden><p>Visible</p></body>"), "Visible")


class FetchDocumentTests(unittest.TestCase):
    def fetch_with(self, response, **kwargs):
        with patch("chainfinder.ingestion.build_opener") as build:
            build.return_value.open.return_value = response
            document = fetch_document(SOURCE, **kwargs)
            self.assertEqual(build.return_value.open.call_args.kwargs["timeout"],
                             kwargs.get("timeout", 12))
            return document

    def test_metadata_whitelist_text_and_hash(self):
        document = self.fetch_with(response_for(f"<article>{ARTICLE}</article>".encode()))
        self.assertEqual(document["text"], ARTICLE)
        self.assertEqual(document["content_sha256"], hashlib.sha256(ARTICLE.encode()).hexdigest())
        self.assertNotIn("expected_supplier", document)
        self.assertNotIn("expected_customer", document)
        self.assertNotIn("relation_note", document)
        self.assertNotIn("DO NOT LEAK", json.dumps(document))
        self.assertEqual(document["url"], SOURCE["url"])
        self.assertTrue(document["accessed_at"].endswith("+00:00"))

    def test_header_and_meta_charset(self):
        article = ARTICLE + " Café"
        self.assertEqual(self.fetch_with(response_for(
            f"<main>{article}</main>".encode("cp1252"), "text/html; charset=windows-1252"
        ))["text"], article)
        self.assertEqual(self.fetch_with(response_for(
            f"<head><meta charset='windows-1252'></head><main>{article}</main>".encode("cp1252"),
            "text/html",
        ))["text"], article)

    def test_short_html_and_non_html_fail(self):
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            self.fetch_with(response_for(b"<p>Login required</p>"))
        with self.assertRaisesRegex(ValueError, "Unsupported content type"):
            self.fetch_with(response_for(b"%PDF", "application/pdf"))

    def test_long_access_challenge_is_not_a_document(self):
        challenge = ("<head><title>Just a moment...</title></head><main>"
                     "Verify that you are human. " + "Browser instructions. " * 20 + "</main>")
        with self.assertRaisesRegex(ValueError, "access-verification"):
            self.fetch_with(response_for(challenge.encode()))

    def test_stream_and_content_length_size_limits(self):
        with self.assertRaisesRegex(ValueError, "max_bytes"):
            self.fetch_with(response_for(b"x" * 101), max_bytes=100)
        with self.assertRaisesRegex(ValueError, "max_bytes"):
            self.fetch_with(response_for(b"x", length=101), max_bytes=100)

    def test_unsupported_urls_and_limits_do_not_request_network(self):
        with patch("chainfinder.ingestion.build_opener") as build:
            for url in ("file:///etc/passwd", "ftp://example.org/a", "/relative", "https://u:p@example.org"):
                with self.subTest(url=url), self.assertRaises(ValueError):
                    fetch_document({**SOURCE, "url": url})
            with self.assertRaises(ValueError):
                fetch_document(SOURCE, timeout=0)
            build.assert_not_called()


class ManifestTests(unittest.TestCase):
    def test_partial_failure_order_and_atomic_document_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            output = root / "corpus.json"
            rows = [{**SOURCE, "id": name} for name in ("first", "failed", "last")]
            manifest.write_text(json.dumps(rows), encoding="utf-8")
            output.write_text('[{"old":true}]', encoding="utf-8")

            def fetch(source, **kwargs):
                if source["id"] == "failed":
                    raise TimeoutError("test timeout")
                return {"id": source["id"], "text": ARTICLE}

            with patch("chainfinder.ingestion.fetch_document", side_effect=fetch):
                report = fetch_manifest(manifest, output)
            self.assertEqual((report["total"], report["succeeded"], report["failed"]), (3, 2, 1))
            self.assertEqual([r["id"] for r in report["results"]], ["first", "failed", "last"])
            self.assertIn("TimeoutError", report["results"][1]["error"])
            self.assertEqual([r["id"] for r in json.loads(output.read_text())], ["first", "last"])
            self.assertEqual(list(root.glob("*.tmp")), [])

    def test_invalid_manifest_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            output = root / "corpus.json"
            manifest.write_text('{}', encoding="utf-8")
            output.write_text('[]', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "JSON list"):
                fetch_manifest(manifest, output)
            self.assertEqual(output.read_text(), "[]")


if __name__ == "__main__":
    unittest.main()
