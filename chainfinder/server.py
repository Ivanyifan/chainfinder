"""Read-only, loopback HTTP interface for the local research prototype."""

from __future__ import annotations

import json
import mimetypes
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .engine import SearchEngine, build_passages
from .relation_view import attach_cards_to_hits, load_run_results, make_relation_cards

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


class Application:
    def __init__(self, documents, entities, dataset, static_dir=None, passages=None, run_data=None):
        if dataset not in {"demo", "official"}:
            raise ValueError("Unknown dataset type")
        self.documents = documents
        self.entities = entities
        self.dataset = dataset
        self.static_dir = Path(static_dir or PROJECT_ROOT / "static").resolve()
        self.passages = list(passages) if passages is not None else build_passages(documents)
        self.engine = SearchEngine(self.passages, entities)
        self.run_data = run_data
        if run_data is not None:
            self.supported_cards = make_relation_cards(run_data.get("machine_relations") or [], documents)
            self.quarantined_cards = make_relation_cards(run_data.get("quarantine") or [], documents)
            self.all_cards = self.supported_cards + self.quarantined_cards
        else:
            self.supported_cards = []
            self.quarantined_cards = []
            self.all_cards = []

    @classmethod
    def from_run(cls, run_dir, static_dir=None):
        run_data = load_run_results(run_dir)
        documents = run_data.get("documents") or []
        passages = run_data.get("passages") or []
        entities = run_data.get("entities") or []
        return cls(
            documents=documents,
            entities=entities,
            dataset="official",
            static_dir=static_dir,
            passages=passages,
            run_data=run_data,
        )

    @classmethod
    def from_files(cls, corpus=None, entities=None, demo=False):
        corpus_path = Path(corpus) if corpus else PROJECT_ROOT / "data" / "corpus.json"
        use_demo = demo or (corpus is None and not corpus_path.exists())
        if use_demo:
            corpus_path = PROJECT_ROOT / "data" / "demo_corpus.json"
        entity_path = Path(entities) if entities else PROJECT_ROOT / "data" / (
            "demo_entities.json" if use_demo else "entities.json"
        )
        documents = read_json(corpus_path)
        if not isinstance(documents, list) or not documents:
            raise ValueError(f"Corpus must be a nonempty JSON document list: {corpus_path}")
        if not all(isinstance(d, dict) and isinstance(d.get("text"), str) and d["text"].strip() for d in documents):
            raise ValueError("Each document must contain nonempty text")
        return cls(documents, read_json(entity_path), "demo" if use_demo else "official")

    def status(self):
        dates = [str(d.get("accessed_at") or "") for d in self.documents]
        payload = {
            "documents": len(self.documents),
            "passages": len(self.passages),
            "entities": self.entities,
            "dataset": self.dataset,
            "corpus_updated_at": max(dates, default=""),
            "relation_mode": "llm_run" if self.run_data is not None else "rule_baseline",
            "limitations": [
                "Small, curated collection; absence of a result is not evidence of no relationship.",
                "Dictionary-based company matching and explicit sentence patterns have limited recall.",
                "All relationship candidates need human review; announcements do not prove completed delivery.",
                "BM25 and TF-IDF are lexical baselines, with no semantic model or live search.",
                "The seed evaluation uses development labels, not an independent research test set.",
            ],
        }
        if self.run_data is not None:
            payload["llm_run"] = {
                "run_id": self.run_data.get("run_id"),
                "state": self.run_data.get("state"),
                "integrity_ok": self.run_data.get("integrity_ok"),
                "is_precomputed": True,
                "label_source": self.run_data.get("label_source", "llm"),
                "simulation": bool(self.run_data.get("simulation")),
                "models": self.run_data.get("models") or {},
                "counts": {
                    **(self.run_data.get("counts") or {}),
                    "supported_cards": len(self.supported_cards),
                    "quarantined_cards": len(self.quarantined_cards),
                },
                "error": self.run_data.get("error"),
            }
        return payload

    def search(self, params):
        def one(name, default=""):
            values = params.get(name, [default])
            if len(values) != 1:
                raise ValueError(f"Parameter {name} must appear once")
            return values[0].strip()

        query = one("q")
        if len(query) > 500:
            raise ValueError("Query must be at most 500 characters")
        method = one("method", "bm25")
        try:
            limit = int(one("limit", "10"))
        except ValueError:
            raise ValueError("limit must be an integer from 1 to 50") from None
        if not 1 <= limit <= 50:
            raise ValueError("limit must be an integer from 1 to 50")
        company, relation = one("company") or None, one("relation") or None
        if company and len(company) > 200:
            raise ValueError("Company name must be at most 200 characters")
        started = time.perf_counter()

        if self.run_data is not None:
            if relation not in {None, "upstream", "downstream"}:
                raise ValueError("relation must be None, 'upstream', or 'downstream'")
            if relation and not company:
                raise ValueError("A company is required for a directional relation filter")
            raw_limit = max(len(self.passages), limit) if relation else limit
            raw_hits = self.engine.search(query, method, raw_limit, company, None)
            attached = attach_cards_to_hits(raw_hits, self.all_cards)
            if relation:
                canonical, _ = self.engine._company_identity(company)
                target_role = "customer" if relation == "upstream" else "supplier"
                filtered = []
                for hit in attached:
                    matched_supported = [
                        card for card in hit["relations"]
                        if card.get(target_role) == canonical
                    ]
                    if matched_supported:
                        hit["relations"] = matched_supported
                        hit["relation_cards"] = list(matched_supported)
                        filtered.append(hit)
                results = filtered[:limit]
            else:
                results = attached[:limit]
            return {
                "query": query,
                "method": method,
                "relation_mode": "llm_run",
                "llm_run_state": self.run_data.get("state"),
                "llm_run_id": self.run_data.get("run_id"),
                "is_precomputed": True,
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                "total_returned": len(results),
                "results": results,
            }

        results = self.engine.search(query, method, limit, company, relation)
        return {
            "query": query, "method": method,
            "relation_mode": "rule_baseline",
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
            "total_returned": len(results), "results": results,
        }


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        server_version = "ChainFinder/0.1"

        def send_content(self, body, status=200, content_type="application/json; charset=utf-8"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def json_response(self, payload, status=200):
            self.send_content(json.dumps(payload, ensure_ascii=False).encode("utf-8"), status)

        def do_GET(self):
            port = self.server.server_address[1]
            allowed = {f"localhost:{port}", f"127.0.0.1:{port}"}
            if port == 80:
                allowed.update({"localhost", "127.0.0.1"})
            if self.headers.get("Host", "").lower() not in allowed:
                self.json_response({"error": "Use this service through localhost or 127.0.0.1"}, 403)
                return
            parsed = urlsplit(self.path)
            try:
                if parsed.path == "/api/status":
                    self.json_response(app.status())
                elif parsed.path == "/api/search":
                    if len(parsed.query) > 5000:
                        raise ValueError("Query string is too long")
                    self.json_response(app.search(parse_qs(parsed.query, keep_blank_values=True, max_num_fields=12)))
                elif parsed.path in {"/", "/static/app.js", "/static/styles.css"}:
                    filename = "index.html" if parsed.path == "/" else parsed.path.rsplit("/", 1)[-1]
                    path = app.static_dir / filename
                    content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
                    self.send_content(path.read_bytes(), content_type=content_type + "; charset=utf-8")
                else:
                    self.json_response({"error": "Not found"}, 404)
            except ValueError as exc:
                self.json_response({"error": str(exc)}, 400)
            except OSError:
                self.json_response({"error": "A local application file could not be read"}, 500)

    return Handler


def serve(app, port=8765):
    with ThreadingHTTPServer(("127.0.0.1", port), make_handler(app)) as server:
        print(f"ChainFinder: http://127.0.0.1:{server.server_port}", flush=True)
        print(f"Dataset: {app.dataset}; {len(app.documents)} documents; {len(app.passages)} passages", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")
