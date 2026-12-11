"""Fetch public HTML sources without using the manifest's development labels.

Only the six SOURCE_FIELDS below are copied from the manifest. SHA-256 hashes
refer to the cleaned, UTF-8-encoded text, not the original HTTP response body.
Failures stay visible in the report; no summaries or labels replace articles.
"""

from __future__ import annotations

import codecs
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from html import unescape
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


SOURCE_FIELDS = ("id", "title", "url", "published_date", "company", "source_type")
USER_AGENT = "ChainFinder-CS410-demo/0.1 (educational public-source research)"
_SKIP = {
    "script", "style", "nav", "footer", "header", "form", "aside", "head",
    "noscript", "template", "svg", "canvas", "iframe", "button", "select",
}
_VOID = {
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
    "meta", "param", "source", "track", "wbr",
}
_BLOCK = {
    "address", "article", "blockquote", "br", "dd", "div", "dl", "dt",
    "figcaption", "figure", "h1", "h2", "h3", "h4", "h5", "h6", "hr",
    "li", "main", "ol", "p", "pre", "section", "table", "td", "th",
    "tr", "ul",
}


class _ArticleParser(HTMLParser):
    """Retain visible body text and candidate article/main regions."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.frames: list[dict[str, Any]] = []
        self.candidates: list[dict[str, Any]] = []

    def _suppressed(self) -> bool:
        return bool(self.frames and self.frames[-1]["suppressed"])

    def _append(self, value: str) -> None:
        if self._suppressed():
            return
        self.parts.append(value)
        for frame in self.frames:
            if frame["candidate"] is not None:
                frame["candidate"]["parts"].append(value)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_map = dict(attrs)
        role = (attrs_map.get("role") or "").lower()
        suppressed = (
            self._suppressed() or tag in _SKIP or "hidden" in attrs_map
            or (attrs_map.get("aria-hidden") or "").lower() == "true"
            or role in {"navigation", "banner", "contentinfo"}
        )
        if tag in _BLOCK and not suppressed:
            self._append("\n")
        if tag in _VOID:
            return
        candidate = None
        if tag in {"article", "main"} and not suppressed:
            candidate = {"tag": tag, "parts": []}
            self.candidates.append(candidate)
        self.frames.append({"tag": tag, "suppressed": suppressed, "candidate": candidate})

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in _VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag in _VOID:
            return
        for index in range(len(self.frames) - 1, -1, -1):
            if self.frames[index]["tag"] == tag:
                if tag in _BLOCK:
                    self._append("\n")
                # Recover from ordinary malformed HTML by closing nested frames.
                del self.frames[index:]
                return

    def handle_data(self, data: str) -> None:
        self._append(data)


def _clean(parts: list[str]) -> str:
    text = "".join(parts).replace("\xa0", " ")
    lines = [re.sub(r"[\t\r\f\v ]+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line).strip()


def parse_html(html: str) -> str:
    """Return visible article/main text, falling back to cleaned body text.

    Prefer the longest substantial article, then the longest substantial main
    region. HTML comments and skipped elements never contribute text. This is
    conservative tag-based extraction, not a full readability implementation.
    """
    parser = _ArticleParser()
    parser.feed(html)
    parser.close()
    for tag in ("article", "main"):
        candidates = [
            _clean(candidate["parts"])
            for candidate in parser.candidates if candidate["tag"] == tag
        ]
        candidates = [candidate for candidate in candidates if len(candidate) >= 100]
        if candidates:
            return max(candidates, key=len)
    return _clean(parser.parts)


def _validate_url(url: str) -> None:
    parsed = urlsplit(url)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Only absolute public-source HTTP/HTTPS URLs are supported")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Source URLs must not contain credentials")


class _HTTPOnlyRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _validate_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _decode_html(payload: bytes, charset: str | None) -> str:
    if not charset:
        if payload.startswith(codecs.BOM_UTF8):
            charset = "utf-8-sig"
        elif payload.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
            charset = "utf-16"
        else:
            meta = re.search(
                br"<meta\b[^>]*charset\s*=\s*[\"']?\s*([a-zA-Z0-9._-]+)",
                payload[:8192], re.IGNORECASE,
            )
            charset = meta.group(1).decode("ascii") if meta else "utf-8"
    try:
        codecs.lookup(charset)
    except LookupError:
        charset = "utf-8"
    return payload.decode(charset, errors="replace")


def _reject_access_page(html: str, text: str) -> None:
    """Reject recognizable access/error interstitials, even if they are lengthy."""
    marker = re.search(r"<title\b[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
    title = unescape(re.sub(r"<[^>]+>", "", marker.group(1))).strip().lower() if marker else ""
    markers = (
        "access denied", "just a moment", "attention required", "request rejected",
        "robot or human", "verify you are human", "checking your browser",
    )
    if any(title.startswith(prefix) for prefix in markers):
        raise ValueError("Source returned an access-verification/error page")
    if text.lower().lstrip().startswith(("access denied", "request rejected", "verify you are human")):
        raise ValueError("Source returned an access-verification/error page")


def fetch_document(source: dict, timeout: float = 12, max_bytes: int = 8_000_000) -> dict:
    """Download and clean one HTML document; raise on failed/short responses."""
    if not isinstance(source, dict):
        raise ValueError("A source entry must be an object")
    if timeout <= 0 or max_bytes <= 0:
        raise ValueError("timeout and max_bytes must be positive")
    for key in SOURCE_FIELDS:
        if key in source and not isinstance(source[key], str):
            raise ValueError(f"Source metadata {key!r} must be a string")
    if not source.get("id") or not source.get("url"):
        raise ValueError("Source id and url are required")
    _validate_url(source["url"])
    request = Request(source["url"], headers={
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml;q=0.9",
        "Accept-Encoding": "identity",
    })
    opener = build_opener(_HTTPOnlyRedirects())
    with opener.open(request, timeout=timeout) as response:
        _validate_url(response.geturl())
        content_type = response.headers.get_content_type()
        if content_type not in {"text/html", "application/xhtml+xml"}:
            raise ValueError(f"Unsupported content type: {content_type}")
        content_length = response.headers.get("Content-Length")
        if content_length and content_length.isdigit() and int(content_length) > max_bytes:
            raise ValueError(f"Response exceeds max_bytes={max_bytes}")
        payload = response.read(max_bytes + 1)
        if len(payload) > max_bytes:
            raise ValueError(f"Response exceeds max_bytes={max_bytes}")
        html = _decode_html(payload, response.headers.get_content_charset())
    text = parse_html(html)
    _reject_access_page(html, text)
    if len(text) < 100:
        raise ValueError(f"Insufficient article text: {len(text)} characters (minimum 100)")
    document = {key: source.get(key, "") for key in SOURCE_FIELDS}
    document.update({
        "accessed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "text": text,
        "content_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    })
    return document


def _atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def fetch_manifest(manifest_path, output_path, timeout=12, max_bytes=8_000_000) -> dict:
    """Fetch up to eight sources concurrently; write successful documents atomically.

    The returned report has total/succeeded/failed counts and a results list in
    manifest order. Individual failures do not abort other downloads. Invalid
    top-level JSON, invalid limits, or an output write failure still raise.
    """
    if timeout <= 0 or max_bytes <= 0:
        raise ValueError("timeout and max_bytes must be positive")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8-sig"))
    if not isinstance(manifest, list):
        raise ValueError("Manifest must be a JSON list")

    def fetch_entry(entry):
        identity = {
            "id": entry.get("id", "") if isinstance(entry, dict) else "",
            "url": entry.get("url", "") if isinstance(entry, dict) else "",
        }
        try:
            document = fetch_document(entry, timeout=timeout, max_bytes=max_bytes)
            return document, {**identity, "status": "ok", "characters": len(document["text"])}
        except Exception as exc:
            return None, {**identity, "status": "error", "error": f"{type(exc).__name__}: {exc}"}

    if manifest:
        with ThreadPoolExecutor(max_workers=min(8, len(manifest))) as pool:
            outcomes = list(pool.map(fetch_entry, manifest))
    else:
        outcomes = []
    documents = [document for document, _ in outcomes if document is not None]
    destination = Path(output_path)
    _atomic_write_json(destination, documents)
    return {
        "total": len(manifest), "succeeded": len(documents),
        "failed": len(manifest) - len(documents), "output_path": str(destination.resolve()),
        "results": [result for _, result in outcomes],
    }
