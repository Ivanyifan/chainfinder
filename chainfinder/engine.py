"""Small, dependency-free retrieval engine for the ChainFinder prototype.

Relationship extraction deliberately produces *review candidates*, not verified
supply-chain facts. Only a few explicit, affirmative sentence patterns qualify.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable


STOP_WORDS = frozenset(
    "a an and are as at be been being by for from had has have he her his i in "
    "is it its of on or our she that the their them they this those to was we "
    "were which who with you your".split()
)
TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?", re.IGNORECASE)
UNSUPPORTED_ASSERTION = re.compile(
    r"\b(?:no|not|never|without|neither|deny|denies|denied|denying|unlikely|"
    r"failed|fails|failure|ceased|stopped|terminated|may|might|could|would|will|"
    r"shall|plans?|planned|planning|intends?|intended|intending|hopes?|hoped|"
    r"explore|explores|exploring|seeks?|seeking|considers?|considered|considering|"
    r"potential|proposed|aims?|aimed|aiming|expected|expects?|rumors?|rumored)\b"
    r"|\b(?:isn't|aren't|wasn't|weren't|doesn't|don't|didn't|hasn't|haven't|"
    r"couldn't|wouldn't|won't|can't|cannot)\b",
    re.IGNORECASE,
)
SUPPLY_VERB = r"(?:suppl(?:y|ies|ied)|provid(?:e|es|ed)|deliver(?:s|ed)?)"
SUPPLY_TO = re.compile(
    rf"\s*(?:(?:has|have|had)\s+)?(?:(?:already|currently|regularly)\s+)?"
    rf"{SUPPLY_VERB}\b[^;.!?]{{0,160}}\bto\s*",
    re.IGNORECASE,
)
SUPPLY_DIRECT = re.compile(
    rf"\s*(?:(?:has|have|had)\s+)?{SUPPLY_VERB}\s*", re.IGNORECASE
)
SELECTED = re.compile(
    r"\s*(?:(?:has|have|had)\s+)?(?:selected|chose|chosen|appointed|contracted)\s*",
    re.IGNORECASE,
)
SUPPLIER_TO = re.compile(
    r"\s*(?:is|was|has been)\s+(?:a|an|the)\s+(?:key\s+|major\s+)?"
    r"supplier\s+(?:of\s+[^;.!?]{1,80}\s+)?to\s*",
    re.IGNORECASE,
)
# These patterns describe an order/award event, not completed delivery. They
# intentionally require a finite past/perfect verb and an explicit counterparty.
ANNOUNCEMENT_PREFIX = (
    r"(?:(?:today|yesterday|recently)\s+)?"
    r"(?:(?:announced|confirmed|reported)\s+that\s+it\s+)?"
)
PERFECT_PREFIX = r"(?:(?:has|have|had)\s+)?(?:(?:successfully|recently)\s+)?"
COUNTERPARTY_DESCRIPTION = (
    r"(?:(?:the\s+)?(?:municipal\s+|public\s+)?"
    r"(?:utility|company|manufacturer|operator|developer)\s+of\s+)?"
)
ORDER_FROM = re.compile(
    rf"\s*{ANNOUNCEMENT_PREFIX}{PERFECT_PREFIX}"
    rf"(?:received|secured|won|booked)\s+(?:a|an|the)\s+"
    rf"(?:order|contract)\s+from\s+{COUNTERPARTY_DESCRIPTION}",
    re.IGNORECASE,
)
AWARDED_BY = re.compile(
    rf"\s*{ANNOUNCEMENT_PREFIX}(?:was|were|has been|have been|had been)\s+"
    rf"awarded\s+(?:a|an|the)\s+(?:contract|order)\s+by\s+"
    rf"{COUNTERPARTY_DESCRIPTION}",
    re.IGNORECASE,
)
PLACED_WITH = re.compile(
    rf"\s*{ANNOUNCEMENT_PREFIX}{PERFECT_PREFIX}placed\s+(?:a|an|the)\s+"
    rf"order\s+with\s*", re.IGNORECASE,
)
ORDER_CONTEXT_UNCERTAINTY = re.compile(
    r"\b(?:if|unless|whether|assuming|hypothetically|alleged|allegedly|"
    r"reportedly|disputed|unconfirmed)\b", re.IGNORECASE,
)
ORDER_WITHDRAWAL = re.compile(
    r"\b(?:canceled|cancelled|cancellation|terminated|termination|revoked|"
    r"rescinded|withdrawn|unsigned|refused|rejected)\b"
    r"|\b(?:not|never)\s+(?:been\s+)?(?:signed|finalized|confirmed)\b",
    re.IGNORECASE,
)


def _mask_parentheticals(text: str) -> str:
    """Hide parenthetical aliases/tickers without changing character positions.

    A full legal name before ``(short name)`` remains the grammatical subject.
    This avoids turning a subsidiary's local shorthand into a separate parent
    company mention. Parenthetical entities are deliberately not extracted.
    """
    depth = 0
    characters = []
    for character in text:
        if character == "(":
            depth += 1
            characters.append(" ")
        elif character == ")" and depth:
            depth -= 1
            characters.append(" ")
        else:
            characters.append(" " if depth else character)
    return "".join(characters)


def tokenize(text: str) -> list[str]:
    """Use the same case-insensitive tokenization for documents and queries."""
    return [
        token for token in TOKEN_RE.findall(str(text).casefold())
        if token not in STOP_WORDS
    ]


def build_passages(
    documents: Iterable[dict], max_words: int = 180, overlap_words: int = 25
) -> list[dict]:
    """Split paragraphs into overlapping windows without losing source text.

    ``char_start`` and ``char_end`` refer to offsets in the original document.
    Short paragraphs stay intact, and long ones receive bounded word overlap.
    Passage identifiers are deterministic within each document.
    """
    if not isinstance(max_words, int) or max_words <= 0:
        raise ValueError("max_words must be a positive integer")
    if not isinstance(overlap_words, int) or not 0 <= overlap_words < max_words:
        raise ValueError("overlap_words must satisfy 0 <= overlap_words < max_words")

    passages = []
    seen_ids = set()
    for document in documents:
        doc_id = str(document.get("id", "")).strip()
        if not doc_id or doc_id in seen_ids:
            raise ValueError("Each document must have a unique, nonempty id")
        seen_ids.add(doc_id)
        source_text = str(document.get("text") or "")
        paragraph_start = 0
        paragraph_spans = []
        for separator in re.finditer(r"\n\s*\n", source_text):
            paragraph_spans.append((paragraph_start, separator.start()))
            paragraph_start = separator.end()
        paragraph_spans.append((paragraph_start, len(source_text)))

        passage_index = 0
        for paragraph_index, (start, end) in enumerate(paragraph_spans):
            words = list(re.finditer(r"\S+", source_text[start:end]))
            word_start = 0
            while word_start < len(words):
                word_end = min(word_start + max_words, len(words))
                char_start = start + words[word_start].start()
                char_end = start + words[word_end - 1].end()
                passage = {
                    key: document.get(key, "") for key in (
                        "title", "url", "published_date", "company",
                        "source_type", "accessed_at",
                    )
                }
                passage.update({
                    "id": f"{doc_id}:p{passage_index:04d}",
                    "doc_id": doc_id,
                    "text": source_text[char_start:char_end],
                    "paragraph_index": paragraph_index,
                    "char_start": char_start,
                    "char_end": char_end,
                })
                passages.append(passage)
                passage_index += 1
                if word_end == len(words):
                    break
                word_start = word_end - overlap_words
    return passages


def _alias_pattern(aliases: Iterable[str]) -> re.Pattern:
    names = sorted(set(aliases), key=lambda value: (-len(value), value.casefold()))
    return re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(name) for name in names) + r")(?!\w)",
        re.IGNORECASE,
    )


class SearchEngine:
    """In-memory BM25/TF-IDF index with conservative relationship candidates."""

    def __init__(self, passages: Iterable[dict], entities: Iterable[dict] | None = None):
        self.passages = [dict(passage) for passage in passages]
        self.term_counts = [Counter(tokenize(p.get("text", ""))) for p in self.passages]
        self.lengths = [sum(counts.values()) for counts in self.term_counts]
        self.average_length = sum(self.lengths) / len(self.lengths) if self.lengths else 0
        self.document_frequency = Counter()
        for counts in self.term_counts:
            self.document_frequency.update(counts.keys())
        document_count = len(self.passages)
        self.bm25_idf = {
            term: math.log(1 + (document_count - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in self.document_frequency.items()
        }
        self.tfidf_idf = {
            term: 1 + math.log((1 + document_count) / (1 + frequency))
            for term, frequency in self.document_frequency.items()
        }
        self.tfidf_vectors = [self._tfidf(counts) for counts in self.term_counts]
        self.tfidf_norms = [self._norm(vector) for vector in self.tfidf_vectors]

        if entities is None:
            companies = {str(p.get("company") or "").strip() for p in self.passages}
            entities = [{"name": name, "aliases": []} for name in sorted(companies) if name]
        self.entity_aliases: dict[str, set[str]] = {}
        self.alias_to_entity: dict[str, str] = {}
        for entity in entities:
            name = str(entity.get("name") or "").strip()
            if not name:
                continue
            aliases = {name, *(str(alias).strip() for alias in entity.get("aliases", []))}
            aliases.discard("")
            self.entity_aliases.setdefault(name, set()).update(aliases)
            for alias in aliases:
                previous = self.alias_to_entity.get(alias.casefold())
                if previous is not None and previous != name:
                    raise ValueError(f"Ambiguous entity alias: {alias}")
                self.alias_to_entity[alias.casefold()] = name
        self.entity_patterns = {
            name: _alias_pattern(aliases) for name, aliases in self.entity_aliases.items()
        }
        self.relations = [self._extract_relations(p.get("text", "")) for p in self.passages]

    def _tfidf(self, counts: Counter) -> dict[str, float]:
        return {
            term: (1 + math.log(frequency)) * self.tfidf_idf[term]
            for term, frequency in counts.items() if term in self.tfidf_idf
        }

    @staticmethod
    def _norm(vector: dict[str, float]) -> float:
        return math.sqrt(sum(weight * weight for weight in vector.values()))

    def _extract_relations(self, text: str) -> list[dict]:
        candidates = []
        seen = set()
        # Avoid splitting a common organization suffix such as "Inc. supplies".
        sentences = re.split(r"(?<=[!?])\s+|(?<=\.)\s+(?=[A-Z])|\n+", text)
        for raw_sentence in sentences:
            sentence = raw_sentence.strip()
            if not sentence:
                continue
            if re.search(r"\b(?:compared|relative|according|similar|due|thanks)\s+to\b", sentence, re.I):
                continue
            matching_text = _mask_parentheticals(sentence)
            mentions = []
            for name, pattern in self.entity_patterns.items():
                mentions.extend((m.start(), m.end(), name) for m in pattern.finditer(matching_text))
            # Keep the longest match where a short alias overlaps a full name.
            mentions.sort(key=lambda item: (item[0], -(item[1] - item[0]), item[2]))
            nonoverlapping = []
            for mention in mentions:
                if not nonoverlapping or mention[0] >= nonoverlapping[-1][1]:
                    nonoverlapping.append(mention)
            for index in range(len(nonoverlapping) - 1):
                left, right = nonoverlapping[index:index + 2]
                if left[2] == right[2]:
                    continue
                between = matching_text[left[1]:right[0]]
                next_start = nonoverlapping[index + 2][0] if index + 2 < len(nonoverlapping) else len(sentence)
                suffix = matching_text[right[1]:next_start]
                supplier = customer = None
                assertion_type = "explicit_supply_statement"
                # Scope uncertainty to the actual order clause. A received
                # order may legitimately say it "will" be delivered later.
                # Cancellation/unsigned status anywhere remains a reason to
                # skip the event. All evidence still needs human review.
                order_context = sentence[:right[1]]
                order_is_asserted = not (
                    UNSUPPORTED_ASSERTION.search(order_context)
                    or ORDER_CONTEXT_UNCERTAINTY.search(order_context)
                    or ORDER_WITHDRAWAL.search(sentence)
                )
                if order_is_asserted and (ORDER_FROM.fullmatch(between) or AWARDED_BY.fullmatch(between)):
                    supplier, customer = left[2], right[2]
                    assertion_type = "announced_order"
                elif order_is_asserted and PLACED_WITH.fullmatch(between):
                    supplier, customer = right[2], left[2]
                    assertion_type = "announced_order"
                elif not UNSUPPORTED_ASSERTION.search(sentence):
                    if SUPPLY_TO.fullmatch(between) or SUPPLIER_TO.fullmatch(between):
                        supplier, customer = left[2], right[2]
                    elif SUPPLY_DIRECT.fullmatch(between) and re.match(r"\s+with\b", suffix, re.I):
                        supplier, customer = left[2], right[2]
                    elif SELECTED.fullmatch(between) and re.match(rf"\s+to\s+{SUPPLY_VERB}\b", suffix, re.I):
                        supplier, customer = right[2], left[2]
                if supplier is None:
                    continue
                key = (supplier, customer, sentence)
                if key in seen:
                    continue
                seen.add(key)
                candidates.append({
                    "supplier": supplier,
                    "customer": customer,
                    "evidence": sentence,
                    "assertion_type": assertion_type,
                    "confidence": "rule_candidate",
                    "status": "needs_review",
                })
        return candidates

    def _company_identity(self, company: str) -> tuple[str, re.Pattern]:
        canonical = self.alias_to_entity.get(company.strip().casefold(), company.strip())
        return canonical, self.entity_patterns.get(canonical) or _alias_pattern([canonical])

    def search(
        self, query: str, method: str = "bm25", limit: int = 10,
        company: str | None = None, relation: str | None = None,
    ) -> list[dict]:
        """Return ranked passages and explicitly labeled relationship candidates.

        ``upstream`` means suppliers of ``company``; ``downstream`` means its
        customers. Direction filters require a target company and a matching
        explicit candidate. A plain company filter also allows textual mentions.
        Empty queries and queries with no indexed tokens return no results.
        """
        if method not in {"bm25", "tfidf"}:
            raise ValueError("method must be 'bm25' or 'tfidf'")
        if relation not in {None, "upstream", "downstream"}:
            raise ValueError("relation must be None, 'upstream', or 'downstream'")
        if relation and not (company and company.strip()):
            raise ValueError("A company is required for a directional relation filter")
        if limit <= 0:
            return []
        query_counts = Counter(term for term in tokenize(query) if term in self.document_frequency)
        if not query_counts:
            return []

        query_vector = self._tfidf(query_counts) if method == "tfidf" else {}
        query_norm = self._norm(query_vector)
        canonical = pattern = None
        if company and company.strip():
            canonical, pattern = self._company_identity(company)
        results = []
        for index, passage in enumerate(self.passages):
            candidates = self.relations[index]
            if pattern and not (
                pattern.search(str(passage.get("company") or ""))
                or pattern.search(passage.get("text", ""))
            ):
                continue
            if relation:
                target_role = "customer" if relation == "upstream" else "supplier"
                candidates = [candidate for candidate in candidates if candidate[target_role] == canonical]
                if not candidates:
                    continue
            if method == "bm25":
                score = 0.0
                k1, b = 1.5, 0.75
                length_factor = 1 - b + b * self.lengths[index] / (self.average_length or 1)
                for term in query_counts:
                    frequency = self.term_counts[index].get(term, 0)
                    if frequency:
                        score += self.bm25_idf[term] * frequency * (k1 + 1) / (frequency + k1 * length_factor)
            else:
                norm = self.tfidf_norms[index] * query_norm
                dot_product = sum(
                    weight * self.tfidf_vectors[index].get(term, 0)
                    for term, weight in query_vector.items()
                )
                score = dot_product / norm if norm else 0.0
            if score > 0:
                results.append({
                    **passage, "score": score,
                    "relations": [dict(candidate) for candidate in candidates],
                })
        results.sort(key=lambda result: (-result["score"], str(result.get("id", ""))))
        return results[:limit]
