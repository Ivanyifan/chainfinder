"""Meaningful behavior checks for retrieval, provenance, and cautious extraction."""

import unittest

from chainfinder.engine import SearchEngine, build_passages


def document(identifier, text, company="Atlas Energy"):
    return {
        "id": identifier, "title": f"Source {identifier}",
        "url": f"https://example.test/{identifier}", "published_date": "2026-01-02",
        "company": company, "text": text, "source_type": "test_fixture",
        "accessed_at": "2026-10-22",
    }


ENTITIES = [
    {"name": "Atlas Energy", "aliases": ["Atlas"]},
    {"name": "Beacon Grid", "aliases": ["Beacon"]},
    {"name": "Cedar Industries", "aliases": ["Cedar"]},
]


class PassageTests(unittest.TestCase):
    def test_original_offsets_and_overlap_cover_every_source_word(self):
        text = "  one two three four five six seven eight\n\nNine ten eleven.  "
        passages = build_passages([document("doc", text)], max_words=4, overlap_words=1)
        self.assertEqual([p["id"] for p in passages], [f"doc:p{i:04d}" for i in range(4)])
        self.assertEqual(passages[0]["text"].split()[-1], passages[1]["text"].split()[0])
        covered = set()
        for passage in passages:
            self.assertEqual(passage["text"], text[passage["char_start"]:passage["char_end"]])
            self.assertEqual(passage["doc_id"], "doc")
            self.assertEqual(passage["url"], "https://example.test/doc")
            self.assertEqual(passage["published_date"], "2026-01-02")
            self.assertLessEqual(len(passage["text"].split()), 4)
            covered.update(range(passage["char_start"], passage["char_end"]))
        self.assertTrue(all(index in covered for index, char in enumerate(text) if not char.isspace()))
        self.assertEqual(passages[-1]["paragraph_index"], 1)

    def test_empty_document_and_argument_validation(self):
        self.assertEqual(build_passages([document("empty", " \n\n ")]), [])
        with self.assertRaises(ValueError):
            build_passages([], max_words=10, overlap_words=10)
        with self.assertRaises(ValueError):
            build_passages([document("same", "a"), document("same", "b")])


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.engine = SearchEngine(build_passages([
            document("relevant", "Transformers transformers transformers supply electric power."),
            document("weak", "A transformer factory discussed transformers amid unrelated office renovations and marketing plans."),
            document("irrelevant", "Banana cultivation and tropical fruit exports."),
        ]))

    def test_bm25_prefers_specific_repeated_match(self):
        results = self.engine.search("transformers")
        self.assertEqual([p["doc_id"] for p in results], ["relevant", "weak"])
        self.assertGreater(results[0]["score"], results[1]["score"])

    def test_tfidf_cosine_and_symbols(self):
        results = self.engine.search("!!! TRANSFORMERS &&&", method="tfidf")
        self.assertEqual(results[0]["doc_id"], "relevant")
        self.assertTrue(all(0 < result["score"] <= 1.0000001 for result in results))
        self.assertEqual(self.engine.search("... — !#$"), [])

    def test_empty_oov_and_empty_index(self):
        self.assertEqual(self.engine.search(""), [])
        self.assertEqual(self.engine.search("the and of"), [])
        self.assertEqual(self.engine.search("quasar"), [])
        self.assertEqual(SearchEngine([]).search("transformer"), [])
        self.assertEqual(self.engine.search("transformers", limit=0), [])
        with self.assertRaises(ValueError):
            self.engine.search("", method="unsupported")

    def test_ties_sort_by_stable_passage_identifier(self):
        engine = SearchEngine(build_passages([document("z", "grid equipment"), document("a", "grid equipment")]))
        self.assertEqual([p["doc_id"] for p in engine.search("equipment")], ["a", "z"])


class RelationshipTests(unittest.TestCase):
    def engine(self, text, company="Atlas Energy"):
        return SearchEngine(build_passages([document("relations", text, company)]), ENTITIES)

    def test_explicit_supply_and_alias_company_filter(self):
        engine = self.engine("Atlas has supplied transformers to Beacon Grid.")
        result = engine.search("transformers", company="beacon", relation="upstream")[0]
        relation = result["relations"][0]
        self.assertEqual((relation["supplier"], relation["customer"]), ("Atlas Energy", "Beacon Grid"))
        self.assertEqual(relation["evidence"], "Atlas has supplied transformers to Beacon Grid.")
        self.assertEqual(relation["status"], "needs_review")
        self.assertEqual(relation["confidence"], "rule_candidate")
        self.assertEqual(relation["assertion_type"], "explicit_supply_statement")
        self.assertEqual(engine.search("transformers", company="beacon", relation="downstream"), [])
        self.assertEqual(len(engine.search("transformers", company="ATLAS", relation="downstream")), 1)

    def test_selection_pattern_reverses_entity_order(self):
        engine = self.engine("Beacon selected Atlas to provide transformers for a substation.")
        relation = engine.search("substation")[0]["relations"][0]
        self.assertEqual(relation["supplier"], "Atlas Energy")
        self.assertEqual(relation["customer"], "Beacon Grid")

    def test_negation_intention_and_cooccurrence_are_not_relationships(self):
        examples = [
            "Atlas did not supply transformers to Beacon.",
            "Atlas never supplied transformers to Beacon.",
            "Atlas plans to supply transformers to Beacon.",
            "Atlas will supply transformers to Beacon.",
            "Beacon might have selected Atlas to provide transformers.",
            "Atlas and Beacon both manufacture transformers.",
            "Atlas supplies more transformers compared to Beacon.",
        ]
        for text in examples:
            with self.subTest(text=text):
                engine = self.engine(text)
                self.assertEqual(engine.search("transformers")[0]["relations"], [])
                self.assertEqual(engine.search("transformers", company="Beacon", relation="upstream"), [])

    def test_direction_requires_company_and_unknown_direction_rejected(self):
        engine = self.engine("Atlas supplied transformers to Beacon.")
        with self.assertRaises(ValueError):
            engine.search("transformers", relation="upstream")
        with self.assertRaises(ValueError):
            engine.search("transformers", relation="sideways")

    def test_company_filter_respects_word_boundaries(self):
        engine = self.engine("Beaconary makes transformers.", company="Unlisted")
        self.assertEqual(engine.search("transformers", company="Beacon"), [])

    def test_result_edits_do_not_change_index(self):
        engine = self.engine("Atlas supplied transformers to Beacon.")
        result = engine.search("transformers")[0]
        result["relations"][0]["status"] = "verified"
        self.assertEqual(engine.search("transformers")[0]["relations"][0]["status"], "needs_review")

    def test_order_received_can_have_future_delivery(self):
        examples = [
            "Atlas has received an order from Beacon for transformers that it will deliver next year.",
            "Atlas today announced that it secured an order from the public utility of Beacon for transformers aiming to expand capacity.",
            "Atlas has been awarded a contract by Beacon to supply transformers.",
            "Beacon placed an order with Atlas for transformers.",
        ]
        for text in examples:
            with self.subTest(text=text):
                relation = self.engine(text).search("transformers")[0]["relations"][0]
                self.assertEqual((relation["supplier"], relation["customer"]), ("Atlas Energy", "Beacon Grid"))
                self.assertEqual(relation["assertion_type"], "announced_order")
                self.assertEqual(relation["status"], "needs_review")
                self.assertEqual(relation["evidence"], text)

    def test_orders_not_established_or_withdrawn_do_not_create_candidates(self):
        examples = [
            "Atlas has not received an order from Beacon for transformers.",
            "Atlas failed to secure an order from Beacon for transformers.",
            "Atlas proposed receiving an order from Beacon for transformers.",
            "Atlas refused an order from Beacon for transformers.",
            "Atlas might receive an order from Beacon for transformers.",
            "Atlas plans to receive an order from Beacon for transformers.",
            "Atlas will receive an order from Beacon for transformers.",
            "If Atlas has received an order from Beacon for transformers, it can expand.",
            "Atlas has received an order from Beacon for transformers, but it was cancelled.",
            "Atlas has received an order from Beacon for transformers, but the contract was never signed.",
            "Atlas has received a proposed order from Beacon for transformers.",
        ]
        for text in examples:
            with self.subTest(text=text):
                self.assertEqual(self.engine(text).search("transformers")[0]["relations"], [])

    def test_parenthetical_alias_keeps_the_legal_entity_as_supplier(self):
        entities = ENTITIES + [
            {"name": "Atlas Energy India Limited", "aliases": ["Atlas India"]},
        ]
        examples = [
            "Atlas Energy India Limited (Atlas Energy) has been awarded a contract by Beacon for transformers.",
            "Atlas Energy India Limited (\"Atlas India\" or \"the Company\") has received an order from Beacon (\"Beacon Grid\") for transformers.",
        ]
        for text in examples:
            with self.subTest(text=text):
                engine = SearchEngine(build_passages([document("subsidiary", text)]), entities)
                candidates = engine.search("transformers")[0]["relations"]
                self.assertEqual(len(candidates), 1)
                self.assertEqual(candidates[0]["supplier"], "Atlas Energy India Limited")
                self.assertEqual(candidates[0]["customer"], "Beacon Grid")

    def test_ticker_repeat_does_not_hide_order_subject(self):
        entities = ENTITIES + [{"name": "Dahlia Electric Inc.", "aliases": ["Dahlia Electric", "DHE"]}]
        text = "Dahlia Electric Inc. (NYSE: DHE) today announced that it secured an order from Beacon for transformers."
        engine = SearchEngine(build_passages([document("ticker", text)]), entities)
        candidate = engine.search("transformers")[0]["relations"][0]
        self.assertEqual(candidate["supplier"], "Dahlia Electric Inc.")
        self.assertEqual(candidate["assertion_type"], "announced_order")


if __name__ == "__main__":
    unittest.main()
