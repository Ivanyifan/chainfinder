from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from chainfinder.relation_view import (
    attach_cards_to_hits as _attach_cards_to_hits,
    load_run_results as _load_run_results,
    make_relation_cards as _make_relation_cards,
)


def load_run_results(run_dir):
    return _load_run_results(run_dir)


def make_relation_cards(relations, documents):
    return _make_relation_cards(relations, documents)


def attach_cards_to_hits(hits, cards):
    return _attach_cards_to_hits(hits, cards)
