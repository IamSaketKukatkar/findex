"""Shared fixtures. All test documents are small synthetic texts written for the tests."""

from __future__ import annotations

import pytest

from findex import faults
from findex.index import IndexWriter

DOCS = [
    (
        "fox",
        {"title": "The quick brown fox", "text": "The quick brown fox jumps over the lazy dog."},
    ),
    (
        "dog",
        {"title": "Lazy dogs", "text": "Dogs are lazy. A dog sleeps all day; dogs dream of foxes."},
    ),
    (
        "art",
        {"title": "State of the art", "text": "The state of the art in search is BM25 ranking."},
    ),
    (
        "run",
        {"title": "Running", "text": "She runs every day. Running is good, and runners run fast."},
    ),
    ("uni", {"title": "Café 東京", "text": "Naïve café in 東京 \U0001f30d serves हिन्दी tea."}),
    ("art2", {"title": "Modern art", "text": "The art of the state museum: state funded art."}),
]


@pytest.fixture(autouse=True)
def _no_planted_bugs():
    faults.ACTIVE.clear()
    yield
    faults.ACTIVE.clear()


@pytest.fixture
def make_index(tmp_path):
    counter = [0]

    def build(docs=DOCS, commit_every=None, **options) -> str:
        counter[0] += 1
        path = str(tmp_path / f"index{counter[0]}")
        with IndexWriter(path, **options) as writer:
            for number, (doc_id, fields) in enumerate(docs, 1):
                writer.add(doc_id, fields)
                if commit_every and number % commit_every == 0:
                    writer.commit()
        return path

    return build
