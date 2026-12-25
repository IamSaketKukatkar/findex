"""A slow search engine that is obviously correct, used only for testing.

It keeps every document as a plain list of ``(term, position)`` pairs and
answers a query by looking at every document, one at a time, with the
textbook definitions. There is no index, no compression, no skipping and no
shared code with the real engine apart from the analyzer and the query node
classes. The differential tests run the same query on both and compare.

Statistics follow the same rule as the engine (and Lucene): a deleted
document still counts in N, df and the average length until the segment
holding it is merged. The test harness tracks which documents those are and
passes them as ``deleted``.
"""

from __future__ import annotations

import math

from findex.analysis import Analyzer
from findex.query import And, Not, Or, Phrase, Prefix, Query, Term


class Reference:
    def __init__(
        self,
        docs: list[tuple[str, dict[str, str]]],
        analyzer: Analyzer,
        deleted: set[int] | None = None,
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        self.ids = [doc_id for doc_id, _ in docs]
        self.deleted = deleted or set()
        self.k1 = k1
        self.b = b
        # tokens[d][field] = list of (term, position)
        self.tokens: list[dict[str, list[tuple[str, int]]]] = [
            {name: analyzer.terms(text) for name, text in fields.items()} for _, fields in docs
        ]
        # Remembering answers does not change them; it only keeps the tests quick.
        self._memo: dict[tuple, float] = {}

    # -- statistics, straight from the definitions -------------------------
    def _lengths(self, name: str) -> list[int]:
        return [len(doc.get(name, ())) for doc in self.tokens]

    def _n(self, name: str) -> int:
        key = ("n", name)
        if key not in self._memo:
            self._memo[key] = sum(1 for length in self._lengths(name) if length > 0)
        return int(self._memo[key])

    def _avgdl(self, name: str) -> float:
        key = ("avgdl", name)
        if key not in self._memo:
            n = self._n(name)
            self._memo[key] = sum(self._lengths(name)) / n if n else 0.0
        return self._memo[key]

    def _df(self, name: str, term: str) -> int:
        key = ("df", name, term)
        if key not in self._memo:
            self._memo[key] = sum(
                1 for doc in self.tokens if any(t == term for t, _ in doc.get(name, ()))
            )
        return int(self._memo[key])

    def _idf(self, name: str, term: str) -> float:
        n = self._n(name)
        df = self._df(name, term)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def _bm25(self, name: str, idf: float, tf: int, doc: int) -> float:
        dl = len(self.tokens[doc].get(name, ()))
        avgdl = self._avgdl(name)
        norm = self.k1 * (1 - self.b + self.b * dl / avgdl) if avgdl else self.k1 * (1 - self.b)
        return idf * (self.k1 + 1) * tf / (tf + norm)

    # -- matching -------------------------------------------------------------
    def score(self, node: Query, doc: int) -> float | None:
        """Score of ``doc`` for ``node``, or None if it does not match."""
        tokens = self.tokens[doc]
        if isinstance(node, Term):
            tf = sum(1 for term, _ in tokens.get(node.field, ()) if term == node.term)
            if not tf:
                return None
            return node.boost * self._bm25(node.field, self._idf(node.field, node.term), tf, doc)
        if isinstance(node, Phrase):
            present = set(tokens.get(node.field, ()))
            freq = 0
            for term, position in tokens.get(node.field, ()):
                if term == node.terms[0] and all(
                    (other, position + offset) in present
                    for other, offset in zip(node.terms, node.offsets, strict=True)
                ):
                    freq += 1
            if not freq:
                return None
            idf = sum(self._idf(node.field, term) for term in node.terms)
            return node.boost * self._bm25(node.field, idf, freq, doc)
        if isinstance(node, Prefix):
            if any(term.startswith(node.prefix) for term, _ in tokens.get(node.field, ())):
                return node.boost
            return None
        if isinstance(node, Not):
            return 0.0 if self.score(node.child, doc) is None else None
        if isinstance(node, Or):
            total = None
            for child in node.children:
                value = self.score(child, doc)
                if value is not None:
                    total = value if total is None else total + value
            return total
        if isinstance(node, And):
            total = 0.0
            for child in node.children:
                if isinstance(child, Not):
                    if self.score(child.child, doc) is not None:
                        return None
                else:
                    value = self.score(child, doc)
                    if value is None:
                        return None
                    total += value
            return total
        raise TypeError(f"unknown query node {node!r}")

    def search(self, query: Query | None) -> list[tuple[int, float]]:
        """Every live matching document as (document number, score), best first."""
        if query is None:
            return []
        results = []
        for doc in range(len(self.tokens)):
            if doc in self.deleted:
                continue
            value = self.score(query, doc)
            if value is not None:
                results.append((doc, value))
        results.sort(key=lambda item: (-item[1], item[0]))
        return results
