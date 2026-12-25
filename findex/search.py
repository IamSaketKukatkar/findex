"""Running a query: BM25 scoring, boolean/phrase/prefix matching, top-k.

**Scoring.** Each term clause scores a document with BM25::

    idf  = ln(1 + (N - df + 0.5) / (df + 0.5))
    score = boost * idf * (k1 + 1) * tf / (tf + k1 * (1 - b + b * dl / avgdl))

``tf`` is how often the term is in the field, ``dl`` the field's length in
tokens, ``avgdl`` the average length, ``N`` the number of documents that
have the field and ``df`` how many of them contain the term. The idf is
Lucene's form, which can never go negative. A document's score is the sum
over the clauses it matches, added in the order the clauses appear.

**Three ways to get the top k**, which must agree exactly:

``tree``
    One cursor ("scorer") per query node. AND leapfrogs its children with
    ``advance``; OR merges them; NOT skips; a phrase checks positions.
    Every matching document is scored. Works for any query.
``exhaustive``
    For a plain list of optional terms: go through each term's postings
    once, adding into a per-document accumulator. Scores everything, fast.
``maxscore``
    For the same kind of query: the MaxScore algorithm of Turtle and Flood.
    Each term has an upper bound on what it can add. Once k results are
    known, the terms whose bounds together cannot reach the k-th score
    ("non-essential") can no longer bring a new document into the top k on
    their own. So only the remaining "essential" terms are read. Their
    postings are added up one window of document numbers at a time (the way
    Lucene's MaxScoreBulkScorer does it); a document whose partial score plus
    the non-essential bounds cannot beat the k-th score is dropped without
    looking further, and for the others the long postings lists of the
    common words are probed with skip pointers instead of being read.

Ties are broken by document number (older document first) in all three.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

from findex import faults
from findex.index import IndexReader
from findex.query import And, Not, Or, Phrase, Prefix, Query, QueryError, Term, parse, parse_plain
from findex.segment import END, BlockReader, SegmentReader

MODES = ("auto", "maxscore", "exhaustive", "tree")
# Bounds are compared in a different order of additions than final scores.
# Floating-point sums can differ in the last bits, so bounds get this much slack.
_SLACK = 1.0 + 1e-9
# MaxScore works through document numbers in windows that start small (so a
# k-th score is known early) and double up to a cap.
_FIRST_WINDOW = 512
_MAX_WINDOW = 32768


@dataclass
class Hit:
    doc: int  # index-wide document number
    score: float
    id: str


@dataclass
class SearchResult:
    hits: list[Hit]
    total: int | None  # matching documents; None when MaxScore skipped some
    mode: str
    postings_scored: int = 0
    blocks_decoded: int = 0
    stats: dict[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Scorers: cursors over the matching documents of one query node in one segment
# ---------------------------------------------------------------------------


class TermScorer:
    __slots__ = ("doc", "cost", "_p", "_lens", "_w", "_k", "_c", "_n")

    def __init__(self, postings, lens, w: float, k: float, c: float, counters: list[int]) -> None:
        self._p = postings
        self._lens = lens
        self._w = w
        self._k = k
        self._c = c
        self._n = counters
        self.cost = postings.df
        self.doc = -1

    def next(self) -> int:
        doc = self.doc = self._p.next()
        return doc

    def advance(self, target: int) -> int:
        doc = self.doc = self._p.advance(target)
        return doc

    def score(self) -> float:
        tf = self._p.tf()
        self._n[1] += 1
        return self._w * tf / (tf + self._k + self._c * self._lens[self.doc])


class PhraseScorer:
    """Documents where the terms stand at the right distances from each other."""

    __slots__ = ("doc", "cost", "_ps", "_offsets", "_lens", "_w", "_k", "_c", "_freq", "_n")

    def __init__(self, postings, offsets, lens, w, k, c, counters) -> None:
        self._ps = postings
        self._offsets = offsets
        self._lens = lens
        self._w = w
        self._k = k
        self._c = c
        self._n = counters
        self._freq = 0
        self.cost = min(p.df for p in postings)
        self.doc = -1

    def next(self) -> int:
        return self._settle(self._ps[0].next())

    def advance(self, target: int) -> int:
        return self._settle(self._ps[0].advance(target))

    def _settle(self, doc: int) -> int:
        ps = self._ps
        lead = ps[0]
        while doc != END:
            for other in ps[1:]:
                if other.doc < doc:
                    other.advance(doc)
                if other.doc != doc:
                    doc = lead.advance(other.doc) if other.doc != END else END
                    break
            else:
                freq = self._phrase_freq()
                if freq:
                    self._freq = freq
                    self.doc = doc
                    return doc
                doc = lead.next()
        self.doc = END
        return END

    def _phrase_freq(self) -> int:
        starts: set[int] | None = None
        for postings, offset in zip(self._ps, self._offsets, strict=True):
            here = {position - offset for position in postings.positions()}
            starts = here if starts is None else starts & here
            if not starts:
                return 0
        return len(starts or ())

    def score(self) -> float:
        tf = self._freq
        self._n[1] += 1
        return self._w * tf / (tf + self._k + self._c * self._lens[self.doc])


class ListScorer:
    """A fixed sorted list of documents that all get the same score."""

    __slots__ = ("doc", "cost", "_docs", "_i", "_score")

    def __init__(self, docs: list[int], score: float) -> None:
        self._docs = docs
        self._i = -1
        self._score = score
        self.cost = len(docs)
        self.doc = -1

    def next(self) -> int:
        self._i += 1
        doc = self.doc = self._docs[self._i] if self._i < len(self._docs) else END
        return doc

    def advance(self, target: int) -> int:
        docs = self._docs
        lo, hi = self._i + 1, len(docs)
        while lo < hi:
            mid = (lo + hi) // 2
            if docs[mid] < target:
                lo = mid + 1
            else:
                hi = mid
        self._i = lo
        doc = self.doc = docs[lo] if lo < len(docs) else END
        return doc

    def score(self) -> float:
        return self._score


class AllScorer:
    """Every document of the segment, score 0."""

    __slots__ = ("doc", "cost", "_max")

    def __init__(self, max_doc: int) -> None:
        self._max = max_doc
        self.cost = max_doc
        self.doc = -1

    def next(self) -> int:
        doc = self.doc + 1
        self.doc = doc if doc < self._max else END
        return self.doc

    def advance(self, target: int) -> int:
        self.doc = target if target < self._max else END
        return self.doc

    def score(self) -> float:
        return 0.0


class NotScorer:
    """Every document the child does not match, score 0."""

    __slots__ = ("doc", "cost", "_child", "_max")

    def __init__(self, child, max_doc: int) -> None:
        self._child = child
        self._max = max_doc
        self.cost = max_doc
        self.doc = -1

    def next(self) -> int:
        return self.advance(self.doc + 1)

    def advance(self, target: int) -> int:
        child = self._child
        doc = target
        while doc < self._max:
            if child is not None and child.doc < doc:
                child.advance(doc)
            if child is None or child.doc != doc:
                self.doc = doc
                return doc
            doc += 1
        self.doc = END
        return END

    def score(self) -> float:
        return 0.0


class AndScorer:
    """Documents matched by every required child and by no excluded child."""

    __slots__ = ("doc", "cost", "_required", "_lead", "_others", "_excluded")

    def __init__(self, required: list, excluded: list) -> None:
        self._required = required  # original order: scores are added in this order
        by_cost = sorted(required, key=lambda scorer: scorer.cost)
        self._lead = by_cost[0]  # the rarest child drives, the others are probed
        self._others = by_cost[1:]
        self._excluded = excluded
        self.cost = self._lead.cost
        self.doc = -1

    def next(self) -> int:
        return self._settle(self._lead.next())

    def advance(self, target: int) -> int:
        return self._settle(self._lead.advance(target))

    def _settle(self, doc: int) -> int:
        lead = self._lead
        while doc != END:
            for other in self._others:
                if other.doc < doc:
                    other.advance(doc)
                if other.doc != doc:
                    doc = lead.advance(other.doc) if other.doc != END else END
                    break
            else:
                for excluded in self._excluded:
                    if excluded.doc < doc:
                        excluded.advance(doc)
                    if excluded.doc == doc:
                        doc = lead.next()
                        break
                else:
                    self.doc = doc
                    return doc
        self.doc = END
        return END

    def score(self) -> float:
        total = 0.0
        for scorer in self._required:
            total += scorer.score()
        return total


class OrScorer:
    """Documents matched by at least one child; the score is the sum over those."""

    __slots__ = ("doc", "cost", "_children")

    def __init__(self, children: list) -> None:
        self._children = children
        self.cost = sum(child.cost for child in children)
        self.doc = -1

    def next(self) -> int:
        current = self.doc
        best = END
        for child in self._children:
            doc = child.doc
            if doc == current:
                doc = child.next()
            if doc < best:
                best = doc
        self.doc = best
        return best

    def advance(self, target: int) -> int:
        best = END
        for child in self._children:
            doc = child.doc
            if doc < target:
                doc = child.advance(target)
            if doc < best:
                best = doc
        self.doc = best
        return best

    def score(self) -> float:
        doc = self.doc
        total = 0.0
        for child in self._children:
            if child.doc == doc:
                total += child.score()
        return total


# ---------------------------------------------------------------------------
# The searcher
# ---------------------------------------------------------------------------


def _flatten(node: Query) -> Query:
    """Merge an OR directly inside an OR, so that ``a b`` over two fields is one flat list."""
    if isinstance(node, Or):
        children: list[Query] = []
        for child in node.children:
            child = _flatten(child)
            if isinstance(child, Or):
                children.extend(child.children)
            else:
                children.append(child)
        return Or(tuple(children))
    if isinstance(node, And):
        return And(tuple(_flatten(child) for child in node.children))
    if isinstance(node, Not):
        return Not(_flatten(node.child))
    return node


class Searcher:
    """Searches one ``IndexReader``."""

    def __init__(
        self,
        reader: IndexReader,
        *,
        k1: float = 1.2,
        b: float = 0.75,
        default_fields: list[str] | None = None,
        field_boosts: dict[str, float] | None = None,
        max_expansions: int = 50_000,
    ) -> None:
        if k1 < 0:
            raise ValueError("k1 must not be negative")
        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1")
        self.reader = reader
        self.k1 = float(k1)
        self.b = float(b)
        self.default_fields = list(default_fields) if default_fields else list(reader.fields)
        self.field_boosts = dict(field_boosts or {})
        self.max_expansions = max_expansions

    # -- public API ---------------------------------------------------------
    def parse(self, text: str, *, plain: bool = False, default_and: bool = False) -> Query | None:
        if plain:
            return parse_plain(
                text, self.reader.analyzer, self.default_fields, field_boosts=self.field_boosts
            )
        return parse(
            text,
            self.reader.analyzer,
            self.default_fields,
            known_fields=self.reader.fields,
            field_boosts=self.field_boosts,
            default_and=default_and,
        )

    def search(
        self,
        query: str | Query | None,
        k: int = 10,
        *,
        mode: str = "auto",
        plain: bool = False,
        default_and: bool = False,
    ) -> SearchResult:
        """Return the ``k`` best documents for a query (text or already parsed)."""
        if k < 1:
            raise ValueError("k must be at least 1")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        if isinstance(query, str):
            query = self.parse(query, plain=plain, default_and=default_and)
        if query is None:
            return SearchResult([], 0, mode if mode != "auto" else "tree")
        query = _flatten(query)
        flat = self._flat_terms(query)
        if mode == "auto":
            mode = "maxscore" if flat is not None else "tree"
        elif mode != "tree" and flat is None:
            raise QueryError(
                f"mode '{mode}' only handles a plain list of optional words; use mode 'tree'"
            )
        counters = [0, 0]  # blocks decoded, postings scored
        heap: list[tuple[float, int]] = []  # (score, -doc); the root is the worst kept hit
        total: int | None = 0
        if mode == "tree":
            total = self._run_tree(query, k, heap, counters)
        else:
            weights = [self._term_weight(term) for term in flat]  # type: ignore[union-attr]
            if mode == "exhaustive":
                total = self._run_exhaustive(weights, k, heap, counters)
            else:
                self._run_maxscore(weights, k, heap, counters)
                total = None
        ranked = sorted(heap, key=lambda item: (-item[0], -item[1]))
        hits = [Hit(-neg, score, self.reader.doc_id(-neg)) for score, neg in ranked]
        return SearchResult(hits, total, mode, counters[1], counters[0])

    # -- statistics ---------------------------------------------------------
    def _field_stats(self, name: str) -> tuple[int, float]:
        """(documents that have the field, k1*b/avgdl) for one field."""
        reader = self.reader
        docs = reader.field_docs.get(name, 0)
        tokens = reader.field_tokens.get(name, 0)
        c = self.k1 * self.b * docs / tokens if tokens else 0.0
        return docs, c

    def _idf(self, name: str, term: str, docs: int) -> float:
        df = self.reader.doc_freq(name, term)
        return math.log(1.0 + (docs - df + 0.5) / (df + 0.5))

    def _term_weight(self, node: Term) -> tuple[bytes, str, float, float, float]:
        docs, c = self._field_stats(node.field)
        w = node.boost * self._idf(node.field, node.term, docs) * (self.k1 + 1.0)
        key = (node.field + "\0" + node.term).encode("utf-8")
        return key, node.field, w, self.k1 * (1.0 - self.b), c

    def _segment_c(self, segment: SegmentReader, name: str, c: float) -> float:
        if faults.ACTIVE and "local_avgdl" in faults.ACTIVE:
            stats = segment.fields.get(name)
            if stats and stats["tokens"]:
                return self.k1 * self.b * stats["docs"] / stats["tokens"]
        return c

    @staticmethod
    def _flat_terms(query: Query) -> list[Term] | None:
        if isinstance(query, Term):
            return [query]
        if isinstance(query, Or) and all(isinstance(child, Term) for child in query.children):
            return list(query.children)  # type: ignore[arg-type]
        return None

    # -- collecting ---------------------------------------------------------
    @staticmethod
    def _keep(heap: list[tuple[float, int]], k: int, score: float, doc: int) -> None:
        if len(heap) < k:
            heapq.heappush(heap, (score, -doc))
        elif score > heap[0][0] or (
            faults.ACTIVE and "tie_break" in faults.ACTIVE and score == heap[0][0]
        ):
            heapq.heapreplace(heap, (score, -doc))

    # -- mode: tree ---------------------------------------------------------
    def _run_tree(self, query: Query, k: int, heap: list, counters: list[int]) -> int:
        total = 0
        keep = self._keep
        for segment, base in zip(self.reader.segments, self.reader.bases, strict=True):
            scorer = self._scorer(query, segment, counters, top=True)
            if scorer is None:
                continue
            dead = segment.deleted
            doc = scorer.next()
            while doc != END:
                if dead is None or not dead[doc]:
                    total += 1
                    keep(heap, k, scorer.score(), base + doc)
                doc = scorer.next()
        return total

    def _scorer(self, node: Query, segment: SegmentReader, counters: list[int], top: bool = False):
        """Build the cursor for one node in one segment (None = matches nothing there)."""
        if isinstance(node, Term):
            key, name, w, k, c = self._term_weight(node)
            info = segment.lookup(key)
            if info is None:
                return None
            return TermScorer(
                segment.postings(info, counters),
                segment.lens[name],
                w,
                k,
                self._segment_c(segment, name, c),
                counters,
            )
        if isinstance(node, Phrase):
            docs, c = self._field_stats(node.field)
            idf = sum(self._idf(node.field, term, docs) for term in node.terms)
            postings = []
            for term in node.terms:
                info = segment.lookup((node.field + "\0" + term).encode("utf-8"))
                if info is None:
                    return None
                postings.append(segment.postings(info, counters))
            offsets = node.offsets
            if faults.ACTIVE and "phrase_gap" in faults.ACTIVE:
                offsets = tuple(range(len(offsets)))
            return PhraseScorer(
                postings,
                offsets,
                segment.lens[node.field],
                node.boost * idf * (self.k1 + 1.0),
                self.k1 * (1.0 - self.b),
                self._segment_c(segment, node.field, c),
                counters,
            )
        if isinstance(node, Prefix):
            docs: set[int] = set()
            expansions = 0
            for _, info in segment.iter_terms((node.field + "\0" + node.prefix).encode("utf-8")):
                expansions += 1
                if expansions > self.max_expansions:
                    raise QueryError(
                        f"'{node.prefix}*' matches more than {self.max_expansions} different "
                        "words; use a longer prefix"
                    )
                for block_docs, _ in segment.postings(info, counters).blocks():
                    docs.update(block_docs)
            if not docs:
                return None
            return ListScorer(sorted(docs), node.boost)
        if isinstance(node, Not):
            child = self._scorer(node.child, segment, counters)
            return NotScorer(child, segment.num_docs)
        if isinstance(node, Or):
            children = [self._scorer(child, segment, counters) for child in node.children]
            children = [child for child in children if child is not None]
            if not children:
                return None
            return children[0] if len(children) == 1 else OrScorer(children)
        # And
        required = []
        excluded = []
        for child in node.children:
            if isinstance(child, Not):
                scorer = self._scorer(child.child, segment, counters)
                if scorer is not None:
                    excluded.append(scorer)
            else:
                scorer = self._scorer(child, segment, counters)
                if scorer is None:
                    return None
                required.append(scorer)
        if not required:
            required = [AllScorer(segment.num_docs)]
        if len(required) == 1 and not excluded:
            return required[0]
        return AndScorer(required, excluded)

    # -- mode: exhaustive -----------------------------------------------------
    def _run_exhaustive(self, weights: list, k: int, heap: list, counters: list[int]) -> int:
        total = 0
        keep = self._keep
        for segment, base in zip(self.reader.segments, self.reader.bases, strict=True):
            scores: dict[int, float] = {}
            get = scores.get
            for key, name, w, kk, c in weights:
                info = segment.lookup(key)
                if info is None:
                    continue
                lens = segment.lens[name]
                c = self._segment_c(segment, name, c)
                counters[1] += info[0]
                for docs, tfs in segment.postings(info, counters).blocks():
                    for doc, tf in zip(docs, tfs):  # noqa: B905 - equal lengths, hot loop
                        scores[doc] = get(doc, 0.0) + w * tf / (tf + kk + c * lens[doc])
            dead = segment.deleted
            for doc in sorted(scores):
                if dead is None or not dead[doc]:
                    total += 1
                    keep(heap, k, scores[doc], base + doc)
        return total

    # -- mode: maxscore -----------------------------------------------------
    def _run_maxscore(self, weights: list, k: int, heap: list, counters: list[int]) -> None:
        shrink = 0.8 if faults.ACTIVE and "maxscore_prune" in faults.ACTIVE else 1.0
        tie_bug = bool(faults.ACTIVE) and "tie_break" in faults.ACTIVE
        for segment, base in zip(self.reader.segments, self.reader.bases, strict=True):
            # One entry per query term present in this segment, smallest bound first:
            # (upper bound, order in query, dictionary entry, lens, w, k, c)
            lists = []
            for order, (key, name, w, kk, c) in enumerate(weights):
                info = segment.lookup(key)
                if info is None:
                    continue
                c = self._segment_c(segment, name, c)
                frontier = info[5]
                bound = 0.0
                for i in range(0, len(frontier), 2):
                    tf = frontier[i]
                    value = w * tf / (tf + kk + c * frontier[i + 1])
                    if value > bound:
                        bound = value
                lists.append((bound * shrink, order, info, segment.lens[name], w, kk, c))
            if not lists:
                continue
            lists.sort(key=lambda item: item[0])
            n = len(lists)
            # prefix[i]: the most that lists 0..i can add together (with slack).
            prefix = []
            running = 0.0
            for item in lists:
                running += item[0]
                prefix.append(running * _SLACK)
            threshold = heap[0][0] if len(heap) >= k else -1.0
            first = 0  # lists[first:] are essential, lists[:first] are only probed
            while first < n and prefix[first] <= threshold:
                first += 1
            # Two cursors per term: ``probes`` jump to single documents with the
            # skip table; ``readers`` hand out the essential lists in bulk.
            probes = [segment.postings(item[2], counters) for item in lists]
            readers = [
                BlockReader(segment.postings(item[2], counters)) if i >= first else None
                for i, item in enumerate(lists)
            ]
            in_query_order = sorted(range(n), key=lambda i: lists[i][1])
            dead = segment.deleted
            scored = 0
            start = 0
            span = _FIRST_WINDOW
            while first < n:
                nearest = min(readers[i].next_doc for i in range(first, n))  # type: ignore[union-attr]
                if nearest == END:
                    break
                if nearest > start:
                    start = nearest
                limit = start + span
                # 1. Add up the essential lists for every document in the window.
                partials: dict[int, float] = {}
                get = partials.get
                for i in range(first, n):
                    reader = readers[i]
                    if reader.next_doc >= limit:  # type: ignore[union-attr]
                        continue
                    _, _, _, lens, w, kk, c = lists[i]
                    for docs, tfs in reader.take(limit):  # type: ignore[union-attr]
                        scored += len(docs)
                        for doc, tf in zip(docs, tfs):  # noqa: B905 - equal lengths, hot loop
                            partials[doc] = get(doc, 0.0) + w * tf / (tf + kk + c * lens[doc])
                # 2. Keep the documents that could still beat the k-th score if
                #    every non-essential term gave its maximum.
                rest = prefix[first - 1] if first else 0.0
                if len(heap) >= k:
                    candidates = [
                        doc
                        for doc, partial in partials.items()
                        if partial * _SLACK + rest > threshold
                    ]
                    candidates.sort()
                else:
                    candidates = sorted(partials)
                for doc in candidates:
                    if dead is not None and dead[doc]:
                        continue
                    partial = partials[doc]
                    # 3. Probe the non-essential lists, biggest bound first, and
                    #    give up as soon as the document cannot make it.
                    alive = True
                    for i in range(first - 1, -1, -1):
                        if partial * _SLACK + prefix[i] <= threshold:
                            alive = False
                            break
                        postings = probes[i]
                        if postings.doc < doc:
                            postings.advance(doc)
                        if postings.doc == doc:
                            item = lists[i]
                            tf = postings.tf()
                            partial += item[4] * tf / (tf + item[5] + item[6] * item[3][doc])
                            scored += 1
                    if not alive or partial * _SLACK <= threshold:
                        continue
                    # 4. The document may enter the top k. Compute its final score
                    #    by adding the terms in query order, exactly as the other
                    #    modes do, so the floating-point result is identical.
                    score = 0.0
                    for i in in_query_order:
                        postings = probes[i]
                        if postings.doc < doc:
                            postings.advance(doc)
                        if postings.doc == doc:
                            item = lists[i]
                            tf = postings.tf()
                            score += item[4] * tf / (tf + item[5] + item[6] * item[3][doc])
                    if len(heap) < k:
                        heapq.heappush(heap, (score, -(base + doc)))
                        if len(heap) == k:
                            threshold = heap[0][0]
                    elif score > threshold or (tie_bug and score == threshold):
                        heapq.heapreplace(heap, (score, -(base + doc)))
                        threshold = heap[0][0]
                # 5. A higher k-th score can make more lists non-essential.
                while first < n and prefix[first] <= threshold:
                    first += 1
                start = limit
                if span < _MAX_WINDOW:
                    span *= 2
            counters[1] += scored
