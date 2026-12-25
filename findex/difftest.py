"""Differential testing: the engine against the brute-force reference.

For each seed this builds a random index through a random history of adds,
replacements, deletes, commits and merges, and at several points asks both
the engine and ``reference.Reference`` hundreds of random queries of every
kind (terms, phrases with stop-word gaps, prefixes, AND/OR/NOT, fields,
boosts). Three things are compared for every query:

* the engine's general ``tree`` mode against the reference: same documents,
  same order, same scores (to 9 significant digits, because the reference
  adds its floating-point numbers in textbook order);
* for plain word lists, ``exhaustive`` and ``maxscore`` against ``tree``:
  bit-for-bit identical documents and scores;
* that the top k is exactly the start of the complete ranking (ties go to
  the older document), the number of matching documents, the stored
  documents, and the file checksums.

The corpora are synthetic on purpose: small vocabularies force ties, long
postings lists, repeated words and stop-word gaps far more often than real
text does. Quality on real text is measured separately (``findex eval``).

The harness itself is tested by switching on the planted bugs in
``faults.py``: each one must make it fail.
"""

from __future__ import annotations

import os
import random
import tempfile
import time
import traceback
from dataclasses import dataclass, field

from findex import faults
from findex.analysis import Analyzer, normalize
from findex.index import IndexReader, IndexWriter
from findex.query import And, Not, Or, Phrase, Prefix, Query, Term
from findex.reference import Reference
from findex.search import Searcher

WORDS = (
    "run runs running runner connect connected connection connecting relate relational "
    "relation state states stated art arts artist search searching searched engine engines "
    "index indexes indexing indexed query queries rank ranking ranked score scores scoring "
    "fast faster fastest apple apples pie pies quick quickly brown fox foxes jump jumps "
    "jumped lazy dog dogs cat cats data database databases system systems compute computer "
    "computing network networks graph graphs tree trees node nodes cache caches cached "
    "memory disk disks file files block blocks "
    "café naïve über straße 東京 हिन्दी "
    "москва ＡＢＣ 2024 3d x86 covid"
).split()
STOP = "the of and to in is a".split()
FIELDS = ["body", "title"]
TOLERANCE = 1e-9


@dataclass
class SeedReport:
    seed: int
    queries: int = 0
    comparisons: int = 0
    docs: int = 0
    operations: int = 0
    failures: list[str] = field(default_factory=list)
    seconds: float = 0.0


class _Model:
    """What the index should contain: every physical document, segment by segment."""

    def __init__(self) -> None:
        self.segments: list[list[list]] = []  # [id, fields, alive]
        self.buffer: list[list] = []

    def add(self, doc_id: str, fields: dict[str, str]) -> None:
        self.delete(doc_id)
        self.buffer.append([doc_id, fields, True])

    def delete(self, doc_id: str) -> None:
        for group in [*self.segments, self.buffer]:
            for doc in group:
                if doc[0] == doc_id:
                    doc[2] = False

    def commit(self) -> None:
        if self.buffer:
            self.segments.append(self.buffer)
            self.buffer = []

    def merge(self, start: int, count: int) -> None:
        merged = [doc for group in self.segments[start : start + count] for doc in group if doc[2]]
        self.segments[start : start + count] = [merged] if merged else []

    def physical(self) -> list[list]:
        return [doc for group in self.segments for doc in group]

    def live_ids(self) -> list[str]:
        return [doc[0] for group in [*self.segments, self.buffer] for doc in group if doc[2]]


class _Generator:
    def __init__(self, rng: random.Random, analyzer: Analyzer) -> None:
        self.rng = rng
        self.analyzer = analyzer
        size = rng.randint(6, 40)
        self.vocab = rng.sample(WORDS, size)
        # Zipf-like: the first words are much more common than the last.
        self.weights = [1.0 / (rank + 1) for rank in range(size)]
        self.query_words = [w for w in WORDS if len(analyzer.terms(w)) == 1]

    def word(self) -> str:
        return self.rng.choices(self.vocab, self.weights)[0]

    def text(self, low: int, high: int) -> str:
        rng = self.rng
        parts = []
        for _ in range(rng.randint(low, high)):
            if rng.random() < 0.2:
                parts.append(rng.choice(STOP))
            word = self.word()
            if rng.random() < 0.1:
                word = word.upper()
            parts.append(word + rng.choice(["", "", "", ",", ".", "!"]))
        return rng.choice([" ", " ", "  ", "\n", "\r\n"]).join(parts)

    def document(self) -> dict[str, str]:
        rng = self.rng
        fields = {}
        if rng.random() < 0.9:
            fields["body"] = self.text(0, 30)
        if rng.random() < 0.6:
            fields["title"] = self.text(1, 4)
        return fields

    # -- queries: a spec tree, rendered to text and, separately, to nodes ----
    def spec(self, depth: int = 0) -> tuple:
        rng = self.rng
        roll = rng.random()
        fld = rng.choice([None, None, "body", "title"])
        boost = rng.choice([None, None, None, 2, 0.5, 3.25])
        if depth >= 3 or roll < 0.34:
            word = self.word() if rng.random() < 0.85 else rng.choice(self.query_words)
            if len(self.analyzer.terms(word)) != 1:
                word = rng.choice(self.query_words)
            return ("term", fld, word, boost)
        if roll < 0.46:
            words = [self.word()]
            for _ in range(rng.randint(1, 3)):
                if rng.random() < 0.35:
                    words.append(rng.choice(STOP))
                words.append(self.word())
            return ("phrase", fld, words, boost)
        if roll < 0.56:
            base = normalize(self.word())
            return ("prefix", fld, base[: rng.randint(1, min(4, len(base)))], boost)
        if roll < 0.70:
            return (
                "and",
                [self.spec(depth + 1) for _ in range(rng.randint(2, 3))],
                rng.random() < 0.3,
            )
        if roll < 0.82:
            return (
                "or",
                [self.spec(depth + 1) for _ in range(rng.randint(2, 3))],
                rng.random() < 0.15,
            )
        if roll < 0.90:
            return (
                "seq",
                [self.spec(depth + 1) for _ in range(rng.randint(1, 3))],
                rng.randint(0, 2),
            )
        return ("words", [self.word() for _ in range(rng.randint(1, 6))])


def render(spec: tuple) -> str:
    """Query text for a spec."""
    kind = spec[0]
    if kind in ("term", "phrase", "prefix"):
        _, fld, value, boost = spec
        if kind == "phrase":
            body = '"' + " ".join(value) + '"'
        elif kind == "prefix":
            body = value + "*"
        else:
            body = value
        return (fld + ":" if fld else "") + body + (f"^{boost}" if boost else "")
    if kind == "and":
        parts = [render(child) for child in spec[1]]
        if spec[2]:
            parts[-1] = "NOT " + parts[-1]
        return "(" + " AND ".join(parts) + ")"
    if kind == "or":
        parts = [render(child) for child in spec[1]]
        if spec[2]:
            parts[-1] = "NOT " + parts[-1]
        return "(" + " OR ".join(parts) + ")"
    if kind == "seq":
        parts = [render(child) for child in spec[1]]
        for i in range(min(spec[2], len(parts))):
            parts[-1 - i] = "-" + parts[-1 - i]
        return "(" + " ".join(parts) + ")"
    return "(" + " ".join(spec[1]) + ")"


def expected(
    spec: tuple, analyzer: Analyzer, boosts: dict[str, float], default_and: bool
) -> Query | None:
    """The query nodes a spec means, written without using the parser."""

    def group(kind: type, nodes: list) -> Query | None:
        nodes = [node for node in nodes if node is not None]
        if not nodes:
            return None
        if len(nodes) == 1 and not (kind is And and isinstance(nodes[0], Not)):
            return nodes[0]
        return kind(tuple(nodes))

    def negate(node: Query | None) -> Query | None:
        if node is None:
            return None
        return node.child if isinstance(node, Not) else Not(node)

    def sequence(nodes: list) -> Query | None:
        nodes = [node for node in nodes if node is not None]
        positive = [node for node in nodes if not isinstance(node, Not)]
        negative = [node for node in nodes if isinstance(node, Not)]
        if not negative:
            return group(And if default_and else Or, positive)
        if default_and:
            return And(tuple(positive + negative))
        rest = group(Or, positive)
        return And(tuple(([rest] if rest is not None else []) + negative))

    kind = spec[0]
    if kind in ("term", "phrase", "prefix"):
        _, fld, value, boost = spec
        nodes = []
        for name in [fld] if fld else FIELDS:
            weight = (boost or 1.0) * boosts.get(name, 1.0)
            if kind == "prefix":
                nodes.append(Prefix(name, value, weight))
                continue
            terms = analyzer.terms(value if kind == "term" else " ".join(value))
            if not terms:
                return None
            if len(terms) == 1:
                nodes.append(Term(name, terms[0][0], weight))
            else:
                nodes.append(
                    Phrase(
                        name,
                        tuple(term for term, _ in terms),
                        tuple(position - terms[0][1] for _, position in terms),
                        weight,
                    )
                )
        return group(Or, nodes)
    if kind in ("and", "or"):
        nodes = [expected(child, analyzer, boosts, default_and) for child in spec[1]]
        if spec[2]:
            nodes[-1] = negate(nodes[-1])
        if kind == "and" and len(nodes) == 1:
            return nodes[0]
        return group(And if kind == "and" else Or, nodes)
    if kind == "seq":
        nodes = [expected(child, analyzer, boosts, default_and) for child in spec[1]]
        for i in range(min(spec[2], len(nodes))):
            nodes[-1 - i] = negate(nodes[-1 - i])
        return sequence(nodes)
    nodes = [
        expected(("term", None, word, None), analyzer, boosts, default_and) for word in spec[1]
    ]
    return sequence(nodes)


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= TOLERANCE * max(1.0, abs(a), abs(b))


def compare_with_reference(hits, total, full: list[tuple[int, float]], k: int) -> str | None:
    """Check one engine answer against the reference's complete ranking."""
    if total is not None and total != len(full):
        return f"engine reports {total} matches, reference {len(full)}"
    if len(hits) != min(k, len(full)):
        return f"engine returned {len(hits)} hits, expected {min(k, len(full))}"
    by_doc = dict(full)
    for rank, hit in enumerate(hits):
        if hit.doc not in by_doc:
            return f"document {hit.doc} ({hit.id}) is returned but does not match"
        if not _close(hit.score, by_doc[hit.doc]):
            return f"document {hit.doc} scores {hit.score!r}, reference {by_doc[hit.doc]!r}"
        if not _close(hit.score, full[rank][1]):
            return (
                f"rank {rank + 1} has score {hit.score!r} (document {hit.doc}), reference has "
                f"{full[rank][1]!r} (document {full[rank][0]})"
            )
        if rank and (
            hit.score > hits[rank - 1].score
            or (hit.score == hits[rank - 1].score and hit.doc < hits[rank - 1].doc)
        ):
            return f"hits {rank} and {rank + 1} are out of order"
    # Ties must go to the older document: no unreturned document may tie with or
    # beat the last hit while having a smaller number.
    if hits and len(full) > len(hits):
        last = hits[-1]
        returned = {hit.doc for hit in hits}
        for doc, score in full:
            if doc in returned:
                continue
            if score > last.score and not _close(score, last.score):
                return f"document {doc} (score {score!r}) should be in the top {k}"
            if score < last.score and not _close(score, last.score):
                break
    return None


def _check(
    report: SeedReport,
    path: str,
    model: _Model,
    gen: _Generator,
    rng: random.Random,
    queries: int,
    what: str,
) -> None:
    physical = model.physical()
    deleted = {i for i, doc in enumerate(physical) if not doc[2]}
    boosts = rng.choice([{}, {}, {"title": 2.0}, {"title": 0.5, "body": 1.5}])
    default_and = rng.random() < 0.25
    k1, b = rng.choice([(1.2, 0.75), (1.2, 0.75), (0.9, 0.4), (2.0, 1.0), (0.0, 0.5), (1.5, 0.0)])
    with IndexReader(path) as reader:
        if reader.max_doc != len(physical) or reader.num_docs != len(physical) - len(deleted):
            report.failures.append(
                f"{what}: index has {reader.max_doc} documents ({reader.num_docs} live), "
                f"expected {len(physical)} ({len(physical) - len(deleted)} live)"
            )
            return
        for number in rng.sample(range(len(physical)), min(5, len(physical))):
            if reader.document(number) != (physical[number][0], physical[number][1]):
                report.failures.append(f"{what}: stored document {number} differs")
                return
        problems = reader.verify()
        if problems:
            report.failures.append(f"{what}: {problems[0]}")
            return
        searcher = Searcher(
            reader, k1=k1, b=b, default_fields=FIELDS, field_boosts=boosts, max_expansions=10**9
        )
        reference = Reference(
            [(doc[0], doc[1]) for doc in physical], reader.analyzer, deleted, k1=k1, b=b
        )
        for _ in range(queries):
            spec = gen.spec()
            text = render(spec)
            k = rng.choice([1, 2, 3, 5, 10, 10, 50, 1000])
            report.queries += 1
            full = reference.search(expected(spec, reader.analyzer, boosts, default_and))
            tree = searcher.search(text, k, mode="tree", default_and=default_and)
            report.comparisons += 1
            problem = compare_with_reference(tree.hits, tree.total, full, k)
            if problem is None:
                answer = [(hit.doc, hit.score, hit.id) for hit in tree.hits]
                # Asking for every match can never push a hit out of the heap, so
                # its first k hits are the tie-break ground truth for a smaller k.
                everything = searcher.search(
                    text, len(physical) + 1, mode="tree", default_and=default_and
                )
                report.comparisons += 1
                if [(hit.doc, hit.score, hit.id) for hit in everything.hits[:k]] != answer:
                    problem = f"the top {k} is not the start of the complete ranking"
            if problem is None:
                parsed = searcher.parse(text, default_and=default_and)
                modes = ["auto"]
                if parsed is not None and searcher._flat_terms(parsed) is not None:
                    modes += ["exhaustive", "maxscore"]
                for mode in modes:
                    other = searcher.search(text, k, mode=mode, default_and=default_and)
                    report.comparisons += 1
                    if [(hit.doc, hit.score, hit.id) for hit in other.hits] != answer:
                        problem = f"mode {other.mode} disagrees with mode tree"
                        break
                    if mode == "exhaustive" and other.total != tree.total:
                        problem = f"mode exhaustive counts {other.total} matches, tree {tree.total}"
                        break
            if problem is not None:
                report.failures.append(
                    f"{what}: query {text!r} (k={k}, k1={k1}, b={b}, boosts={boosts}, "
                    f"default_and={default_and}): {problem}"
                )
                return


def run_seed(seed: int, bug: str | None = None, queries: int = 40) -> SeedReport:
    """Run one random scenario. ``bug`` switches on a planted bug by name."""
    report = SeedReport(seed)
    started = time.perf_counter()
    if bug:
        faults.ACTIVE.add(bug)
    try:
        with tempfile.TemporaryDirectory(prefix="findex-difftest-") as folder:
            _scenario(report, os.path.join(folder, "index"), seed, queries)
    except Exception as exc:  # noqa: BLE001 - any crash of the engine is a finding
        where = traceback.extract_tb(exc.__traceback__)[-1]
        report.failures.append(
            f"engine raised {type(exc).__name__}: {exc} "
            f"({os.path.basename(where.filename)}:{where.lineno})"
        )
    finally:
        if bug:
            faults.ACTIVE.discard(bug)
    report.seconds = time.perf_counter() - started
    return report


def _scenario(report: SeedReport, path: str, seed: int, queries: int) -> None:
    rng = random.Random(seed)
    analyzer = Analyzer(stem=rng.random() < 0.8, stopwords=rng.random() < 0.85)
    gen = _Generator(rng, analyzer)
    model = _Model()
    big = rng.random() < 0.3  # some seeds get long postings lists (several skip blocks)
    next_id = 0
    writer = IndexWriter(path, analyzer, auto_merge=False, merge_factor=rng.randint(2, 4))
    try:
        steps = rng.randint(4, 10)
        for step in range(steps):
            roll = rng.random()
            report.operations += 1
            if roll < 0.45 or not model.live_ids():
                count = rng.randint(150, 500) if big and rng.random() < 0.6 else rng.randint(1, 40)
                for _ in range(count):
                    if model.live_ids() and rng.random() < 0.08:
                        doc_id = rng.choice(model.live_ids())  # replace an existing document
                    else:
                        doc_id = f"d{next_id}"
                        next_id += 1
                    fields = gen.document()
                    writer.add(doc_id, fields)
                    model.add(doc_id, fields)
                    report.docs += 1
            elif roll < 0.65:
                live = model.live_ids()
                for doc_id in rng.sample(live, rng.randint(1, max(1, len(live) // 4))):
                    writer.delete(doc_id)
                    model.delete(doc_id)
            elif roll < 0.85 and len(model.segments) >= 2:
                writer.commit()
                model.commit()
                start = rng.randrange(len(model.segments) - 1)
                count = rng.randint(2, len(model.segments) - start)
                writer.merge(writer.segment_names()[start : start + count])
                model.merge(start, count)
            elif roll < 0.93:
                writer.commit()
                model.commit()
                names = writer.segment_names()
                for merged, new_name in writer.maybe_merge():
                    start = names.index(merged[0])
                    model.merge(start, len(merged))
                    names[start : start + len(merged)] = [new_name] if new_name else []
            else:
                writer.force_merge()
                model.commit()
                if len(model.segments) > 1 or any(not d[2] for d in model.physical()):
                    model.merge(0, len(model.segments))
            if rng.random() < 0.5 or step == steps - 1:
                writer.commit()
                model.commit()
                if writer.segment_names() and len(writer.segment_names()) != len(model.segments):
                    report.failures.append(f"step {step}: segment count differs from the model")
                    return
                _check(report, path, model, gen, rng, queries, f"step {step}")
                if report.failures:
                    return
    finally:
        writer.close(commit=False)


def _run_one(args: tuple[int, str | None, int]) -> SeedReport:
    return run_seed(*args)


def run(
    seeds: int,
    start: int = 0,
    bug: str | None = None,
    queries: int = 40,
    workers: int = 1,
) -> list[SeedReport]:
    """Run ``seeds`` scenarios, optionally on several processes."""
    jobs = [(seed, bug, queries) for seed in range(start, start + seeds)]
    if workers <= 1 or len(jobs) == 1:
        return [_run_one(job) for job in jobs]
    import multiprocessing

    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        return pool.map(_run_one, jobs, chunksize=max(1, len(jobs) // (workers * 8)))
