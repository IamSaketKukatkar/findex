"""Spelling suggestions: the dictionary words closest to a mistyped word.

"Closest" is edit distance: the number of single-character insertions,
deletions, substitutions and swaps of two neighbouring characters needed to
turn one word into the other ("serach" -> "search" is one swap). This
variant is called optimal string alignment distance.

Comparing the query against every word separately would redo the same work
again and again, because a sorted dictionary is full of words that share a
beginning ("search", "searched", "searches", ...). The distance table is
built one row per character of the candidate, so the rows for a shared
beginning are computed once and reused, and when a beginning is already too
far from the query, every word that starts with it is skipped without any
work at all.

Suggestions come from the hidden ``_w`` field, which holds the words as
written (case-folded but not stemmed), with the number of documents each
occurs in. The more common word wins a tie. Those counts are only ever
added up by merges, so they can include documents deleted since.
"""

from __future__ import annotations

from dataclasses import dataclass

from findex.analysis import normalize
from findex.index import IndexReader
from findex.segment import WORD_FIELD, SegmentReader

MAX_DISTANCE = 3
_PREFIX = (WORD_FIELD + "\0").encode("utf-8")


@dataclass
class Suggestion:
    word: str
    distance: int
    docs: int


def edit_distance(a: str, b: str) -> int:
    """Optimal string alignment distance, the plain two-loop way."""
    rows = [list(range(len(b) + 1))]
    for i in range(1, len(a) + 1):
        row = [i]
        for j in range(1, len(b) + 1):
            best = min(
                rows[i - 1][j] + 1,
                row[j - 1] + 1,
                rows[i - 1][j - 1] + (a[i - 1] != b[j - 1]),
            )
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                best = min(best, rows[i - 2][j - 2] + 1)
            row.append(best)
        rows.append(row)
    return rows[-1][-1]


def _scan(segment: SegmentReader, query: str, limit: int, found: dict[str, list[int]]) -> None:
    n = len(query)
    rows = [list(range(n + 1))]  # rows[d]: distances after d characters of the candidate
    previous = ""
    valid = 0  # rows[0..valid] belong to previous[:valid]
    dead = -1  # >= 0: every word sharing this many leading characters is hopeless
    cut = len(_PREFIX)
    for key, info in segment.iter_terms(_PREFIX):
        word = key[cut:].decode("utf-8")
        shared = 0
        for x, y in zip(previous, word):  # noqa: B905 - stops at the shorter word
            if x != y:
                break
            shared += 1
        previous = word
        if valid > shared:
            valid = shared
        if dead >= 0:
            if shared >= dead:
                continue
            dead = -1
        if abs(len(word) - n) > limit:
            continue
        del rows[valid + 1 :]
        for d in range(valid, len(word)):
            ch = word[d]
            above = rows[d]
            row = [d + 1]
            for j in range(1, n + 1):
                best = above[j - 1] + (query[j - 1] != ch)
                other = above[j] + 1
                if other < best:
                    best = other
                other = row[j - 1] + 1
                if other < best:
                    best = other
                if d and j > 1 and ch == query[j - 2] and word[d - 1] == query[j - 1]:
                    other = rows[d - 1][j - 2] + 1
                    if other < best:
                        best = other
                row.append(best)
            rows.append(row)
            valid = d + 1
            if min(row) > limit and min(above) >= limit:
                # Later rows are built from these two, so nothing below this
                # beginning can come back within the limit.
                dead = d + 1
                break
        else:
            distance = rows[len(word)][n]
            if distance <= limit:
                entry = found.setdefault(word, [distance, 0])
                entry[1] += info[0]


def suggest(
    reader: IndexReader, word: str, max_distance: int = 2, limit: int = 5
) -> list[Suggestion]:
    """Dictionary words within ``max_distance`` edits of ``word``, best first."""
    if not 0 <= max_distance <= MAX_DISTANCE:
        raise ValueError(f"max_distance must be between 0 and {MAX_DISTANCE}")
    if limit < 1:
        raise ValueError("limit must be at least 1")
    query = normalize(word)
    found: dict[str, list[int]] = {}
    for segment in reader.segments:
        _scan(segment, query, max_distance, found)
    ranked = sorted(found.items(), key=lambda item: (item[1][0], -item[1][1], item[0]))
    return [Suggestion(w, distance, docs) for w, (distance, docs) in ranked[:limit]]


def word_docs(reader: IndexReader, word: str) -> int:
    """In how many documents the word occurs as written (case-folded)."""
    key = _PREFIX + normalize(word).encode("utf-8")
    total = 0
    for segment in reader.segments:
        info = segment.lookup(key)
        if info is not None:
            total += info[0]
    return total


def did_you_mean(reader: IndexReader, text: str, max_distance: int = 2) -> str | None:
    """Rewrite plain query text with unknown words replaced, or None if nothing changes."""
    changed = False
    out = []
    for raw in text.split():
        core = raw.strip("\"'()^*:.,;!?")
        # A prefix such as elect* is not a whole word, so it is never "misspelled".
        is_prefix = raw.rstrip("\"')").endswith("*")
        if (
            core
            and not is_prefix
            and core.isalpha()
            and len(core) >= 3
            and core not in ("AND", "OR", "NOT")
            and reader.analyzer.term(core)
            and not word_docs(reader, core)
        ):
            options = suggest(reader, core, max_distance, 1)
            if options and options[0].distance > 0:
                out.append(raw.replace(core, options[0].word))
                changed = True
                continue
        out.append(raw)
    return " ".join(out) if changed else None
