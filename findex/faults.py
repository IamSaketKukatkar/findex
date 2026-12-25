"""Deliberate bugs that can be switched on to prove the tests notice them.

A test suite that always says "pass" proves nothing. Each name below turns on
one realistic mistake somewhere in the engine. The differential harness
(``findex difftest --bug NAME``) and the unit tests must fail when a bug is
active. Nothing here is reachable from normal use: ``ACTIVE`` is empty unless
a test or the ``difftest`` command fills it.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

KNOWN: dict[str, str] = {
    "varint_boundary": "codec: a value of exactly 128 (or 16384, ...) loses its top byte",
    "skip_off_by_one": "postings: the skip table lands one block too far when the target "
    "is the last document of a block",
    "maxscore_prune": "MaxScore: upper bounds are 20% too low, so real results get pruned",
    "tie_break": "top-k: a later document with an equal score replaces an earlier one",
    "phrase_gap": "phrase: the gap left by a removed stop word is ignored",
    "merge_remap": "merge: document numbers are not renumbered after dropping deleted documents",
    "local_avgdl": "BM25: average length is taken from one segment, not the whole index",
    "prefix_first_block": "prefix: only the first dictionary block of a prefix range is read",
}

ACTIVE: set[str] = set()


@contextmanager
def planted(name: str) -> Iterator[None]:
    """Switch one planted bug on for the duration of a ``with`` block."""
    if name not in KNOWN:
        raise ValueError(f"unknown planted bug {name!r}; known: {', '.join(sorted(KNOWN))}")
    ACTIVE.add(name)
    try:
        yield
    finally:
        ACTIVE.discard(name)
