"""Query latency: MaxScore against exhaustive scoring on the same queries.

Every query is run in both modes. The answers must be identical; the report
counts any that are not. Latency is wall-clock time of ``Searcher.search``
on text, so it includes parsing, dictionary lookups, scoring and fetching
the ids of the hits. Each query is timed ``repeats`` times after one untimed
warm-up pass and the median is kept, then percentiles are taken over
queries. Everything runs on one thread.
"""

from __future__ import annotations

import statistics
import time

from findex.index import IndexReader
from findex.search import Searcher


def percentile(values: list[float], fraction: float) -> float:
    """Nearest-rank percentile (the value at or above ``fraction`` of the sample)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, -(-len(ordered) * fraction // 1))  # ceiling
    return ordered[min(len(ordered), int(rank)) - 1]


def run_bench(
    reader: IndexReader,
    queries: list[str],
    *,
    k: int = 10,
    repeats: int = 3,
    plain: bool = True,
    k1: float = 1.2,
    b: float = 0.75,
    field_boosts: dict[str, float] | None = None,
) -> dict[str, object]:
    if k < 1:
        raise ValueError("k must be at least 1")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    searcher = Searcher(reader, k1=k1, b=b, field_boosts=field_boosts)
    usable = [q for q in queries if searcher.parse(q, plain=plain) is not None]
    modes = ["maxscore", "exhaustive"]
    if not plain:
        modes = ["auto"]
    answers: dict[str, list] = {}
    report: dict[str, object] = {
        "queries": len(usable),
        "skipped_empty": len(queries) - len(usable),
        "k": k,
        "repeats": repeats,
        "docs": reader.num_docs,
        "segments": len(reader.segments),
        "index_bytes": reader.size_bytes(),
        "modes": {},
    }
    for mode in modes:
        for text in usable:  # warm-up
            searcher.search(text, k, plain=plain, mode=mode)
        latencies = []
        postings = blocks = 0
        results = []
        for text in usable:
            samples = []
            for _ in range(repeats):
                started = time.perf_counter()
                result = searcher.search(text, k, plain=plain, mode=mode)
                samples.append(time.perf_counter() - started)
            latencies.append(statistics.median(samples) * 1000.0)
            postings += result.postings_scored
            blocks += result.blocks_decoded
            results.append([(hit.doc, hit.score) for hit in result.hits])
        answers[mode] = results
        report["modes"][mode] = {  # type: ignore[index]
            "p50_ms": percentile(latencies, 0.50),
            "p90_ms": percentile(latencies, 0.90),
            "p99_ms": percentile(latencies, 0.99),
            "max_ms": max(latencies, default=0.0),
            "mean_ms": statistics.fmean(latencies) if latencies else 0.0,
            "postings_scored": postings,
            "blocks_decoded": blocks,
        }
    if len(modes) == 2:
        report["mismatches"] = sum(
            1
            for fast, slow in zip(answers["maxscore"], answers["exhaustive"], strict=True)
            if fast != slow
        )
    return report
