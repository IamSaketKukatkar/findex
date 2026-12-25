"""Measuring search quality on a test collection with relevance judgements.

A test collection is a set of documents, a set of queries, and for each
query a list of documents that people judged relevant ("qrels"). This
module reads the BEIR layout (``corpus.jsonl``, ``queries.jsonl``,
``qrels/test.tsv``), runs every judged query and reports:

* **nDCG@10**: are the relevant documents near the top of the first ten?
  Each result adds ``relevance / log2(rank + 1)``; the sum is divided by the
  best sum any ordering could reach. 1.0 is a perfect first page.
* **Recall@100 / @1000**: what fraction of the relevant documents are
  somewhere in the first 100 / 1000 results.
* **MRR@10**: 1 / rank of the first relevant result, 0 if none in ten.

The definitions follow ``trec_eval`` (linear gain, log2 discount), averaged
over every query that has at least one judgement.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Iterator

from findex.analysis import Analyzer
from findex.index import IndexReader, IndexWriter
from findex.search import Searcher


class DatasetError(Exception):
    """A test-collection file is missing or malformed (one plain line)."""


def read_jsonl(path: str) -> Iterator[dict]:
    try:
        handle = open(path, encoding="utf-8")  # noqa: SIM115 - closed by the with below
    except OSError as exc:
        raise DatasetError(f"cannot read {path}: {exc.strerror}") from None
    with handle:
        for number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                raise DatasetError(f"{path} line {number} is not valid JSON") from None
            if not isinstance(record, dict):
                raise DatasetError(f"{path} line {number} is not a JSON object")
            yield record


def read_qrels(path: str) -> dict[str, dict[str, int]]:
    """``{query id: {document id: relevance}}`` from a BEIR/TREC qrels file."""
    qrels: dict[str, dict[str, int]] = {}
    try:
        handle = open(path, encoding="utf-8")  # noqa: SIM115 - closed by the with below
    except OSError as exc:
        raise DatasetError(f"cannot read {path}: {exc.strerror}") from None
    with handle:
        for number, line in enumerate(handle, 1):
            parts = line.split()
            if not parts or (number == 1 and parts[0] == "query-id"):
                continue
            try:
                if len(parts) == 3:
                    query_id, doc_id, relevance = parts[0], parts[1], int(parts[2])
                elif len(parts) == 4:  # TREC: query 0 document relevance
                    query_id, doc_id, relevance = parts[0], parts[2], int(parts[3])
                else:
                    raise ValueError
            except ValueError:
                raise DatasetError(
                    f"{path} line {number} is not 'query document relevance'"
                ) from None
            qrels.setdefault(query_id, {})[doc_id] = relevance
    return qrels


def ndcg_at(ranked: list[str], relevance: dict[str, int], k: int) -> float:
    gains = [relevance.get(doc_id, 0) for doc_id in ranked[:k]]
    dcg = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(gains) if gain > 0)
    ideal = sorted((gain for gain in relevance.values() if gain > 0), reverse=True)[:k]
    best = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(ideal))
    return dcg / best if best else 0.0


def recall_at(ranked: list[str], relevance: dict[str, int], k: int) -> float:
    relevant = {doc_id for doc_id, gain in relevance.items() if gain > 0}
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def mrr_at(ranked: list[str], relevance: dict[str, int], k: int) -> float:
    for rank, doc_id in enumerate(ranked[:k], 1):
        if relevance.get(doc_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def build_index(
    corpus_path: str, index_path: str, layout: str = "flat", analyzer: Analyzer | None = None
) -> dict[str, float]:
    """Index a BEIR corpus. ``flat``: title and text as one field; ``fields``: two fields."""
    if layout not in ("flat", "fields"):
        raise ValueError("layout must be 'flat' or 'fields'")
    started = time.perf_counter()
    count = 0
    with IndexWriter(index_path, analyzer) as writer:
        for record in read_jsonl(corpus_path):
            doc_id = record.get("_id", record.get("id"))
            if doc_id is None:
                raise DatasetError(f"{corpus_path}: a document has no '_id'")
            title = str(record.get("title") or "")
            text = str(record.get("text") or "")
            if layout == "flat":
                fields = {"contents": (title + " " + text) if title else text}
            else:
                fields = {"title": title, "text": text}
            writer.add(str(doc_id), fields)
            count += 1
        writer.force_merge()
    return {"docs": count, "index_seconds": time.perf_counter() - started}


def evaluate(
    index_path: str,
    queries_path: str,
    qrels_path: str,
    *,
    k1: float = 1.2,
    b: float = 0.75,
    field_boosts: dict[str, float] | None = None,
    depth: int = 1000,
    check: bool = False,
    mode: str = "auto",
) -> dict[str, object]:
    """Run every judged query and average the metrics.

    With ``check`` every query is also run with exhaustive scoring at k = 10,
    100 and 1000 and the two answers are required to be identical.
    """
    qrels = read_qrels(qrels_path)
    queries = {}
    for record in read_jsonl(queries_path):
        query_id = str(record.get("_id", record.get("id")))
        if query_id in qrels:
            queries[query_id] = str(record.get("text") or "")
    missing = sorted(set(qrels) - set(queries))
    if missing:
        raise DatasetError(
            f"{len(missing)} judged queries (first: {missing[0]}) are not in {queries_path}"
        )
    totals = {"ndcg@10": 0.0, "recall@100": 0.0, "recall@1000": 0.0, "mrr@10": 0.0}
    checked = mismatches = 0
    scored_maxscore = scored_exhaustive = 0
    seconds = 0.0
    with IndexReader(index_path) as reader:
        searcher = Searcher(reader, k1=k1, b=b, field_boosts=field_boosts)
        for query_id in sorted(queries):
            text = queries[query_id]
            started = time.perf_counter()
            result = searcher.search(text, depth, plain=True, mode=mode)
            seconds += time.perf_counter() - started
            ranked = [hit.id for hit in result.hits]
            relevance = qrels[query_id]
            totals["ndcg@10"] += ndcg_at(ranked, relevance, 10)
            totals["recall@100"] += recall_at(ranked, relevance, 100)
            totals["recall@1000"] += recall_at(ranked, relevance, 1000)
            totals["mrr@10"] += mrr_at(ranked, relevance, 10)
            if check and searcher.parse(text, plain=True) is not None:
                for k in (10, 100, 1000):
                    fast = searcher.search(text, k, plain=True, mode="maxscore")
                    slow = searcher.search(text, k, plain=True, mode="exhaustive")
                    checked += 1
                    scored_maxscore += fast.postings_scored
                    scored_exhaustive += slow.postings_scored
                    if [(h.doc, h.score) for h in fast.hits] != [
                        (h.doc, h.score) for h in slow.hits
                    ]:
                        mismatches += 1
        out: dict[str, object] = {
            "queries": len(queries),
            "docs": reader.num_docs,
            "index_bytes": reader.size_bytes(),
            "k1": k1,
            "b": b,
            "search_seconds": seconds,
        }
    for name, value in totals.items():
        out[name] = value / len(queries) if queries else 0.0
    if check:
        out["check"] = {
            "comparisons": checked,
            "mismatches": mismatches,
            "postings_scored_maxscore": scored_maxscore,
            "postings_scored_exhaustive": scored_exhaustive,
        }
    return out


def default_paths(folder: str) -> tuple[str, str, str]:
    """corpus, queries and test qrels inside a BEIR dataset folder."""
    return (
        os.path.join(folder, "corpus.jsonl"),
        os.path.join(folder, "queries.jsonl"),
        os.path.join(folder, "qrels", "test.tsv"),
    )
