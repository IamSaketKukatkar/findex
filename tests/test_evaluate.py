import json
import math
import os

import pytest

from findex.bench import percentile, run_bench
from findex.evaluate import (
    DatasetError,
    build_index,
    default_paths,
    evaluate,
    mrr_at,
    ndcg_at,
    read_jsonl,
    read_qrels,
    recall_at,
)
from findex.index import IndexReader


def test_ndcg_by_hand():
    relevance = {"a": 2, "b": 1, "c": 0}
    assert ndcg_at(["a", "b"], relevance, 10) == pytest.approx(1.0)
    got = ndcg_at(["x", "b", "a"], relevance, 10)
    want = (1 / math.log2(3) + 2 / math.log2(4)) / (2 / math.log2(2) + 1 / math.log2(3))
    assert got == pytest.approx(want)
    assert ndcg_at(["x", "y"], relevance, 10) == 0.0
    assert ndcg_at(["x", "a"], relevance, 1) == 0.0
    assert ndcg_at(["a"], {"q": 0}, 10) == 0.0
    assert ndcg_at([], relevance, 10) == 0.0


def test_recall_and_mrr_by_hand():
    relevance = {"a": 1, "b": 2, "c": 0, "d": 1}
    assert recall_at(["a", "x", "b"], relevance, 2) == pytest.approx(1 / 3)
    assert recall_at(["a", "x", "b"], relevance, 100) == pytest.approx(2 / 3)
    assert recall_at(["c"], {"c": 0}, 10) == 0.0
    assert mrr_at(["x", "c", "d"], relevance, 10) == pytest.approx(1 / 3)
    assert mrr_at(["x", "c", "d"], relevance, 2) == 0.0


def test_read_qrels_formats(tmp_path):
    beir = tmp_path / "beir.tsv"
    beir.write_text(
        "query-id\tcorpus-id\tscore\r\nq1\td1\t1\r\nq1\td2\t0\r\n\r\nq2\td9\t2\r\n",
        encoding="utf-8",
    )
    assert read_qrels(str(beir)) == {"q1": {"d1": 1, "d2": 0}, "q2": {"d9": 2}}
    trec = tmp_path / "trec.txt"
    trec.write_text("q1 0 d1 1\nq1 0 d2 3\n", encoding="utf-8")
    assert read_qrels(str(trec)) == {"q1": {"d1": 1, "d2": 3}}
    bad = tmp_path / "bad.tsv"
    bad.write_text("q1\td1\tnot-a-number\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="line 1"):
        read_qrels(str(bad))
    with pytest.raises(DatasetError, match="cannot read"):
        read_qrels(str(tmp_path / "missing.tsv"))


def test_read_jsonl_errors(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"a": 1}\n\n[1, 2]\n', encoding="utf-8")
    with pytest.raises(DatasetError, match="line 3 is not a JSON object"):
        list(read_jsonl(str(path)))
    path.write_text('{"a": 1}\n{oops\n', encoding="utf-8")
    with pytest.raises(DatasetError, match="line 2 is not valid JSON"):
        list(read_jsonl(str(path)))
    with pytest.raises(DatasetError, match="cannot read"):
        list(read_jsonl(str(tmp_path / "missing.jsonl")))


@pytest.fixture
def dataset(tmp_path):
    """A synthetic test collection in BEIR layout, written for this test."""
    folder = tmp_path / "toy"
    (folder / "qrels").mkdir(parents=True)
    topics = ["volcano", "glacier", "orchid", "violin", "comet"]
    with open(folder / "corpus.jsonl", "w", encoding="utf-8") as handle:
        for i in range(60):
            topic = topics[i % 5]
            record = {
                "_id": f"doc{i}",
                "title": f"About {topic} {i}",
                "text": f"{topic} facts number {i} " * 3,
            }
            handle.write(json.dumps(record) + "\n")
    with open(folder / "queries.jsonl", "w", encoding="utf-8") as handle:
        for i, topic in enumerate(topics):
            handle.write(json.dumps({"_id": f"q{i}", "text": f"What is a {topic}?"}) + "\n")
        handle.write(json.dumps({"_id": "unjudged", "text": "ignored"}) + "\n")
    with open(folder / "qrels" / "test.tsv", "w", encoding="utf-8") as handle:
        handle.write("query-id\tcorpus-id\tscore\n")
        for i in range(5):
            for j in range(i, 60, 5):
                handle.write(f"q{i}\tdoc{j}\t1\n")
    return str(folder)


@pytest.mark.parametrize("layout", ["flat", "fields"])
def test_evaluate_end_to_end(dataset, tmp_path, layout):
    corpus, queries, qrels = default_paths(dataset)
    index = str(tmp_path / "idx")
    built = build_index(corpus, index, layout)
    assert built["docs"] == 60
    result = evaluate(index, queries, qrels, check=True)
    assert result["queries"] == 5 and result["docs"] == 60
    assert result["ndcg@10"] == pytest.approx(1.0)
    assert result["recall@100"] == pytest.approx(1.0)
    assert result["mrr@10"] == pytest.approx(1.0)
    assert result["check"]["mismatches"] == 0 and result["check"]["comparisons"] == 15
    with IndexReader(index) as reader:
        assert reader.fields == (["contents"] if layout == "flat" else ["text", "title"])


def test_evaluate_reports_missing_queries(dataset, tmp_path):
    corpus, queries, qrels = default_paths(dataset)
    index = str(tmp_path / "idx")
    build_index(corpus, index)
    with open(qrels, "a", encoding="utf-8") as handle:
        handle.write("q99\tdoc1\t1\n")
    with pytest.raises(DatasetError, match="q99"):
        evaluate(index, queries, qrels)
    with pytest.raises(ValueError):
        build_index(corpus, str(tmp_path / "other"), "sideways")


def test_percentile():
    values = [float(v) for v in range(1, 101)]
    assert percentile(values, 0.5) == 50.0
    assert percentile(values, 0.99) == 99.0
    assert percentile(values, 1.0) == 100.0
    assert percentile([7.0], 0.99) == 7.0
    assert percentile([], 0.5) == 0.0


def test_bench_report(dataset, tmp_path):
    corpus, _, _ = default_paths(dataset)
    index = str(tmp_path / "idx")
    build_index(corpus, index)
    with IndexReader(index) as reader:
        report = run_bench(
            reader, ["volcano facts", "the of", "glacier number 7", "comet"], k=5, repeats=2
        )
        assert report["queries"] == 3 and report["skipped_empty"] == 1 and report["mismatches"] == 0
        assert set(report["modes"]) == {"maxscore", "exhaustive"}
        for row in report["modes"].values():
            assert 0 < row["p50_ms"] <= row["p99_ms"] <= row["max_ms"]
        assert (
            report["modes"]["exhaustive"]["postings_scored"]
            >= report["modes"]["maxscore"]["postings_scored"]
        )
        syntax = run_bench(reader, ["volcano AND facts"], k=5, repeats=1, plain=False)
        assert list(syntax["modes"]) == ["auto"] and "mismatches" not in syntax
        with pytest.raises(ValueError):
            run_bench(reader, ["x"], k=0)
        with pytest.raises(ValueError):
            run_bench(reader, ["x"], repeats=0)
    assert os.path.isdir(index)
