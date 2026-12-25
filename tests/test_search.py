import math
import random

import pytest

from findex import faults
from findex.analysis import Analyzer
from findex.index import IndexReader, IndexWriter
from findex.query import QueryError
from findex.search import Searcher


@pytest.fixture
def searcher(make_index):
    reader = IndexReader(make_index())
    yield Searcher(reader)
    reader.close()


def ids(searcher, query, k=10, **options):
    return [hit.id for hit in searcher.search(query, k, **options).hits]


def test_bm25_score_matches_the_formula_by_hand(tmp_path):
    docs = [("a", "cat cat dog"), ("b", "cat bird bird bird bird"), ("c", "fish")]
    path = str(tmp_path / "i")
    with IndexWriter(path, Analyzer(stem=False)) as writer:
        for doc_id, text in docs:
            writer.add(doc_id, {"text": text})
    k1, b = 1.2, 0.75
    n, avgdl = 3, (3 + 5 + 1) / 3
    idf = math.log(1 + (n - 2 + 0.5) / (2 + 0.5))

    def bm25(tf, dl):
        return idf * (k1 + 1) * tf / (tf + k1 * (1 - b + b * dl / avgdl))

    with IndexReader(path) as reader:
        hits = Searcher(reader).search("cat", 10).hits
    assert [hit.id for hit in hits] == ["a", "b"]
    assert hits[0].score == pytest.approx(bm25(2, 3), rel=1e-12)
    assert hits[1].score == pytest.approx(bm25(1, 5), rel=1e-12)


def test_ranked_or_query(searcher):
    assert ids(searcher, "lazy dog")[:2] == ["dog", "fox"]
    assert ids(searcher, "zebra") == []
    assert ids(searcher, "zebra dog") == ["dog", "fox"]


def test_and_or_not(searcher):
    assert sorted(ids(searcher, "lazy AND fox")) == ["dog", "fox"]
    assert sorted(ids(searcher, "state OR running")) == ["art", "art2", "run"]
    assert ids(searcher, "state NOT museum") == ["art"]
    assert ids(searcher, "state -museum -search") == []
    assert sorted(ids(searcher, "NOT (dog OR art)")) == ["run", "uni"]
    assert ids(searcher, "dog AND zebra") == []
    assert sorted(ids(searcher, "dog OR NOT (art OR run)")) == ["dog", "fox", "uni"]


def test_default_and(searcher):
    assert ids(searcher, "quick lazy", default_and=True) == ["fox"]
    assert sorted(ids(searcher, "quick lazy")) == ["dog", "fox"]


def test_stemming_connects_word_forms(searcher):
    assert ids(searcher, "runner") == ["run"]
    assert sorted(ids(searcher, "foxes")) == ["dog", "fox"]


def test_phrase_respects_order_and_stop_word_gaps(searcher):
    assert ids(searcher, '"state of the art"') == ["art"]
    assert ids(searcher, '"art of the state"') == ["art2"]
    assert ids(searcher, '"state art"') == []
    assert ids(searcher, '"quick brown fox"') == ["fox"]
    assert ids(searcher, '"brown quick"') == []


def test_phrase_frequency_counts_every_occurrence(tmp_path):
    path = str(tmp_path / "i")
    with IndexWriter(path) as writer:
        writer.add("once", {"text": "new york is big"})
        writer.add("twice", {"text": "new york new york"})
        writer.add("split", {"text": "new big york"})
    with IndexReader(path) as reader:
        assert ids(Searcher(reader, b=0), '"new york"') == ["twice", "once"]
        assert ids(Searcher(reader), '"new york new york"') == ["twice"]


def test_prefix(searcher):
    assert sorted(ids(searcher, "sta*")) == ["art", "art2"]
    assert sorted(ids(searcher, "title:la*")) == ["dog"]
    assert ids(searcher, "zz*") == []
    result = searcher.search("fo*", 10)
    assert all(hit.score == 2.0 or hit.score == 1.0 for hit in result.hits)  # title + text, or one


def test_prefix_expansion_limit(make_index):
    with IndexReader(make_index()) as reader:
        limited = Searcher(reader, max_expansions=1)
        with pytest.raises(QueryError, match="longer prefix"):
            limited.search("s*")


def test_fields_and_boosts(make_index):
    with IndexReader(make_index()) as reader:
        assert ids(Searcher(reader), "title:art") == ["art", "art2"]
        assert ids(Searcher(reader), "title:lazy") == ["dog"]
        assert ids(Searcher(reader, default_fields=["title"]), "lazy") == ["dog"]
        plain = Searcher(reader).search("lazy", 10).hits
        boosted = Searcher(reader, field_boosts={"title": 10.0}).search("lazy", 10).hits
        assert boosted[0].id == "dog" and boosted[0].score > plain[0].score


def test_unicode_search(searcher):
    assert ids(searcher, "東京") == ["uni"]
    assert ids(searcher, "CAFÉ") == ["uni"]
    assert ids(searcher, "café") == ["uni"]
    assert ids(searcher, "हिन्दी") == ["uni"]
    assert ids(searcher, "\U0001f30d") == []


def test_empty_and_stop_word_only_queries(searcher):
    for query in ("", "   ", "the of", "!!!"):
        result = searcher.search(query)
        assert result.hits == [] and result.total == 0


def test_k_and_mode_validation(searcher):
    with pytest.raises(ValueError):
        searcher.search("dog", 0)
    with pytest.raises(ValueError):
        searcher.search("dog", 5, mode="fastest")
    with pytest.raises(QueryError):
        searcher.search("dog AND fox", 5, mode="maxscore")
    with pytest.raises(QueryError):
        searcher.search('"lazy dog"', 5, mode="exhaustive")
    assert len(searcher.search("the dog art state fox running", 2).hits) == 2


def test_ranking_parameter_validation(make_index):
    with IndexReader(make_index()) as reader:
        for bad in ({"k1": -1}, {"b": 1.5}, {"b": -0.1}):
            with pytest.raises(ValueError):
                Searcher(reader, **bad)


def test_three_modes_agree_exactly(searcher):
    for query in (
        "dog",
        "lazy dog fox",
        "state art art search bm25 rank",
        "title:art text:art dog",
    ):
        for k in (1, 2, 3, 10):
            answers = [
                [(h.doc, h.score) for h in searcher.search(query, k, mode=mode).hits]
                for mode in ("tree", "exhaustive", "maxscore", "auto")
            ]
            assert answers[0] == answers[1] == answers[2] == answers[3]
    assert searcher.search("lazy dog", 5).mode == "maxscore"
    assert searcher.search("lazy AND dog", 5).mode == "tree"


def test_totals(searcher):
    assert searcher.search("dog fox", 1, mode="tree").total == 2
    assert searcher.search("dog fox", 1, mode="exhaustive").total == 2
    assert searcher.search("dog fox", 1, mode="maxscore").total is None


def test_ties_go_to_the_older_document(tmp_path):
    path = str(tmp_path / "i")
    with IndexWriter(path, auto_merge=False) as writer:
        for i in range(30):
            writer.add(f"d{i:02d}", {"text": "same words here"})
            if i % 7 == 6:
                writer.commit()
    with IndexReader(path) as reader:
        searcher = Searcher(reader)
        for mode in ("tree", "exhaustive", "maxscore"):
            assert ids(searcher, "same words", 5, mode=mode) == [f"d{i:02d}" for i in range(5)]
        with faults.planted("tie_break"):
            assert ids(searcher, "same words", 5, mode="tree") != [f"d{i:02d}" for i in range(5)]


def test_deleted_documents_never_come_back(make_index):
    path = make_index(commit_every=2, auto_merge=False)
    with IndexWriter(path, auto_merge=False) as writer:
        writer.delete("fox")
    with IndexReader(path) as reader:
        searcher = Searcher(reader)
        for mode in ("tree", "exhaustive", "maxscore"):
            assert ids(searcher, "lazy dog quick", mode=mode) == ["dog"]
        assert "fox" not in ids(searcher, "NOT zebra")
        assert ids(searcher, '"quick brown"') == [] and ids(searcher, "qui*") == []


def test_maxscore_scores_fewer_postings_and_returns_the_same(tmp_path):
    rng = random.Random(8)
    path = str(tmp_path / "i")
    with IndexWriter(path, Analyzer(stem=False), auto_merge=False) as writer:
        for i in range(3000):
            words = ["common"] * rng.randint(1, 3) + [
                f"filler{rng.randrange(50)}" for _ in range(8)
            ]
            if i % 150 == 0:
                words += ["rare"] * rng.randint(1, 3)
            writer.add(f"d{i}", {"text": " ".join(words)})
            if i % 1000 == 999:
                writer.commit()
    with IndexReader(path) as reader:
        searcher = Searcher(reader)
        fast = searcher.search("rare common", 3, mode="maxscore")
        slow = searcher.search("rare common", 3, mode="exhaustive")
        assert [(h.doc, h.score) for h in fast.hits] == [(h.doc, h.score) for h in slow.hits]
        assert slow.postings_scored == 3020
        assert fast.postings_scored < slow.postings_scored / 5
        assert fast.blocks_decoded < slow.blocks_decoded
        with faults.planted("maxscore_prune"):
            broken = searcher.search("rare common", 3, mode="maxscore")
        assert [(h.doc, h.score) for h in broken.hits] != [(h.doc, h.score) for h in slow.hits]


def test_a_field_missing_from_the_index_matches_nothing(searcher):
    assert ids(searcher, "nosuchfield:dog") == []  # read as the phrase "nosuchfield dog"
    with IndexReader(searcher.reader.path) as reader:
        other = Searcher(reader, default_fields=["author"])
        assert ids(other, "dog") == [] and ids(other, '"lazy dog"') == [] and ids(other, "d*") == []


def test_searching_an_empty_index(tmp_path):
    path = str(tmp_path / "i")
    IndexWriter(path).close()
    with IndexReader(path) as reader:
        searcher = Searcher(reader)
        assert searcher.search("dog").hits == []
        assert searcher.search("NOT dog").hits == []
        assert searcher.search("d*").hits == []
