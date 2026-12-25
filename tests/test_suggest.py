import random

import pytest

from findex.analysis import Analyzer
from findex.index import IndexReader, IndexWriter
from findex.suggest import did_you_mean, edit_distance, suggest, word_docs


@pytest.mark.parametrize(
    ("a", "b", "distance"),
    [
        ("", "", 0),
        ("abc", "", 3),
        ("search", "search", 0),
        ("search", "serach", 1),  # one swap
        ("search", "saerch", 1),
        ("kitten", "sitting", 3),
        ("flaw", "lawn", 2),
        ("ca", "abc", 3),  # optimal string alignment, not full Damerau (which gives 2)
        ("café", "cafe", 1),
    ],
)
def test_edit_distance(a, b, distance):
    assert edit_distance(a, b) == edit_distance(b, a) == distance


@pytest.fixture
def words_index(tmp_path):
    rng = random.Random(17)
    alphabet = "abcde"
    words = sorted(
        {"".join(rng.choice(alphabet) for _ in range(rng.randint(3, 8))) for _ in range(1500)}
    )
    path = str(tmp_path / "i")
    counts: dict[str, int] = {}
    with IndexWriter(path, Analyzer(stem=False), auto_merge=False) as writer:
        for i in range(400):
            chosen = rng.sample(words, 12)
            for word in set(chosen):
                counts[word] = counts.get(word, 0) + 1
            writer.add(f"d{i}", {"text": " ".join(chosen)})
            if i % 100 == 99:
                writer.commit()  # several segments: counts must be added up
    reader = IndexReader(path)
    yield reader, counts
    reader.close()


def test_property_suggestions_equal_brute_force(words_index):
    reader, counts = words_index
    rng = random.Random(23)
    assert len(reader.segments) == 4
    for _ in range(150):
        base = rng.choice(sorted(counts))
        chars = list(base)
        for _ in range(rng.randint(0, 2)):
            roll = rng.random()
            i = rng.randrange(len(chars)) if chars else 0
            if roll < 0.3 and chars:
                del chars[i]
            elif roll < 0.6:
                chars.insert(i, rng.choice("abcdex"))
            elif roll < 0.8 and chars:
                chars[i] = rng.choice("abcdex")
            elif len(chars) > 1:
                j = min(i, len(chars) - 2)
                chars[j], chars[j + 1] = chars[j + 1], chars[j]
        query = "".join(chars)
        for limit in (0, 1, 2, 3):
            expected = sorted(
                ((edit_distance(query, word), -docs, word) for word, docs in counts.items()),
            )
            expected = [(w, d, -n) for d, n, w in expected if d <= limit]
            got = [(s.word, s.distance, s.docs) for s in suggest(reader, query, limit, 10**6)]
            assert got == expected


def test_common_words_win_ties_and_exact_matches_come_first(tmp_path):
    path = str(tmp_path / "i")
    with IndexWriter(path) as writer:
        writer.add("1", {"text": "search searching searched"})
        writer.add("2", {"text": "search sea"})
        writer.add("3", {"title": "Search", "text": "starch"})
    with IndexReader(path) as reader:
        assert word_docs(reader, "SEARCH") == 3 and word_docs(reader, "serach") == 0
        got = suggest(reader, "serach", 2, 3)
        assert [(s.word, s.distance, s.docs) for s in got][:2] == [
            ("search", 1, 3),
            ("starch", 2, 1),
        ]
        assert suggest(reader, "search", 0, 5)[0].distance == 0
        assert suggest(reader, "zzzzzzzzzz", 2, 5) == []
        assert did_you_mean(reader, "serach engine") == "search engine"
        assert did_you_mean(reader, '"serach" AND the') == '"search" AND the'
        assert did_you_mean(reader, "search") is None
        assert did_you_mean(reader, "qqqqqqqqqq") is None
        assert did_you_mean(reader, "serac*") is None
        assert did_you_mean(reader, "(serac*)") is None


def test_argument_validation(words_index):
    reader, _ = words_index
    with pytest.raises(ValueError):
        suggest(reader, "abc", 4)
    with pytest.raises(ValueError):
        suggest(reader, "abc", -1)
    with pytest.raises(ValueError):
        suggest(reader, "abc", 1, 0)
