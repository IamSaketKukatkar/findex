import os
import random
from array import array

import pytest

from findex import faults
from findex.analysis import Analyzer
from findex.index import IndexReader, IndexWriter
from findex.segment import (
    BLOCK,
    END,
    IndexCorruptError,
    SegmentReader,
    impact_frontier,
    read_deletes,
    write_deletes,
)


@pytest.fixture
def big(tmp_path):
    """One segment, 1,000 documents; 'common' is in 2 of 3, 'rare' in every 97th."""
    rng = random.Random(3)
    path = str(tmp_path / "big")
    expected = {"common": {}, "rare": {}}
    with IndexWriter(path, Analyzer(stem=False), auto_merge=False) as writer:
        for doc in range(1000):
            words = [f"w{rng.randrange(300)}" for _ in range(rng.randint(1, 12))]
            if doc % 3:
                for _ in range(rng.randint(1, 4)):
                    words.insert(rng.randrange(len(words) + 1), "common")
            if doc % 97 == 0:
                words.append("rare")
            for word in ("common", "rare"):
                positions = [i for i, w in enumerate(words) if w == word]
                if positions:
                    expected[word][doc] = positions
            writer.add(f"d{doc}", {"text": " ".join(words)})
    reader = IndexReader(path)
    yield reader.segments[0], expected
    reader.close()


def cursor(segment, term, counters=None):
    return segment.postings(segment.lookup(b"text\0" + term.encode()), counters)


def test_postings_iterate_in_order_with_counts_and_positions(big):
    segment, expected = big
    for term in ("common", "rare"):
        postings = cursor(segment, term)
        assert postings.df == len(expected[term])
        seen = {}
        while postings.next() != END:
            assert postings.tf() == len(expected[term][postings.doc])
            seen[postings.doc] = postings.positions()
        assert seen == expected[term]
        assert postings.next() == END


def test_long_lists_use_several_blocks(big):
    segment, expected = big
    assert len(expected["common"]) > 4 * BLOCK
    blocks = list(cursor(segment, "common").blocks())
    assert len(blocks) == -(-len(expected["common"]) // BLOCK)
    assert [doc for docs, _ in blocks for doc in docs] == sorted(expected["common"])


def test_property_advance_equals_a_linear_scan(big):
    segment, expected = big
    docs = sorted(expected["common"])
    rng = random.Random(11)
    for _ in range(300):
        postings = cursor(segment, "common")
        current = -1
        while True:
            target = current + rng.choice([1, 1, 2, 5, 40, 130, 400])
            want = next((doc for doc in docs if doc >= target), END)
            got = postings.advance(target) if rng.random() < 0.8 else None
            if got is None:
                want = next((doc for doc in docs if doc > current), END)
                got = postings.next()
            assert got == want == postings.doc
            if got == END:
                break
            assert postings.tf() == len(expected["common"][got])
            assert postings.positions() == expected["common"][got]
            current = got


def test_advance_to_every_block_boundary(big):
    segment, expected = big
    docs = sorted(expected["common"])
    for index in range(BLOCK - 1, len(docs), BLOCK):
        for target in (docs[index], docs[index] + 1):
            postings = cursor(segment, "common")
            assert postings.advance(target) == next((d for d in docs if d >= target), END)


def test_planted_skip_bug_is_caught_at_block_boundaries(big):
    segment, expected = big
    docs = sorted(expected["common"])
    with faults.planted("skip_off_by_one"):
        wrong = 0
        for index in range(BLOCK - 1, len(docs) - 1, BLOCK):
            postings = cursor(segment, "common")
            if postings.advance(docs[index]) != docs[index]:
                wrong += 1
    assert wrong > 0


def test_skip_table_avoids_decoding_blocks(big):
    segment, expected = big
    docs = sorted(expected["common"])
    counters = [0, 0]
    postings = cursor(segment, "common", counters)
    assert postings.advance(docs[-1]) == docs[-1]
    assert counters[0] == 1  # jumped straight to the last block
    assert postings.advance(docs[-1] + 1) == END
    assert postings.advance(10**6) == END


def test_short_list_advance_past_the_end(big):
    segment, expected = big
    postings = cursor(segment, "rare")
    assert postings.advance(971) == END
    postings = cursor(segment, "rare")
    assert postings.advance(1) == 97


def test_dictionary_lookup_finds_every_term_and_only_those(big):
    segment, _ = big
    keys = [key for key, _ in segment.iter_terms()]
    assert keys == sorted(keys) and len(keys) == segment.num_terms > 300
    for key in keys[::7]:
        assert segment.lookup(key) is not None
    for missing in (b"text\0", b"text\0w", b"text\0zzz", b"a", b"zzzz\0x", b"text\0common\0"):
        assert segment.lookup(missing) is None


def test_prefix_iteration_crosses_dictionary_blocks(big):
    segment, _ = big
    found = [key for key, _ in segment.iter_terms(b"text\0w1")]
    expected = [key for key, _ in segment.iter_terms() if key.startswith(b"text\0w1")]
    assert found == expected and len(found) > 64
    assert list(segment.iter_terms(b"text\0nothing")) == []
    with faults.planted("prefix_first_block"):
        assert len(list(segment.iter_terms(b"text\0w1"))) < len(expected)


def test_property_impact_frontier_gives_the_exact_best_score():
    rng = random.Random(21)
    for _ in range(300):
        n = rng.randint(1, 60)
        docs = list(range(n))
        tfs = [rng.randint(1, 9) for _ in docs]
        lens = array("I", [tf + rng.randint(0, 40) for tf in tfs])
        frontier = impact_frontier(docs, tfs, lens)
        k1, b, avgdl = rng.uniform(0, 3), rng.random(), rng.uniform(1, 50)

        def score(tf, dl, k1=k1, b=b, avgdl=avgdl):
            return tf / (tf + k1 * (1 - b + b * dl / avgdl))

        best = max(score(tf, lens[doc]) for doc, tf in zip(docs, tfs, strict=True))
        bound = max(score(frontier[i], frontier[i + 1]) for i in range(0, len(frontier), 2))
        assert bound == pytest.approx(best, rel=1e-12)
        assert len(frontier) // 2 <= len(set(tfs))


def test_stored_documents_and_ids_round_trip(make_index):
    docs = [(f"id-é-{i}", {"text": f"body {i} \U0001f30d", "title": "t" * i}) for i in range(300)]
    with IndexReader(make_index(docs)) as reader:
        segment = reader.segments[0]
        for i in (0, 1, 150, 299):
            assert segment.document(i) == docs[i]
            assert segment.doc_id(i) == docs[i][0]
        with pytest.raises(IndexError):
            segment.document(300)


def _segment_path(index_path):
    return os.path.join(
        index_path, sorted(n for n in os.listdir(index_path) if n.endswith(".seg"))[0]
    )


def test_verify_finds_a_flipped_bit_in_every_section(make_index):
    path = _segment_path(make_index())
    with open(path, "rb") as handle:
        original = handle.read()
    reader = SegmentReader(path)
    sections = dict(reader.sections)
    assert reader.verify() == []
    reader.close()
    for name, (offset, length, _) in sections.items():
        damaged = bytearray(original)
        damaged[offset + length // 2] ^= 0x10
        with open(path, "wb") as handle:
            handle.write(damaged)
        try:
            reader = SegmentReader(path)
        except IndexCorruptError:
            continue  # damage that already stops the file from opening is detected too
        problems = reader.verify()
        reader.close()
        assert len(problems) == 1 and f"'{name}'" in problems[0]


@pytest.mark.parametrize("damage", ["truncate", "magic", "footer", "empty", "garbage"])
def test_damaged_segment_files_are_rejected_with_a_clear_error(make_index, damage):
    path = _segment_path(make_index())
    with open(path, "rb") as handle:
        data = bytearray(handle.read())
    if damage == "truncate":
        data = data[: len(data) // 2]
    elif damage == "magic":
        data[0] ^= 0xFF
    elif damage == "footer":
        data[-30] ^= 0x01
    elif damage == "empty":
        data = bytearray()
    else:
        data = bytearray(os.urandom(500))
    with open(path, "wb") as handle:
        handle.write(data)
    with pytest.raises(IndexCorruptError) as error:
        SegmentReader(path)
    assert "\n" not in str(error.value)


def test_missing_segment_file(tmp_path):
    with pytest.raises(IndexCorruptError):
        SegmentReader(str(tmp_path / "seg_000001.seg"))


def test_delete_file_round_trip_and_damage(tmp_path):
    path = str(tmp_path / "x.del")
    for docs in ([], [0], [5, 6, 700, 70000]):
        write_deletes(path, docs)
        assert read_deletes(path) == docs
    with open(path, "rb") as handle:
        data = bytearray(handle.read())
    data[6] ^= 0x04
    with open(path, "wb") as handle:
        handle.write(data)
    with pytest.raises(IndexCorruptError):
        read_deletes(path)
    with pytest.raises(IndexCorruptError):
        read_deletes(str(tmp_path / "missing.del"))
