import json
import os

import pytest

from findex.analysis import Analyzer
from findex.index import IndexError_, IndexLockedError, IndexReader, IndexWriter
from findex.search import Searcher
from findex.segment import IndexCorruptError
from tests.conftest import DOCS


def ids(path, query, **options):
    with IndexReader(path) as reader:
        return [hit.id for hit in Searcher(reader).search(query, 100, **options).hits]


def test_reader_statistics(make_index):
    with IndexReader(make_index()) as reader:
        assert reader.num_docs == reader.max_doc == len(DOCS)
        assert reader.fields == ["text", "title"]
        assert reader.field_docs == {"text": 6, "title": 6}
        assert reader.doc_freq("text", "dog") == 2
        assert reader.doc_freq("text", "nothing") == 0
        assert reader.document(0) == DOCS[0]
        assert reader.doc_id(5) == "art2"
        with pytest.raises(IndexError):
            reader.document(6)


def test_nothing_is_visible_before_commit(tmp_path):
    path = str(tmp_path / "i")
    writer = IndexWriter(path)
    writer.add("a", {"text": "hello"})
    with IndexReader(path) as reader:
        assert reader.num_docs == 0
    writer.commit()
    with IndexReader(path) as reader:
        assert reader.num_docs == 1
    writer.close()


def test_adding_an_existing_id_replaces_the_document(make_index):
    path = make_index()
    with IndexWriter(path) as writer:
        writer.add("fox", {"text": "a completely different animal: wolf"})
    assert ids(path, "wolf") == ["fox"]
    assert "fox" not in ids(path, "quick")
    with IndexReader(path) as reader:
        assert reader.num_docs == len(DOCS) and reader.num_deleted == 1


def test_replacing_inside_the_buffer(tmp_path):
    path = str(tmp_path / "i")
    with IndexWriter(path) as writer:
        writer.add("a", {"text": "first version"})
        writer.add("a", {"text": "second version"})
    assert ids(path, "first") == [] and ids(path, "second") == ["a"]


def test_delete(make_index):
    path = make_index(commit_every=2, auto_merge=False)
    with IndexWriter(path, auto_merge=False) as writer:
        assert writer.delete("dog") == 1
        assert writer.delete("dog") == 0
        assert writer.delete("no-such-id") == 0
    assert ids(path, "dog") == ["fox"]
    with IndexReader(path) as reader:
        assert (reader.num_docs, reader.num_deleted, reader.max_doc) == (5, 1, 6)
    # A second generation of the delete file replaces the first.
    with IndexWriter(path, auto_merge=False) as writer:
        assert writer.delete("fox") == 1
    assert ids(path, "dog") == []
    assert sum(name.endswith(".del") for name in os.listdir(path)) == 1


def test_merge_drops_deleted_documents_and_keeps_answers(make_index):
    path = make_index(commit_every=1, auto_merge=False)
    before = ids(path, "state OR art OR dog OR running")
    with IndexWriter(path, auto_merge=False) as writer:
        assert len(writer.segment_names()) == 6
        writer.delete("run")
        writer.force_merge()
        assert len(writer.segment_names()) == 1
    with IndexReader(path) as reader:
        assert (reader.num_docs, reader.num_deleted, len(reader.segments)) == (5, 0, 1)
        assert reader.verify() == []
    assert set(ids(path, "state OR art OR dog OR running")) == set(before) - {"run"}
    assert [n for n in os.listdir(path) if n.endswith((".seg", ".del"))] == ["seg_000007.seg"]


def test_scores_are_identical_before_and_after_merging(make_index):
    path = make_index(commit_every=1, auto_merge=False)
    queries = [
        "state art",
        "dog fox quick",
        '"state of the art"',
        "ru* OR lazy",
        "title:art^2 text:state",
    ]

    def run():
        with IndexReader(path) as reader:
            searcher = Searcher(reader)
            return [[(h.id, h.score) for h in searcher.search(q, 10).hits] for q in queries]

    before = run()
    with IndexWriter(path) as writer:
        writer.force_merge()
    assert run() == before


def test_partial_merge_must_be_adjacent(make_index):
    path = make_index(commit_every=2, auto_merge=False)
    with IndexWriter(path, auto_merge=False) as writer:
        names = writer.segment_names()
        with pytest.raises(ValueError):
            writer.merge([names[0], names[2]])
        with pytest.raises(ValueError):
            writer.merge(["seg_999999"])
        with pytest.raises(ValueError):
            writer.merge([])
        merged = writer.merge(names[1:])
        assert writer.segment_names() == [names[0], merged]
    assert ids(path, "dog") == ["dog", "fox"]


def test_merging_away_every_document_leaves_an_empty_index(make_index):
    path = make_index()
    with IndexWriter(path) as writer:
        for doc_id, _ in DOCS:
            writer.delete(doc_id)
        assert writer.force_merge() is None
    with IndexReader(path) as reader:
        assert reader.num_docs == 0 and reader.segments == []
        assert Searcher(reader).search("dog").hits == []


def test_merge_policy_keeps_the_segment_count_small(tmp_path):
    path = str(tmp_path / "i")
    with IndexWriter(path, merge_factor=3) as writer:
        for i in range(40):
            writer.add(f"d{i}", {"text": f"document number {i} shared"})
            writer.commit()
        assert len(writer.segment_names()) <= 8
    assert len(ids(path, "shared")) == 40
    assert ids(path, "17") == ["d17"]


def test_buffer_limit_writes_segments_automatically(tmp_path):
    path = str(tmp_path / "i")
    with IndexWriter(path, buffer_tokens=10, auto_merge=False) as writer:
        for i in range(10):
            writer.add(f"d{i}", {"text": "one two three four five"})
        assert len(writer.segment_names()) == 5


def test_only_one_writer_at_a_time(tmp_path):
    path = str(tmp_path / "i")
    writer = IndexWriter(path)
    with pytest.raises(IndexLockedError) as error:
        IndexWriter(path)
    assert "write.lock" in str(error.value)
    writer.close()
    writer.close()  # closing twice is fine
    IndexWriter(path).close()


def test_analyzer_settings_are_saved_and_enforced(tmp_path):
    path = str(tmp_path / "i")
    with IndexWriter(path, Analyzer(stem=False)) as writer:
        writer.add("a", {"text": "running"})
    with IndexReader(path) as reader:
        assert reader.analyzer.config() == {"stem": False, "stopwords": True}
    assert ids(path, "running") == ["a"] and ids(path, "run") == []
    with pytest.raises(IndexError_):
        IndexWriter(path, Analyzer(stem=True))
    IndexWriter(path).close()  # the lock was released by the failed open


@pytest.mark.parametrize(
    ("doc_id", "fields"),
    [
        ("", {"text": "x"}),
        (5, {"text": "x"}),
        ("a", {"bad name": "x"}),
        ("a", {"_id": "x"}),
        ("a", {"text": 5}),
    ],
)
def test_invalid_documents_are_rejected(tmp_path, doc_id, fields):
    with IndexWriter(str(tmp_path / "i")) as writer, pytest.raises(ValueError):
        writer.add(doc_id, fields)


def test_documents_without_any_words_are_stored_but_match_nothing(tmp_path):
    path = str(tmp_path / "i")
    with IndexWriter(path) as writer:
        writer.add("empty", {"text": ""})
        writer.add("stops", {"text": "the of and"})
        writer.add("nofields", {})
        writer.add("real", {"text": "something"})
    with IndexReader(path) as reader:
        assert reader.num_docs == 4 and reader.field_docs == {"text": 1}
        assert reader.document(2) == ("nofields", {})
    assert ids(path, "something") == ["real"]
    assert sorted(ids(path, "NOT something")) == ["empty", "nofields", "stops"]


def test_leftover_files_of_a_crashed_commit_are_removed(make_index):
    path = make_index()
    for name in ("seg_000099.seg", "seg_000050.seg.tmp", "seg_000001.7.del"):
        with open(os.path.join(path, name), "wb") as handle:
            handle.write(b"junk")
    with open(os.path.join(path, "notes.txt"), "w", encoding="utf-8") as handle:
        handle.write("mine")
    IndexWriter(path).close()
    assert sorted(os.listdir(path)) == ["manifest.json", "notes.txt", "seg_000001.seg"]


def test_an_open_reader_keeps_working_while_a_writer_merges(make_index):
    path = make_index(commit_every=2, auto_merge=False)
    with IndexReader(path) as reader:
        before = [h.id for h in Searcher(reader).search("dog fox state", 10).hits]
        with IndexWriter(path) as writer:
            writer.add("new", {"text": "dog dog dog"})
            writer.force_merge()
        assert [h.id for h in Searcher(reader).search("dog fox state", 10).hits] == before
    assert "new" in ids(path, "dog")


def test_opening_something_that_is_not_an_index(tmp_path):
    with pytest.raises(IndexError_, match="does not exist"):
        IndexReader(str(tmp_path / "missing"))
    with pytest.raises(IndexError_, match="not a findex index"):
        IndexReader(str(tmp_path))
    (tmp_path / "manifest.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(IndexCorruptError):
        IndexReader(str(tmp_path))
    (tmp_path / "manifest.json").write_text('{"format": 1}', encoding="utf-8")
    with pytest.raises(IndexCorruptError):
        IndexReader(str(tmp_path))
    (tmp_path / "manifest.json").write_text(
        json.dumps({"format": 99, "segments": [], "next_segment": 1, "analyzer": {}}),
        encoding="utf-8",
    )
    with pytest.raises(IndexError_, match="format 99"):
        IndexReader(str(tmp_path))


def test_manifest_naming_a_missing_segment(make_index):
    path = make_index()
    os.remove(os.path.join(path, "seg_000001.seg"))
    with pytest.raises(IndexError_):
        IndexReader(path)


def test_manifest_cannot_point_outside_the_index_folder(make_index):
    path = make_index()
    manifest_path = os.path.join(path, "manifest.json")
    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    manifest["segments"][0]["name"] = "../../etc/passwd"
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle)
    with pytest.raises(IndexCorruptError):
        IndexReader(path)


def test_writer_option_validation(tmp_path):
    with pytest.raises(ValueError):
        IndexWriter(str(tmp_path / "a"), merge_factor=1)
    with pytest.raises(ValueError):
        IndexWriter(str(tmp_path / "b"), buffer_tokens=0)


def test_failed_block_does_not_commit(tmp_path):
    path = str(tmp_path / "i")
    with pytest.raises(RuntimeError), IndexWriter(path) as writer:
        writer.add("a", {"text": "hello"})
        raise RuntimeError("boom")
    with IndexReader(path) as reader:
        assert reader.num_docs == 0
