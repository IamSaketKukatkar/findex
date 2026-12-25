import io
import json
import os
import subprocess
import sys

import pytest

from findex import __version__
from findex.cli import main


def run(capsys, *argv):
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.fixture
def folder(tmp_path):
    root = tmp_path / "notes"
    (root / "sub").mkdir(parents=True)
    (root / ".hidden").mkdir()
    (root / "fox.txt").write_text("The quick brown fox jumps over the lazy dog.", encoding="utf-8")
    (root / "windows.txt").write_bytes(b"first line\r\nsecond line about dogs\r\n")
    (root / "sub" / "unicode.md").write_text("Naïve café in 東京 \U0001f30d", encoding="utf-8")
    (root / "empty.txt").write_text("", encoding="utf-8")
    (root / "binary.txt").write_bytes(b"\x00\x01\x02 dog")
    (root / "latin1.txt").write_bytes(b"caf\xe9 dog")
    (root / "image.png").write_bytes(b"dog dog dog")
    (root / ".hidden" / "secret.txt").write_text("dog", encoding="utf-8")
    (root / "huge.txt").write_text("dog " * 5000, encoding="utf-8")
    return root


@pytest.fixture
def index(tmp_path, folder, capsys):
    path = str(tmp_path / "idx")
    assert main(["index", path, str(folder), "--max-file-bytes", "10000"]) == 0
    capsys.readouterr()
    return path


def test_version_and_help(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out.strip() == f"findex {__version__}"
    code, _, err = run(capsys)
    assert code == 2 and "choose a command" in err


def test_python_dash_m_works():
    done = subprocess.run(
        [sys.executable, "-m", "findex", "--version"], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0 and done.stdout.strip() == f"findex {__version__}"


def test_index_a_folder(tmp_path, folder, capsys):
    path = str(tmp_path / "idx")
    code, out, err = run(capsys, "index", path, str(folder), "--max-file-bytes", "10000")
    assert code == 0
    assert "indexed 4 documents" in out
    assert "skipped binary.txt: looks like a binary file" in err
    assert "skipped latin1.txt: not UTF-8 text" in err
    assert "skipped huge.txt: larger than 10000 bytes" in err
    assert "secret" not in err and "image.png" not in err
    code, out, _ = run(capsys, "search", path, "dogs", "--json")
    assert code == 0
    assert sorted(hit["id"] for hit in json.loads(out)["hits"]) == ["fox.txt", "windows.txt"]
    code, out, _ = run(capsys, "search", path, "path:unicode", "--no-snippets")
    assert code == 0 and "sub/unicode.md" in out  # forward slashes on every system


@pytest.mark.skipif(
    sys.platform == "win32", reason="creating symlinks needs special rights on Windows"
)
def test_symlinks_are_not_followed(tmp_path, folder, capsys):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "private.txt").write_text("zebra", encoding="utf-8")
    os.symlink(outside, folder / "linkdir")
    os.symlink(outside / "private.txt", folder / "link.txt")
    path = str(tmp_path / "idx")
    assert main(["index", path, str(folder)]) == 0
    capsys.readouterr()
    code, out, _ = run(capsys, "search", path, "zebra")
    assert code == 1 and "no results" in out


@pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs POSIX file permissions and a non-root user",
)
def test_unreadable_file_is_skipped_with_a_note(tmp_path, folder, capsys):
    locked = folder / "locked.txt"
    locked.write_text("dog", encoding="utf-8")
    locked.chmod(0)
    try:
        code, out, err = run(capsys, "index", str(tmp_path / "idx"), str(folder))
    finally:
        locked.chmod(0o600)
    assert code == 0 and "skipped locked.txt: Permission denied" in err and "Traceback" not in err


def test_index_jsonl_and_field_selection(tmp_path, capsys):
    source = tmp_path / "docs.jsonl"
    lines = [
        {
            "id": "a",
            "title": "Apple pie",
            "text": "Bake the apples.",
            "year": 2020,
            "tags": ["dessert", "fruit"],
        },
        {"id": 7, "title": "Seven", "text": "A number.", "meta": {"x": 1}, "bad name": "ignored"},
        {"_id": "c", "title": "Cherry", "text": "Red fruit."},
    ]
    source.write_text(
        "\r\n".join(json.dumps(line) for line in lines) + "\r\n\r\n", encoding="utf-8"
    )
    path = str(tmp_path / "idx")
    code, out, _ = run(capsys, "index", path, str(source), "--json")
    assert code == 0 and json.loads(out)["added"] == 3
    code, out, _ = run(capsys, "search", path, "tags:fruit OR year:2020 OR seven", "--json")
    assert sorted(hit["id"] for hit in json.loads(out)["hits"]) == ["7", "a"]
    code, out, _ = run(capsys, "stats", path, "--json")
    assert sorted(json.loads(out)["fields"]) == ["tags", "text", "title", "year"]
    only = str(tmp_path / "only")
    assert main(["index", only, str(source), "--fields", "title", "--id-field", "title"]) == 0
    capsys.readouterr()
    code, out, _ = run(capsys, "search", only, "cherry", "--json")
    assert [hit["id"] for hit in json.loads(out)["hits"]] == ["Cherry"]
    code, out, _ = run(capsys, "search", only, "fruit")
    assert code == 1


def test_index_from_standard_input(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO('{"id": "x", "text": "piped in"}\n'))
    path = str(tmp_path / "idx")
    assert main(["index", path, "-"]) == 0
    capsys.readouterr()
    code, out, _ = run(capsys, "search", path, "piped")
    assert code == 0 and " x" in out


def test_malformed_jsonl_stops_with_one_line_or_is_skipped(tmp_path, capsys):
    source = tmp_path / "docs.jsonl"
    source.write_text('{"id": "a", "text": "good"}\n{broken\n[1]\n{"id": "b"}\n', encoding="utf-8")
    code, out, err = run(capsys, "index", str(tmp_path / "one"), str(source))
    assert code == 2 and "line 2 is not valid JSON" in err and err.count("\n") == 1
    code, out, err = run(capsys, "index", str(tmp_path / "two"), str(source), "--skip-bad")
    assert code == 0 and "indexed 1 documents" in out
    assert "line 3 is not a JSON object" in err and "line 4 has no text fields" in err


def test_index_errors(tmp_path, capsys, index):
    code, _, err = run(capsys, "index", str(tmp_path / "x"), str(tmp_path / "missing.jsonl"))
    assert code == 2 and "cannot read" in err and "Traceback" not in err
    code, _, err = run(capsys, "index", index, str(tmp_path), "--no-stem")
    assert code == 2 and "only apply when creating" in err
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    code, _, err = run(capsys, "index", str(blocker), str(tmp_path))
    assert code == 2 and err.count("\n") == 1


@pytest.mark.parametrize(
    "argv",
    [
        ["search", "IDX", "dog", "-k", "0"],
        ["search", "IDX", "dog", "-k", "many"],
        ["search", "IDX", "dog", "--k1", "-1"],
        ["search", "IDX", "dog", "--b", "2"],
        ["search", "IDX", "dog", "--boost", "title"],
        ["search", "IDX", "dog", "--boost", "title=0"],
        ["search", "IDX", "dog", "--mode", "quantum"],
        ["search", "IDX", "dog", "--width", "-3"],
        ["search", "IDX"],
        ["index", "IDX", "SRC", "--merge-factor", "1"],
        ["index", "IDX", "SRC", "--buffer-tokens", "0"],
        ["index", "IDX", "SRC", "--max-file-bytes", "-1"],
        ["index", "IDX", "SRC", "--fields", "bad name"],
        ["suggest", "IDX", "word", "-n", "0"],
        ["suggest", "IDX", "word", "--max-distance", "-1"],
        ["bench", "IDX", "Q", "--repeats", "0"],
        ["difftest", "--seeds", "0"],
        ["difftest", "--bug", "nonsense"],
        ["frobnicate"],
    ],
)
def test_invalid_arguments_exit_2(argv, capsys):
    with pytest.raises(SystemExit) as stop:
        main(argv)
    assert stop.value.code == 2
    assert "Traceback" not in capsys.readouterr().err


def test_search_output_and_exit_codes(index, capsys):
    code, out, _ = run(capsys, "search", index, "lazy", "dog")
    assert code == 0
    assert (
        " 1. " in out and "fox.txt" in out and "**lazy** **dog**" in out and "mode maxscore" in out
    )
    code, out, _ = run(capsys, "search", index, "zebra")
    assert code == 1 and "no results" in out
    code, out, _ = run(capsys, "search", index, "the of")
    assert code == 1 and "nothing to search for" in out
    code, out, _ = run(capsys, "search", index, '"second line" AND dogs', "-k", "1")
    assert code == 0 and "windows.txt" in out and "1 matching documents" in out
    code, out, _ = run(capsys, "search", index, "lazy AND (dog", "--plain")
    assert code == 0
    code, out, _ = run(capsys, "search", index, "quick dogs", "--and", "--mode", "tree", "--json")
    assert [hit["id"] for hit in json.loads(out)["hits"]] == ["fox.txt"]
    code, out, _ = run(capsys, "search", index, "東京", "--fields", "text", "--boost", "text=3")
    assert code == 0 and "sub/unicode.md" in out


def test_search_errors_are_one_line(index, tmp_path, capsys):
    for argv in (
        ["search", index, "(dog"],
        ["search", index, "dog", "--fields", "nosuch"],
        ["search", index, "dog", "--boost", "nosuch=2"],
        ["search", index, "dog AND fox", "--mode", "maxscore"],
        ["search", str(tmp_path / "missing"), "dog"],
        ["search", str(tmp_path), "dog"],
        ["stats", str(tmp_path / "missing")],
        ["delete", str(tmp_path / "missing"), "x"],
        ["merge", str(tmp_path / "missing")],
        ["bench", index, str(tmp_path / "missing.txt")],
        ["eval", str(tmp_path / "missing")],
        ["suggest", index, "dog", "--max-distance", "9"],
    ):
        code, out, err = run(capsys, *argv)
        assert code == 2, argv
        assert err.startswith("findex: ") and err.count("\n") == 1 and "Traceback" not in err
    assert not (tmp_path / "missing").exists()


def test_did_you_mean_and_suggest(index, capsys):
    code, out, _ = run(capsys, "search", index, "lasy dog")
    assert code == 0 and "did you mean: lazy dog" in out
    code, out, _ = run(capsys, "suggest", index, "qick", "--json")
    assert code == 0 and json.loads(out)[0] == {"word": "quick", "distance": 1, "docs": 1}
    code, out, _ = run(capsys, "suggest", index, "zzzzzzzz")
    assert code == 1 and "no suggestions" in out


def test_delete_merge_stats_verify(index, capsys):
    code, out, _ = run(capsys, "delete", index, "fox.txt", "no-such-file")
    assert code == 0 and "deleted 1 document(s)" in out
    code, out, _ = run(capsys, "delete", index, "fox.txt")
    assert code == 1
    code, out, _ = run(capsys, "stats", index)
    assert code == 0 and "3 live, 1 deleted" in out and "bytes by part" in out
    code, out, _ = run(capsys, "merge", index)
    assert code == 0 and "merged 1 segment(s) into 1" in out
    code, out, _ = run(capsys, "stats", index, "--json")
    stats = json.loads(out)
    assert stats["docs"] == 3 and stats["deleted"] == 0 and stats["analyzer"]["stem"] is True
    code, out, _ = run(capsys, "verify", index)
    assert code == 0 and "OK: every checksum matches" in out


def test_verify_reports_corruption_with_exit_1(index, capsys):
    name = next(n for n in os.listdir(index) if n.endswith(".seg"))
    path = os.path.join(index, name)
    with open(path, "r+b") as handle:
        handle.seek(40)
        byte = handle.read(1)
        handle.seek(40)
        handle.write(bytes([byte[0] ^ 0xFF]))
    code, out, _ = run(capsys, "verify", index)
    assert code == 1 and "fails its checksum" in out and "CORRUPT" in out
    with open(path, "wb") as handle:
        handle.write(b"not a segment at all")
    code, out, err = run(capsys, "search", index, "dog")
    assert code == 1 and err.startswith("findex: ") and err.count("\n") == 1


def test_a_second_writer_gets_a_clear_message(index, capsys):
    with open(os.path.join(index, "write.lock"), "w", encoding="utf-8"):
        pass
    code, _, err = run(capsys, "delete", index, "fox.txt")
    assert code == 2 and "locked by another writer" in err


def test_eval_and_bench_commands(tmp_path, capsys):
    folder = tmp_path / "toy"
    (folder / "qrels").mkdir(parents=True)
    with open(folder / "corpus.jsonl", "w", encoding="utf-8") as handle:
        for i in range(30):
            topic = ["volcano", "glacier", "orchid"][i % 3]
            handle.write(
                json.dumps({"_id": f"d{i}", "title": topic, "text": f"{topic} note {i}"}) + "\n"
            )
    with open(folder / "queries.jsonl", "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"_id": "q1", "text": "volcano?"}) + "\n")
    with open(folder / "qrels" / "test.tsv", "w", encoding="utf-8") as handle:
        handle.write(
            "query-id\tcorpus-id\tscore\n" + "".join(f"q1\td{i}\t1\n" for i in range(0, 30, 3))
        )
    code, out, _ = run(capsys, "eval", str(folder), "--check")
    assert code == 0 and "nDCG@10      1.0000" in out and "0 mismatches" in out
    code, out, _ = run(
        capsys, "eval", str(folder), "--layout", "fields", "--boost", "title=2", "--json"
    )
    result = json.loads(out)
    assert code == 0 and result["ndcg@10"] == pytest.approx(1.0) and result["layout"] == "fields"
    index = str(folder / "findex-flat")
    code, out, _ = run(capsys, "bench", index, str(folder / "queries.jsonl"), "--repeats", "1")
    assert code == 0 and "queries where the two modes disagree: 0" in out
    queries = tmp_path / "q.txt"
    queries.write_text("volcano note\n\nglacier\n", encoding="utf-8")
    code, out, _ = run(capsys, "bench", index, str(queries), "--json", "--limit", "1")
    assert code == 0 and json.loads(out)["queries"] == 1
    queries.write_text("\n\n", encoding="utf-8")
    code, _, err = run(capsys, "bench", index, str(queries))
    assert code == 2 and "contains no queries" in err


def test_difftest_command(capsys):
    code, out, _ = run(capsys, "difftest", "--seeds", "3", "--queries", "10")
    assert code == 0 and "OK: 0 mismatches" in out
    code, out, _ = run(
        capsys, "difftest", "--seeds", "3", "--queries", "10", "--bug", "tie_break", "--json"
    )
    report = json.loads(out)
    assert code == 1 and report["failed_seeds"] >= 1 and report["bug"] == "tie_break"


def test_ctrl_c_exits_130(index, capsys, monkeypatch):
    import findex.cli as cli

    def interrupted(args):
        raise KeyboardInterrupt

    monkeypatch.setitem(cli.COMMANDS, "stats", interrupted)
    code, _, err = run(capsys, "stats", index)
    assert code == 130 and "interrupted" in err
