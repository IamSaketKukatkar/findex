"""Tests for scripts/wiki_to_jsonl.py on a tiny hand-written dump (synthetic test input)."""

import importlib.util
import json
import os

SCRIPT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts", "wiki_to_jsonl.py")
spec = importlib.util.spec_from_file_location("wiki_to_jsonl", SCRIPT)
wiki = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wiki)

DUMP = """<mediawiki>
  <page>
    <title>Moon &amp; Earth</title>
    <ns>0</ns>
    <id>11</id>
    <revision>
      <id>999</id>
      <text bytes="1" xml:space="preserve">{{Infobox|a={{nested}}}}The '''Moon''' orbits [[Earth|the Earth]].&lt;ref&gt;A book&lt;/ref&gt;
== History ==
* It is [[old]]. [[File:Moon.jpg|thumb|A [[photo]]]] See [https://example.org the site].
[[Category:Moons]]</text>
    </revision>
  </page>
  <page>
    <title>Luna</title>
    <ns>0</ns>
    <id>12</id>
    <redirect title="Moon" />
    <revision><text bytes="1" xml:space="preserve">#REDIRECT [[Moon]]</text></revision>
  </page>
  <page>
    <title>Talk:Moon</title>
    <ns>1</ns>
    <id>13</id>
    <revision>
      <text bytes="1" xml:space="preserve">chatter</text>
    </revision>
  </page>
  <page>
    <title>Empty</title>
    <ns>0</ns>
    <id>14</id>
    <revision>
      <text bytes="0" xml:space="preserve" />
    </revision>
  </page>
  <page>
    <title>One line</title>
    <ns>0</ns>
    <id>15</id>
    <revision>
      <text bytes="1" xml:space="preserve">Short &amp;amp; sweet.</text>
    </revision>
  </page>
</mediawiki>
"""


def test_articles_keeps_only_real_articles():
    found = list(wiki.articles(DUMP.splitlines(keepends=True)))
    assert [(page_id, title) for page_id, title, _ in found] == [
        ("11", "Moon & Earth"),
        ("15", "One line"),
    ]
    assert found[0][2].startswith("{{Infobox") and "<ref>" in found[0][2]


def test_clean_strips_markup():
    markup = next(wiki.articles(DUMP.splitlines(keepends=True)))[2]
    text = wiki.clean(markup)
    assert text.startswith("The Moon orbits the Earth.")
    assert "History" in text and "It is old." in text and "See the site." in text
    for junk in ("{{", "[[", "File:", "Category", "A book", "'''", "==", "photo"):
        assert junk not in text
    assert wiki.clean("Short &amp; sweet.") == "Short & sweet."
    assert wiki.clean("") == ""
    assert wiki.clean("{{" * 5000 + "x") is not None  # hostile nesting stays fast


def test_command_line(tmp_path, capsys):
    dump = tmp_path / "dump.xml"
    dump.write_text(DUMP, encoding="utf-8")
    out = tmp_path / "out.jsonl"
    assert wiki.main([str(dump), str(out)]) == 0
    records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in records] == ["11", "15"]
    assert records[1] == {"id": "15", "title": "One line", "text": "Short & sweet."}
    assert wiki.main([str(dump), str(out), "--limit", "1"]) == 0
    assert len(out.read_text(encoding="utf-8").splitlines()) == 1
    assert wiki.main([str(tmp_path / "missing.xml"), str(out)]) == 2
    assert "cannot read" in capsys.readouterr().err
