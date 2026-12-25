import pytest

from findex.analysis import Analyzer
from findex.highlight import find_matches, snippet

A = Analyzer()


def test_marks_every_form_of_a_stemmed_word():
    text = "She runs daily. Running helps; a runner ran."
    assert snippet(text, A, {"run"}) == "She **runs** daily. **Running** helps; a runner ran."
    assert [text[s:e] for s, e, _ in find_matches(text, A, {"run"})] == ["runs", "Running"]


def test_long_text_is_cut_around_the_matches():
    text = "filler " * 200 + "the quick brown fox" + " padding" * 200
    got = snippet(text, A, {"quick", "fox"}, width=60)
    assert got.startswith("... ") and got.endswith(" ...")
    assert "**quick** brown **fox**" in got
    assert len(got) < 120


def test_window_prefers_more_different_query_words():
    text = "apple " * 5 + "x " * 100 + "apple pie" + " y" * 100
    got = snippet(text, A, {"appl", "pie"}, width=40)
    assert "**apple** **pie**" in got


def test_no_match_returns_the_start_of_the_text():
    assert snippet("one two three", A, {"zebra"}) == "one two three"
    assert snippet("word " * 100, A, {"zebra"}, width=30).endswith(" ...")
    assert snippet("", A, {"x"}) == ""


def test_prefix_matches_are_marked():
    assert snippet("Informal information", A, set(), {"infor"}) == "**Informal** **information**"


def test_html_output_is_escaped():
    text = '<script>alert("fox")</script> & the fox'
    got = snippet(text, A, {"fox"}, pre="<mark>", post="</mark>", escape_html=True)
    assert "<script>" not in got and "&lt;script&gt;" in got and "&amp;" in got
    assert got.count("<mark>fox</mark>") == 2


def test_unicode_text_and_newlines():
    text = "Naïve café in\r\n東京 \U0001f30d"
    assert snippet(text, A, {"café", "東京"}) == "Naïve **café** in **東京** \U0001f30d"


def test_words_are_not_cut_in_half():
    text = "alphabetical " * 30 + "target " + "omegaword " * 30
    got = snippet(text, A, {"target"}, width=50)
    for word in got.replace("**", "").replace("...", "").split():
        assert word in ("alphabetical", "target", "omegaword")


def test_width_validation():
    with pytest.raises(ValueError):
        snippet("text", A, {"text"}, width=5)
