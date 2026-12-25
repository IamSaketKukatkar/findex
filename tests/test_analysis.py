import pytest

from findex.analysis import ENGLISH_STOP_WORDS, MAX_TOKEN_LENGTH, Analyzer, normalize


def terms(text, **options):
    return [term for term, _ in Analyzer(**options).terms(text)]


def test_lowercases_and_stems():
    assert terms("Running RUNS Connected") == ["run", "run", "connect"]


def test_stop_words_are_dropped_but_keep_their_position():
    assert Analyzer().terms("the state of the art") == [("state", 1), ("art", 4)]
    assert len(ENGLISH_STOP_WORDS) == 33


def test_stemming_and_stop_words_can_be_switched_off():
    assert terms("the running dogs", stem=False) == ["running", "dogs"]
    assert terms("the running dogs", stopwords=False) == ["the", "run", "dog"]


def test_punctuation_and_underscores_separate_tokens():
    assert terms("snake_case, e-mail; (x86)!", stem=False) == ["snake", "case", "e", "mail", "x86"]


def test_apostrophes_split_words():
    assert terms("don't", stem=False) == ["don", "t"]


@pytest.mark.parametrize(
    "text", ["", "   ", "\r\n\t", "!!! ... ???", "\U0001f30d\U0001f600", "the of and"]
)
def test_texts_without_words_give_nothing(text):
    assert Analyzer().terms(text) == []
    assert list(Analyzer().tokens(text)) == []


def test_crlf_and_lf_give_the_same_terms():
    assert Analyzer().terms("quick\r\nbrown\r\nfox") == Analyzer().terms("quick\nbrown\nfox")


def test_unicode_case_folding_and_width():
    assert terms("ＡＢＣ ABC abc") == ["abc", "abc", "abc"]
    assert terms("STRASSE straße", stem=False) == ["strasse", "strasse"]


def test_combining_marks_equal_the_single_character():
    assert terms("café") == terms("café") == ["café"]
    assert normalize("É") == "é"


def test_scripts_that_write_vowels_as_marks_stay_whole():
    assert terms("हिन्दी भाषा") == [
        "हिन्दी",
        "भाषा",
    ]


def test_emoji_are_separators_not_terms():
    assert terms("fox\U0001f98adog", stem=False) == ["fox", "dog"]


def test_non_ascii_words_are_not_stemmed():
    assert terms("naïves") == ["naïves"]


def test_overlong_tokens_are_dropped_and_keep_their_position():
    long_word = "x" * (MAX_TOKEN_LENGTH + 1)
    assert Analyzer().terms(f"alpha {long_word} beta") == [("alpha", 0), ("beta", 2)]
    assert terms("y" * MAX_TOKEN_LENGTH, stem=False) == ["y" * MAX_TOKEN_LENGTH]


def test_tokens_report_offsets_into_the_original_text():
    text = "The wörld of Things"
    found = list(Analyzer().tokens(text))
    assert [(term, position) for term, position, _, _ in found] == [("wörld", 1), ("thing", 3)]
    assert [text[start:end] for _, _, start, end in found] == ["wörld", "Things"]


def test_positions_by_term_matches_terms():
    analyzer = Analyzer()
    text = "the dog and the dogs chase a dog"
    by_term, kept, raws = analyzer.positions_by_term(text)
    assert by_term == {"dog": [1, 4, 7], "chase": [5]}
    assert kept == len(analyzer.terms(text)) == 4
    assert raws[0] == "the"


def test_config_round_trip():
    analyzer = Analyzer(stem=False, stopwords=True)
    again = Analyzer.from_config(analyzer.config())
    assert again.config() == {"stem": False, "stopwords": True}
    assert Analyzer.from_config({}).config() == {"stem": True, "stopwords": True}


def test_surface_words_for_suggestions():
    analyzer = Analyzer()
    assert analyzer.surface("Running") == "running"
    assert analyzer.surface("the") == ""
    assert analyzer.surface("x86") == ""
    assert analyzer.surface("ab") == ""


def test_huge_text_is_handled():
    text = "alpha beta gamma " * 200_000
    assert len(Analyzer().terms(text)) == 600_000
