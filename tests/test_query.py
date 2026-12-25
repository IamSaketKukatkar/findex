import pytest

from findex.analysis import Analyzer
from findex.query import (
    MAX_QUERY_LENGTH,
    And,
    Not,
    Or,
    Phrase,
    Prefix,
    QueryError,
    Term,
    parse,
    parse_plain,
    query_terms,
)

A = Analyzer()


def p(text, fields=("text",), **options):
    options.setdefault("known_fields", ["title", "text"])
    return parse(text, A, list(fields), **options)


def t(term, field="text", boost=1.0):
    return Term(field, term, boost)


def test_single_word_is_analyzed():
    assert p("Running") == t("run")


def test_words_next_to_each_other_are_optional_by_default():
    assert p("apple pie") == Or((t("appl"), t("pie")))
    assert p("apple pie", default_and=True) == And((t("appl"), t("pie")))


def test_operator_precedence_not_then_and_then_or():
    assert p("x1 AND x2 OR x3") == Or((And((t("x1"), t("x2"))), t("x3")))
    assert p("x1 OR x2 AND NOT x3") == Or((t("x1"), And((t("x2"), Not(t("x3"))))))
    assert p("(x1 OR x2) AND x3") == And((Or((t("x1"), t("x2"))), t("x3")))


def test_not_in_a_word_list_removes_from_the_rest():
    expected = And((Or((t("x1"), t("x2"))), Not(t("x3"))))
    assert p("x1 x2 NOT x3") == p("x1 x2 -x3") == p("x1 -x3 x2") == expected
    assert p("x1 -x3") == And((t("x1"), Not(t("x3"))))


def test_only_negative_clauses_mean_everything_else():
    assert p("NOT x1") == p("-x1") == And((Not(t("x1")),))
    assert p("NOT NOT x1") == t("x1")


def test_not_inside_an_explicit_or_stays_a_complement():
    assert p("x1 OR NOT x2") == Or((t("x1"), Not(t("x2"))))


def test_phrases_keep_the_gaps_of_stop_words():
    assert p('"state of the art"') == Phrase("text", ("state", "art"), (0, 3))
    assert p('"the art"') == t("art")
    assert p('"the of"') is None


def test_a_word_the_analyzer_splits_becomes_a_phrase():
    assert p("covid-19") == Phrase("text", ("covid", "19"), (0, 1))


def test_prefix_is_case_folded_but_not_stemmed():
    assert p("Runn*") == Prefix("text", "runn")
    with pytest.raises(QueryError):
        p("a*b*")


def test_fields_boosts_and_groups():
    assert p("title:apple") == t("appl", "title")
    assert p("title:apple^2.5") == t("appl", "title", 2.5)
    assert p('title:"apple pie"^3') == Phrase("title", ("appl", "pie"), (0, 1), 3.0)
    assert p("title:(apple pie)") == Or((t("appl", "title"), t("pie", "title")))
    assert p("title:app*^2") == Prefix("title", "app", 2.0)


def test_unknown_field_prefix_is_ordinary_text():
    assert p("http://example.org") == Phrase("text", ("http", "exampl", "org"), (0, 1, 2))
    assert p("12:30") == Phrase("text", ("12", "30"), (0, 1))


def test_default_fields_and_field_boosts_multiply():
    got = p("apple^3", fields=("title", "text"), field_boosts={"title": 2.0})
    assert got == Or((t("appl", "title", 6.0), t("appl", "text", 3.0)))


def test_stop_words_vanish():
    assert p("the of") is None
    assert p("the apple") == t("appl")
    assert p("apple AND the") == t("appl")
    assert p("") is None and p("   ") is None


def test_lowercase_operators_are_just_words():
    assert p("apple and pie") == Or((t("appl"), t("pie")))


@pytest.mark.parametrize(
    "bad",
    [
        "(apple",
        "apple)",
        "apple AND",
        "OR apple",
        "apple OR OR pie",
        '"unclosed',
        "NOT",
        "apple^0",
        "AND",
        "(apple AND)",
    ],
)
def test_errors_are_one_plain_line(bad):
    with pytest.raises(QueryError) as error:
        p(bad)
    assert "\n" not in str(error.value) and str(error.value)


def test_limits():
    with pytest.raises(QueryError):
        p("x " * MAX_QUERY_LENGTH)
    with pytest.raises(QueryError):
        p("(" * 60 + "x" + ")" * 60)
    with pytest.raises(QueryError):
        p("x", field_boosts={"title": 0})
    assert p("(" * 20 + "x1" + ")" * 20) == t("x1")


def test_plain_parsing_ignores_all_syntax():
    got = parse_plain('What is "A AND B" (title:x)? NOT-thing*', A, ["text"])
    assert got == Or(tuple(t(w) for w in ["what", "b", "titl", "x", "thing"]))
    assert parse_plain("the of", A, ["text"]) is None
    assert parse_plain("dog dog", A, ["text"]) == Or((t("dog"), t("dog")))
    assert parse_plain("dog", A, ["a", "b"], field_boosts={"a": 2.0}) == Or(
        (t("dog", "a", 2.0), t("dog", "b"))
    )


def test_query_terms_for_highlighting_skip_negated_parts():
    terms, prefixes = query_terms(p('apple "big pie" -cake title:tar* NOT (x1 x2)'))
    assert terms == {"text": {"appl", "big", "pie"}}
    assert prefixes == {"title": {"tar"}}
    assert query_terms(None) == ({}, {})


def test_unicode_queries():
    assert p("東京 café") == Or((t("東京"), t("café")))
    assert p("\U0001f30d") is None
