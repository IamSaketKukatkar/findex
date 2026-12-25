import os

import pytest

from findex.stemmer import stem

SAMPLE = os.path.join(os.path.dirname(__file__), "data", "porter_sample.tsv")

# Examples printed in the paper itself, step by step.
PAPER = [
    ("caresses", "caress"),
    ("ponies", "poni"),
    ("ties", "ti"),
    ("caress", "caress"),
    ("cats", "cat"),
    ("feed", "feed"),
    ("agreed", "agre"),
    ("plastered", "plaster"),
    ("bled", "bled"),
    ("motoring", "motor"),
    ("sing", "sing"),
    ("conflated", "conflat"),
    ("troubled", "troubl"),
    ("sized", "size"),
    ("hopping", "hop"),
    ("tanned", "tan"),
    ("falling", "fall"),
    ("hissing", "hiss"),
    ("fizzed", "fizz"),
    ("failing", "fail"),
    ("filing", "file"),
    ("happy", "happi"),
    ("sky", "sky"),
    ("relational", "relat"),
    ("conditional", "condit"),
    ("rational", "ration"),
    ("digitizer", "digit"),
    ("vietnamization", "vietnam"),
    ("hopefulness", "hope"),
    ("formaliti", "formal"),
    ("triplicate", "triplic"),
    ("formative", "form"),
    ("electrical", "electr"),
    ("goodness", "good"),
    ("revival", "reviv"),
    ("allowance", "allow"),
    ("inference", "infer"),
    ("airliner", "airlin"),
    ("adjustable", "adjust"),
    ("defensible", "defens"),
    ("replacement", "replac"),
    ("adjustment", "adjust"),
    ("dependent", "depend"),
    ("adoption", "adopt"),
    ("communism", "commun"),
    ("effective", "effect"),
    ("probate", "probat"),
    ("rate", "rate"),
    ("cease", "ceas"),
    ("controll", "control"),
    ("roll", "roll"),
    ("generalizations", "gener"),
    ("oscillators", "oscil"),
]


def test_matches_porters_own_vocabulary_sample():
    pairs = []
    with open(SAMPLE, encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith("#"):
                word, expected = line.rstrip("\n").split("\t")
                pairs.append((word, expected))
    assert len(pairs) > 2000
    wrong = [(word, expected, stem(word)) for word, expected in pairs if stem(word) != expected]
    assert wrong == []


@pytest.mark.parametrize(("word", "expected"), PAPER)
def test_examples_from_the_paper(word, expected):
    assert stem(word) == expected


@pytest.mark.parametrize("word", ["", "a", "is", "be", "at"])
def test_short_words_are_left_alone(word):
    assert stem(word) == word


def test_words_that_should_meet_do_meet():
    assert (
        len({stem(w) for w in ["connect", "connected", "connecting", "connection", "connections"]})
        == 1
    )
    assert stem("running") == stem("runs") == stem("run")
