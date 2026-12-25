import pytest

from findex import faults
from findex.difftest import compare_with_reference, run, run_seed
from findex.search import Hit


def test_engine_agrees_with_the_reference_on_random_indexes():
    reports = run(30)
    assert [(r.seed, r.failures) for r in reports if r.failures] == []
    assert sum(r.queries for r in reports) > 3000
    assert sum(r.comparisons for r in reports) > 8000


def test_runs_are_reproducible():
    first, second = run_seed(5), run_seed(5)
    assert (first.queries, first.comparisons, first.docs) == (
        second.queries,
        second.comparisons,
        second.docs,
    )


@pytest.mark.parametrize("bug", sorted(faults.KNOWN))
def test_every_planted_bug_is_caught(bug):
    for seed in range(40):
        report = run_seed(seed, bug=bug, queries=30)
        if report.failures:
            break
    else:
        pytest.fail(f"planted bug {bug!r} survived 40 seeds")
    assert faults.ACTIVE == set()
    assert "\n" not in report.failures[0]


def test_unknown_planted_bug_name():
    with pytest.raises(ValueError), faults.planted("no_such_bug"):
        pass


def test_two_processes_give_the_same_totals():
    single = run(4, start=100)
    double = run(4, start=100, workers=2)
    assert [(r.seed, r.queries, r.comparisons) for r in single] == [
        (r.seed, r.queries, r.comparisons) for r in double
    ]


FULL = [(3, 5.0), (1, 4.0), (7, 4.0), (2, 1.0)]


def hits(*pairs):
    return [Hit(doc, score, f"d{doc}") for doc, score in pairs]


def test_comparator_accepts_a_correct_answer():
    assert compare_with_reference(hits((3, 5.0), (1, 4.0)), 4, FULL, 2) is None
    assert compare_with_reference(hits(*FULL), 4, FULL, 10) is None
    assert compare_with_reference([], 0, [], 5) is None
    assert compare_with_reference(hits((3, 5.0 + 1e-12)), None, FULL, 1) is None


@pytest.mark.parametrize(
    ("answer", "total", "k", "expected"),
    [
        (hits((3, 5.0)), 3, 1, "reports 3 matches"),
        (hits((3, 5.0)), 4, 2, "returned 1 hits"),
        (hits((3, 5.0), (9, 4.0)), 4, 2, "does not match"),
        (hits((3, 5.0), (1, 4.5)), 4, 2, "scores 4.5"),
        (hits((1, 4.0), (3, 5.0)), 4, 2, "rank 1"),
        (hits((3, 5.0), (2, 1.0)), 4, 2, "rank 2"),
        (hits((3, 5.0), (7, 4.0), (1, 4.0)), 4, 3, "out of order"),
    ],
)
def test_comparator_rejects_wrong_answers(answer, total, k, expected):
    assert expected in compare_with_reference(answer, total, FULL, k)
