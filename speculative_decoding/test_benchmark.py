import pytest

from benchmark import first_difference, speedup_from_run_costs
from decoding import expected_speedup


def test_equals_the_papers_formula_when_checking_guesses_is_free():
    # The paper assumes a run costs the same for 1 token as for gamma + 1.
    predicted = speedup_from_run_costs(alpha=0.8, gamma=5, draft_ms=2, plain_ms=100, check_ms=100)
    assert predicted == pytest.approx(expected_speedup(0.8, 5, c=0.02))


def test_slower_checking_lowers_the_prediction():
    predicted = speedup_from_run_costs(alpha=1.0, gamma=1, draft_ms=0, plain_ms=10, check_ms=20)
    assert predicted == pytest.approx(1.0)  # 2 tokens, but the run costs twice as much


def test_first_difference():
    assert first_difference([1, 2, 3], [1, 2, 3]) is None
    assert first_difference([1, 2, 3], [1, 9, 3]) == 1
