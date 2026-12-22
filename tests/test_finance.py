import numpy as np
import pytest

from src import finance


def test_monthly_payment_matches_textbook_value():
    # $30,000 at 6% for 60 months
    assert finance.monthly_payment(30_000, 0.06, 60) == pytest.approx(579.98, abs=0.01)


def test_zero_percent_loan_is_straight_line():
    assert finance.monthly_payment(36_000, 0.0, 60) == pytest.approx(600)
    assert finance.remaining_balance(36_000, 0.0, 60, 30) == pytest.approx(18_000)


@pytest.mark.parametrize("apr", [0.0, 0.049, 0.21])
def test_balance_starts_at_principal_and_ends_at_zero(apr):
    assert finance.remaining_balance(25_000, apr, 72, 0) == pytest.approx(25_000)
    assert finance.remaining_balance(25_000, apr, 72, 72) == pytest.approx(0, abs=1e-6)
    # paying past the end of the term changes nothing
    assert finance.remaining_balance(25_000, apr, 72, 90) == pytest.approx(0, abs=1e-6)


def test_balance_falls_every_month():
    balances = finance.remaining_balance(25_000, 0.09, 60, np.arange(61))
    assert (np.diff(balances) < 0).all()


def test_depreciation_slows_down_with_age():
    """An SUV loses 20.8% in its first year, 10.4% a year after that, and 6.24% a year
    once it is seven years old."""
    kept = finance.retention("SUV", np.array([0, 1, 2, 7, 8]))
    assert kept[0] == 1
    assert kept[1] == pytest.approx(1 - 0.208)
    assert kept[2] / kept[1] == pytest.approx(1 - 0.104)
    assert kept[3] == pytest.approx(kept[1] * (1 - 0.104) ** 6)
    assert kept[4] / kept[3] == pytest.approx(1 - 0.0624)


def test_projected_value_continues_from_the_price_paid():
    """A one-year-old SUV bought for $30,000 loses 10.4% over the next year, and prices
    rise 3%."""
    assert finance.projected_value(30_000, "SUV", 1, 0) == pytest.approx(30_000)
    assert finance.projected_value(30_000, "SUV", 1, 12) == pytest.approx(26_880 * 1.03)
