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


def test_depreciation_is_faster_for_electric_than_pickup():
    value = finance.retention(np.array(["Pickup", "Electric"]), np.array([3, 3]))
    assert value[0] > value[1]
    assert finance.retention("SUV", 0) == pytest.approx(1.0)
