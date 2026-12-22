"""Loss, profit and pricing math on examples small enough to check by hand."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src import config, finance
from src.evaluate import decile_table, fast_auc, population_stability
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET
from src.losses import (expected_loss, fit_loss_model, loss_given_default,
                        loss_on_default, position_at_default)
from src.portfolio import vehicle_risk
from src.pricing import (break_even_apr, charge_break_even, cutoff_curve,
                         realized_economics, return_summary)
from src.utils import bootstrap_interval, margin_of_error


@pytest.fixture
def recoveries():
    return pd.DataFrame({
        "loan_id": ["A", "B", "C"],
        "default_month": [5, 9, 12],
        "balance_at_default": [10_000.0, 10_000.0, 10_000.0],
        "vehicle_value": [10_000.0, 16_000.0, 8_000.0],
        "auction_proceeds": [5_000.0, 12_000.0, 0.0],
        "collection_costs": [900.0, 900.0, 900.0],
    })


def test_loss_after_auction_and_fees(recoveries):
    # B sold for more than the debt and fees: the surplus is the borrower's.
    # C was never recovered, so the lender loses the balance and the fees.
    assert loss_on_default(recoveries).tolist() == [5_900, 0, 10_900]
    assert loss_given_default(recoveries).tolist() == pytest.approx([0.59, 0, 1.09])


def test_loss_model_learns_from_training_vintages_only(recoveries):
    """A and B sold for $17,000 when they were worth $26,000. C is a 2024 loan."""
    loans = pd.DataFrame({"loan_id": ["A", "B", "C"], "vintage": [2022, 2023, 2024]})
    assert fit_loss_model(loans, recoveries) == (7, pytest.approx(17 / 26))


@pytest.fixture
def suv_loan():
    """$24,000 over 48 months at 0%: the payment is $500."""
    return pd.DataFrame({"loan_amount": [24_000.0], "apr": [0.0], "term_months": [48],
                         "market_value": [20_000.0], "vehicle_class": ["SUV"],
                         "vehicle_age_years": [2]})


def test_position_at_default(suv_loan):
    """A default in month 15 comes after 12 payments. A two-year-old SUV loses 10.4% a
    year, less 3% inflation."""
    balance, value = position_at_default(suv_loan, 15)
    assert balance[0] == pytest.approx(18_000)
    assert value[0] == pytest.approx(20_000 * ((1 - 0.104) * 1.03) ** 1.25)


def test_expected_loss_is_pd_times_lgd_times_ead(suv_loan):
    """The auction brings in half of what the car is worth, less the $900 of fees."""
    _, value = position_at_default(suv_loan, 15)
    result = expected_loss(suv_loan, 0.10, (15, 0.5)).iloc[0]
    assert result["ead"] == pytest.approx(18_000)
    assert result["lgd"] == pytest.approx((18_900 - 0.5 * value[0]) / 18_000)
    assert result["expected_loss"] == pytest.approx(0.10 * (18_900 - 0.5 * value[0]))
    # With auction prices 20% lower, the lender gets a fifth less back.
    shocked = expected_loss(suv_loan, 0.10, (15, 0.5), price_shock=0.20).iloc[0]
    assert shocked["lgd"] - result["lgd"] == pytest.approx(0.1 * value[0] / 18_000)
    # Nothing is lost when the car is worth far more than the debt.
    assert expected_loss(suv_loan.assign(market_value=90_000.0), 0.10,
                         (15, 0.5))["expected_loss"][0] == 0


def test_rate_from_tier_ignores_the_vehicle():
    """Half of all prime loans default here, whichever car they paid for."""
    loans = pd.DataFrame({
        "credit_tier": ["Prime"] * 4, "vehicle_class": ["SUV", "SUV", "Sedan", "Sedan"],
        TARGET: [0, 0, 1, 1], "credit_score": 700, "ltv": 1.0, "ltv_at_default": 1.0,
        "lgd": 0.4, "months_underwater": 0})
    risk = vehicle_risk(loans).set_index("vehicle_class")
    assert risk["default_rate"].tolist() == [0, 1]
    assert risk["rate_from_tier"].tolist() == [0.5, 0.5]


def one_loan(apr, lender_apr, paid, dpd):
    """A $12,000, 24-month loan with the given payment history."""
    due = float(finance.monthly_payment(12_000, apr, 24))
    behind = np.array(dpd) // 30
    months = np.arange(1, len(paid) + 1)
    payments = pd.DataFrame({
        "loan_id": "A", "month_on_book": months, "scheduled_payment": due,
        "amount_paid": np.array(paid) * due, "days_past_due": dpd,
        "balance": finance.remaining_balance(12_000, apr, 24, months - behind),
        "paid_off": 0,
    })
    loans = pd.DataFrame({"loan_id": ["A"], "loan_amount": [12_000.0],
                          "apr": [apr], "lender_apr": [lender_apr]})
    return loans, payments


CARRY = config.COST_OF_FUNDS + config.SERVICING_COST
NO_DEFAULTS = pd.DataFrame({"loan_id": pd.Series(dtype=str), **{
    c: pd.Series(dtype=float) for c in
    ("default_month", "balance_at_default", "auction_proceeds", "collection_costs")}})


def test_profit_on_a_loan_that_pays_in_full():
    loans, payments = one_loan(0.08, 0.08, [1] * 24, [0] * 24)
    result = realized_economics(loans, payments, NO_DEFAULTS).loc["A"]
    interest = payments["amount_paid"].sum() - 12_000
    expected = interest - CARRY * result["avg_balance_years"] - config.ORIGINATION_COST
    assert result["profit"] == pytest.approx(expected)
    assert result["net_loss"] == 0


def test_carmaker_subsidy_counts_on_zero_percent_loans():
    loans, payments = one_loan(0.0, 0.06, [1] * 24, [0] * 24)
    result = realized_economics(loans, payments, NO_DEFAULTS).loc["A"]
    expected = (0.06 - CARRY) * result["avg_balance_years"] - config.ORIGINATION_COST
    assert result["profit"] == pytest.approx(expected)


def test_profit_on_a_default():
    # Two payments, then three missed: 90 days past due in month 5.
    loans, payments = one_loan(0.08, 0.08, [1, 1, 0, 0, 0], [0, 0, 30, 60, 90])
    balance = payments["balance"].iloc[-1]
    recovery = pd.DataFrame({
        "loan_id": ["A"], "default_month": [5], "balance_at_default": [balance],
        "auction_proceeds": [6_000.0], "collection_costs": [900.0]})
    result = realized_economics(loans, payments, recovery).loc["A"]
    cash = payments["amount_paid"].sum() + 6_000 - 900 - 12_000
    expected = cash - CARRY * result["avg_balance_years"] - config.ORIGINATION_COST
    assert result["profit"] == pytest.approx(expected)
    assert result["net_loss"] == pytest.approx(balance - 6_000 + 900)


def test_break_even_apr_covers_every_cost():
    loan = pd.DataFrame({"loan_amount": [20_000.0], "apr": [0.07], "term_months": [60],
                         "condition": ["Used"], "pd": [0.0], "expected_loss": [0.0]})
    no_payoffs, payoffs = {"Used": 1.0}, {"Used": 0.8}
    riskless = break_even_apr(loan, no_payoffs)[0]
    assert riskless > CARRY                       # origination cost is included
    # Early payoffs leave less balance to earn that cost back on.
    assert break_even_apr(loan, payoffs)[0] - CARRY == pytest.approx(
        (riskless - CARRY) / 0.8)
    risky = break_even_apr(loan.assign(pd=0.2, expected_loss=1_500.0), no_payoffs)[0]
    assert risky > riskless


class PaymentIsRisk:
    """Stands in for the model: the default probability equals payment-to-income."""

    def predict_proba(self, loans):
        return np.column_stack([1 - loans["pti_ratio"], loans["pti_ratio"]])


def test_charging_the_break_even_apr_raises_the_payment_and_the_risk():
    """A loan of $24,000 over 48 months costs $564 a month at 6% and $609 at 10%. On an
    income of $3,000 the second one is just over the limit of 20%."""
    loan = pd.DataFrame({
        **dict.fromkeys(NUMERIC_FEATURES + CATEGORICAL_FEATURES, 0),
        "loan_amount": [24_000.0], "apr": 0.06, "margin": -0.04, "term_months": 48,
        "monthly_income": 3_000.0, "existing_monthly_debt": 0.0,
        "market_value": 24_000.0, "vehicle_class": "SUV", "vehicle_age_years": 0})
    now = charge_break_even(loan.assign(margin=0.0), PaymentIsRisk()).iloc[0]
    new = charge_break_even(loan, PaymentIsRisk()).iloc[0]
    assert (now["apr"], new["apr"]) == pytest.approx((0.06, 0.10))
    assert (now["monthly_payment"], new["monthly_payment"]) == pytest.approx(
        (563.64, 608.70), abs=0.01)
    assert new["pd"] == pytest.approx(608.70 / 3_000, abs=1e-5)
    assert new["over_limit"] and not now["over_limit"]
    # With a high income only the rate matters: 16% is allowed, 26% is above the 24.9% cap.
    rich = loan.assign(monthly_income=30_000.0)
    limits = [charge_break_even(rich.assign(margin=m), PaymentIsRisk())["over_limit"][0]
              for m in (-0.10, -0.20)]
    assert limits == [False, True]


def test_returns_weight_loans_by_balance():
    loans = pd.DataFrame({
        "profit": [300.0, -150.0], "avg_balance_years": [10_000.0, 5_000.0],
        "lender_apr": [0.08, 0.06], "break_even_apr": [0.06, 0.07],
        "margin": [0.02, -0.01], "underpriced": [False, True], TARGET: [0, 1]})
    result = return_summary(loans)
    assert result["annual_return"] == pytest.approx(150 / 15_000)
    assert result["expected_return"] == pytest.approx((200 - 50) / 15_000)


def test_intervals_match_the_textbook_formula():
    values = pd.DataFrame({"x": np.random.default_rng(0).normal(5, 1, 400)})
    low, high = bootstrap_interval(values, lambda sample: sample["x"].mean())
    assert low < values["x"].mean() < high
    assert high - low == pytest.approx(2 * 1.96 / np.sqrt(400), rel=0.15)
    assert margin_of_error(0.5, 100) == pytest.approx(0.098)


def test_approving_everyone_keeps_all_the_profit():
    loans = pd.DataFrame({"pd": [0.01, 0.2, 0.6], TARGET: [0, 0, 1],
                          "profit": [100.0, 300.0, -500.0]})
    curve = cutoff_curve(loans, [0.005, 0.3, 1.0]).set_index("cutoff")
    assert 0.005 not in curve.index               # nobody approved, no row
    assert curve.loc[0.3, "profit"] == 400 and curve.loc[1.0, "profit"] == -100


def test_fast_auc_matches_scikit_learn():
    rng = np.random.default_rng(0)
    defaulted = pd.Series(rng.random(500) < 0.2).astype(int)
    for scores in (rng.random(500), rng.integers(0, 5, 500)):    # without and with ties
        assert fast_auc(defaulted, pd.Series(scores)) == pytest.approx(
            roc_auc_score(defaulted, scores))


def test_deciles_and_stability_index():
    rng = np.random.default_rng(0)
    p = rng.random(2_000)
    table = decile_table(rng.random(2_000) < p, p)
    assert table["loans"].tolist() == [200] * 10
    assert table["cum_defaults_captured"].iloc[-1] == pytest.approx(1)
    assert table["avg_predicted"].is_monotonic_decreasing
    assert population_stability(p, p) == pytest.approx(0, abs=1e-9)
    assert population_stability(p, p ** 3) > 0.25
