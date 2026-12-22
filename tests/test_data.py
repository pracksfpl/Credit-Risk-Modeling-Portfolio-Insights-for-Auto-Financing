"""The generator and the data checks, on a small portfolio."""

import numpy as np
import pandas as pd
import pytest

from src import config
from src.features import (AGE_PROXIES, CATEGORICAL_FEATURES, EARLY_FEATURES,
                          NUMERIC_FEATURES, TARGET, build_features, early_behavior)
from src.finance import used_car_prices
from src.generate_data import (MAX_CAR_AGE, MAX_LTV, choose_vehicles, generate,
                               installments_paid)
from src.validate import validate_tables

N = 3_000


@pytest.fixture(scope="module")
def tables():
    return generate(n_loans=N, seed=7)


@pytest.fixture(scope="module")
def features(tables):
    return build_features(tables)


def test_same_seed_same_data(tables):
    again = generate(n_loans=N, seed=7)
    for name, frame in tables.items():
        pd.testing.assert_frame_equal(frame, again[name])


def test_generated_data_passes_validation(tables):
    assert validate_tables(tables)


def test_validation_catches_broken_data(tables):
    broken = dict(tables)
    loans = tables["loans"].copy()
    loans.loc[0, "monthly_payment"] += 50
    loans.loc[1, "borrower_id"] = "missing"
    broken["loans"] = loans
    payments = tables["payments"].copy()
    payments.loc[0, "amount_paid"] += 50     # cash that never reaches the balance
    broken["payments"] = payments
    with pytest.raises(ValueError) as error:
        validate_tables(broken)
    assert "monthly_payment" in str(error.value)
    assert "missing borrower" in str(error.value)
    assert "do not reconcile" in str(error.value)


def test_part_payments_are_credited():
    """A $100-a-month borrower sends 40% of one payment, then catches up."""
    late, current = np.array([1]), np.array([0])
    sent = installments_paid(late, current, np.array([0.4]), np.random.default_rng(0))
    assert sent.tolist() == pytest.approx([1.6])     # two payments less the 40%


def test_default_rates_look_like_auto_lending(features):
    assert 0.04 < features[TARGET].mean() < 0.12
    by_tier = features.groupby("credit_tier")[TARGET].mean()
    assert by_tier["Super Prime"] < by_tier["Prime"] < by_tier["Near Prime"]
    assert by_tier["Near Prime"] < by_tier["Subprime"]


def test_underwriting_limits(features):
    assert features["pti_ratio"].max() <= config.MAX_PTI + 0.001
    assert features["dti_ratio"].max() <= config.MAX_DTI + 0.001
    assert features["ltv"].max() <= MAX_LTV + 0.001
    # No one puts down more than their yearly income or finances a new car
    # that costs less than any real one.
    assert (features["down_payment"] < features["annual_income"]).all()
    new_cars = features[features["condition"] == "New"]
    assert new_cars["market_value"].quantile(0.01) > 15_000


def cars_bought(borrowers, budget, month="2024-06"):
    return choose_vehicles(borrowers, np.full(N, budget),
                           pd.PeriodIndex([month] * N, freq="M"), used_car_prices(),
                           np.random.default_rng(0))


def test_buyers_settle_for_the_newest_car_they_can_afford(tables):
    def cars(budget):
        return cars_bought(tables["borrowers"], budget)

    small, large = cars(12_000.0), cars(60_000.0)
    assert small["vehicle_age_years"].mean() > large["vehicle_age_years"].mean() + 3
    within_budget = small["market_value"] <= 12_005     # prices are rounded to $10
    assert (within_budget | (small["vehicle_age_years"] == MAX_CAR_AGE)).all()


def test_used_car_prices_cover_every_month_of_every_loan():
    prices = used_car_prices()
    assert prices["2024"].mean() == pytest.approx(1)
    first = pd.Period(config.FIRST_ORIGINATION, "M")
    last = pd.Period(config.LAST_ORIGINATION, "M") + config.PERFORMANCE_MONTHS
    assert pd.period_range(first, last, freq="M").isin(prices.index).all()


def test_used_cars_cost_more_when_the_index_is_high(tables):
    """The same buyers, with money for any car, in the peak year and in 2024."""
    peak, later = (cars_bought(tables["borrowers"], 1e9, m) for m in ("2022-06", "2024-06"))
    ratio = peak["market_value"] / later["market_value"]
    prices = used_car_prices()
    used = peak["condition"] == "Used"
    assert ratio[used].median() == pytest.approx(prices["2022-06"] / prices["2024-06"],
                                                 rel=0.001)
    assert (ratio[~used] == 1).all()


def test_falling_used_car_prices_raise_default(tables):
    """The same loans, but every used car loses 2% of its value each month."""
    prices = used_car_prices()
    falling = pd.Series(0.98 ** np.arange(len(prices)), prices.index)
    worse = build_features(generate(n_loans=N, seed=7, used_prices=falling))
    base = build_features(tables)
    used = base["condition"] == "Used"
    assert worse[TARGET][used].mean() > base[TARGET][used].mean() + 0.01


def test_trade_ins(tables, features):
    first_time = features[features["first_time_buyer"] == 1]
    assert (first_time["trade_in"] == "No trade-in").all()
    ltv = features.groupby("trade_in")["ltv"].mean()
    assert ltv["Positive equity"] < ltv["No trade-in"] < ltv["Negative equity"]


def test_thin_files_have_no_score_and_near_prime_rates(tables, features):
    assert tables["borrowers"]["employment_length_years"].isna().any()
    thin = features[features["credit_tier"] == "No Score"]
    near = features[features["credit_tier"] == "Near Prime"]
    assert len(thin) > 0 and thin["credit_history_years"].max() <= 0.5
    for condition in ["New", "Used"]:
        rates = [f.loc[f["condition"] == condition, "lender_apr"].mean()
                 for f in (thin, near)]
        assert rates[0] == pytest.approx(rates[1], abs=0.02)


def test_zero_percent_loans_are_subsidized(tables):
    loans = tables["loans"]
    promo = loans["apr"] == 0
    assert promo.any() and (loans.loc[promo, "lender_apr"] > 0).all()
    assert (loans.loc[~promo, "lender_apr"] == loans.loc[~promo, "apr"]).all()


def test_target_matches_payment_history(tables, features):
    payments = tables["payments"]
    bad = set(payments.loc[payments["days_past_due"] >= config.DEFAULT_DPD,
                           "loan_id"])
    assert set(features.loc[features[TARGET] == 1, "loan_id"]) == bad


def test_no_outcome_columns_are_used_as_features():
    outcomes = {TARGET, "default_month", "payoff_month", "open_after_early_window"}
    used = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    assert not used & (outcomes | set(EARLY_FEATURES))
    assert not used & {"apr", "lender_apr", "age", *AGE_PROXIES}


def test_every_column_is_in_the_data_dictionary(tables, features):
    text = (config.ROOT / "docs" / "data_dictionary.md").read_text(encoding="utf-8")
    documented = {name.strip() for line in text.splitlines() if line.startswith("| ")
                  for name in line.split("|")[1].split(",")}
    for frame in [*tables.values(), features]:
        assert set(frame.columns) <= documented


def test_early_features_ignore_later_months(tables):
    """Changing anything after month 6 must not change the early features."""
    changed = tables["payments"].copy()
    later = changed["month_on_book"] > config.EARLY_WINDOW
    changed.loc[later, ["amount_paid", "days_past_due"]] = [0.0, 90]
    pd.testing.assert_frame_equal(early_behavior(tables["payments"]),
                                  early_behavior(changed))


def test_early_model_population_has_no_known_outcomes(features):
    open_loans = features[features["open_after_early_window"] == 1]
    defaulted = open_loans["default_month"].dropna()
    assert (defaulted > config.EARLY_WINDOW).all()
