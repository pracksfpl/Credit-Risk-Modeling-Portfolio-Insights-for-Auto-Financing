"""The generator and the data checks, on a small portfolio."""

import pandas as pd
import pytest

from src import config
from src.features import (AGE_PROXIES, CATEGORICAL_FEATURES, EARLY_FEATURES,
                          NUMERIC_FEATURES, TARGET, build_features)
from src.generate_data import MAX_DTI, MAX_PTI, generate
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
    with pytest.raises(ValueError) as error:
        validate_tables(broken)
    assert "monthly_payment" in str(error.value)
    assert "missing borrower" in str(error.value)


def test_default_rates_look_like_auto_lending(features):
    assert 0.04 < features[TARGET].mean() < 0.12
    by_tier = features.groupby("credit_tier")[TARGET].mean()
    assert by_tier["Super Prime"] < by_tier["Prime"] < by_tier["Near Prime"]
    assert by_tier["Near Prime"] < by_tier["Subprime"]


def test_underwriting_limits(features):
    assert features["pti_ratio"].max() <= MAX_PTI + 0.001
    assert features["dti_ratio"].max() <= MAX_DTI + 0.001
    # No one puts down more than their yearly income or finances a new car
    # that costs less than any real one.
    assert (features["down_payment"] < features["annual_income"]).all()
    new_cars = features[features["condition"] == "New"]
    assert new_cars["market_value"].quantile(0.01) > 15_000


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
    changed = dict(tables)
    payments = tables["payments"].copy()
    later = payments["month_on_book"] > config.EARLY_WINDOW
    payments.loc[later, "amount_paid"] = 0.0
    changed["payments"] = payments
    before = build_features(tables).set_index("loan_id")[EARLY_FEATURES]
    after = build_features(changed).set_index("loan_id")[EARLY_FEATURES]
    pd.testing.assert_frame_equal(before, after)


def test_early_model_population_has_no_known_outcomes(features):
    open_loans = features[features["open_after_early_window"] == 1]
    defaulted = open_loans["default_month"].dropna()
    assert (defaulted > config.EARLY_WINDOW).all()
