"""The January 2024 version of the model must not see anything that came later."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET, build_features
from src.generate_data import generate
from src.hindsight import months_known, rates_from_history, results_without_hindsight
from src.portfolio import score_loans
from src.train import make_pipeline, split_by_vintage


def test_months_known():
    """On 1 January 2024 a December 2023 loan had one month of history."""
    loans = pd.DataFrame({"origination_date": ["2023-12-01", "2023-01-01",
                                               "2022-01-01"]})
    assert list(months_known(loans)) == [1, 12, 24]


def test_rates_from_history():
    """Ten loans: one pays off in month 1, then one of the other nine defaults."""
    payments = pd.DataFrame({"month_on_book": [1] * 10 + [2] * 9,
                             "days_past_due": [0] * 18 + [90],
                             "paid_off": [1] + [0] * 18})
    default_rate, not_paid_off = rates_from_history(payments)
    assert default_rate == pytest.approx(0.10)
    assert not_paid_off == pytest.approx((1 + 0.9) / 2)


def test_erasing_later_events_changes_nothing():
    tables = generate(n_loans=6_000, seed=7)
    df = build_features(tables)
    columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    train, _ = split_by_vintage(df)
    model = make_pipeline(LogisticRegression(max_iter=5000))
    df["pd"] = (model.fit(train[columns], train[TARGET])
                .predict_proba(df[columns])[:, 1])
    loans, _, _ = score_loans(df, tables["payments"], tables["recoveries"])
    train, test = split_by_vintage(loans)
    payments, recoveries = tables["payments"], tables["recoveries"]
    full = results_without_hindsight(model, train, test, payments, recoveries)

    later = train["default_month"] > months_known(train)
    assert later.sum() > 50
    history = pd.Series(months_known(train).to_numpy(), index=train["loan_id"])
    unseen = payments["month_on_book"] > payments["loan_id"].map(history)
    erased = results_without_hindsight(
        model, train.assign(default_month=train["default_month"].mask(later, np.nan)),
        test, payments[~unseen],
        recoveries[~recoveries["loan_id"].isin(train.loc[later, "loan_id"])])
    assert erased == full
