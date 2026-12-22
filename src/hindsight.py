"""Would the model have worked with only what a lender knew in January 2024?

The main results use the full 24-month history of the 2022-2023 loans, but when
the 2024 loans were made much of that was still in the future. This module
rebuilds the model and the break-even check from the history known on 1 January
2024, so there is no look-ahead. src/robustness.py runs it on this portfolio and on
the redraws.
"""

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from src import config
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET
from src.portfolio import (annual_return, break_even_apr, expected_loss,
                           fit_loss_model, multiply_odds)


def months_known(loans):
    """Months of payment history each loan had when the first 2024 loan was made."""
    start = pd.to_datetime(loans["origination_date"])
    return 12 * (config.TEST_VINTAGE - start.dt.year) - start.dt.month + 1


def rates_from_history(payments):
    """24-month default rate, and the average share of loans not yet paid off early.

    Young loans only show their first months. So this takes the share of open loans
    that default or pay off in each month on book and chains the months together.
    """
    months = payments.groupby("month_on_book")
    default = months["days_past_due"].agg(lambda d: (d >= config.DEFAULT_DPD).mean())
    payoff = months["paid_off"].mean()
    still_open = (1 - default - payoff).cumprod().shift(1, fill_value=1)
    not_paid_off = (1 - payoff).cumprod().shift(1, fill_value=1)
    return (still_open * default).sum(), not_paid_off.mean()


def results_without_hindsight(logistic, train, test, payments, recoveries):
    """Refit on known history, then check it on what happened to the 2024 loans."""
    history = pd.Series(months_known(train).to_numpy(), index=train["loan_id"])
    known_payments = payments[payments["month_on_book"]
                              <= payments["loan_id"].map(history)]
    known = train["default_month"] <= months_known(train)
    known_recoveries = recoveries[recoveries["loan_id"].isin(train.loc[known, "loan_id"])]

    columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    model = clone(logistic).fit(train[columns], known)
    default_rate, _ = rates_from_history(known_payments)
    condition = known_payments["loan_id"].map(train.set_index("loan_id")["condition"])
    payoff_factor = {name: rates_from_history(group)[1]
                     for name, group in known_payments.groupby(condition)}
    # Many young loans that will default have not done so yet, so the
    # probabilities come out too low. Scale them up to the 24-month rate.
    scale = (default_rate / (1 - default_rate)) / (known.mean() / (1 - known.mean()))
    test = test.assign(pd=multiply_odds(model.predict_proba(test[columns])[:, 1], scale))
    loss_model = fit_loss_model(train, known_recoveries)
    test["expected_loss"] = expected_loss(test, test["pd"], loss_model)["expected_loss"]
    margin = test["lender_apr"] - break_even_apr(test, payoff_factor)
    reprice = margin < -config.REPRICE_GAP
    return {
        "known_defaults": known.sum(),
        "known_auc": roc_auc_score(test[TARGET], test["pd"]),
        "known_loss_ratio": test["expected_loss"].sum() / test["net_loss"].sum(),
        "known_reprice_share": reprice.mean(),
        "known_reprice_return": annual_return(test[reprice]),
    }
