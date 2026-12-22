"""Data quality checks run before any modeling.

Each check returns a short message when it fails. `validate_tables` collects
all the messages and raises once, so every problem is visible at the same time.
"""

import numpy as np

from src import config, finance

VALID_DPD = {0, 30, 60, 90}
VALID_TERMS = {36, 48, 60, 72, 84}
VALID_TRADE_INS = {"No trade-in", "Positive equity", "Negative equity"}


def validate_tables(tables):
    borrowers = tables["borrowers"]
    vehicles = tables["vehicles"]
    loans = tables["loans"]
    payments = tables["payments"]
    recoveries = tables["recoveries"]
    problems = []

    def check(condition, message):
        if not condition:
            problems.append(message)

    # Keys
    check(borrowers["borrower_id"].is_unique, "duplicate borrower_id")
    check(vehicles["vehicle_id"].is_unique, "duplicate vehicle_id")
    check(loans["loan_id"].is_unique, "duplicate loan_id")
    check(loans["borrower_id"].isin(borrowers["borrower_id"]).all(),
          "loan points to a missing borrower")
    check(loans["vehicle_id"].isin(vehicles["vehicle_id"]).all(),
          "loan points to a missing vehicle")
    check(payments["loan_id"].isin(loans["loan_id"]).all(),
          "payment points to a missing loan")
    check(loans["loan_id"].isin(payments["loan_id"]).all(),
          "loan has no payment history")

    # Ranges
    check((borrowers["annual_income"] > 0).all(), "income must be positive")
    check(borrowers["credit_score"].dropna().between(300, 850).all(),
          "credit score outside 300-850")
    check((loans["loan_amount"] > 0).all(), "loan amount must be positive")
    check((loans["down_payment"] >= 0).all(), "negative down payment")
    check(loans["trade_in"].isin(VALID_TRADE_INS).all(), "unexpected trade-in type")
    check(loans["term_months"].isin(VALID_TERMS).all(), "unexpected loan term")
    check(loans["apr"].between(0, 0.36).all(), "APR outside 0-36%")
    check((loans["lender_apr"] >= loans["apr"]).all(),
          "lender earns less than the borrower's APR")
    check((vehicles["market_value"] > 0).all(), "vehicle value must be positive")
    check((payments["amount_paid"] >= 0).all(), "negative payment amount")
    check(payments["days_past_due"].isin(VALID_DPD).all(), "unexpected DPD bucket")
    check((recoveries["vehicle_value"] > 0).all(), "repossessed car without a value")
    check((recoveries["auction_proceeds"] >= 0).all(), "negative auction proceeds")

    # Loan math: stored payment must match the amortization formula.
    expected = finance.monthly_payment(loans["loan_amount"], loans["apr"],
                                       loans["term_months"])
    check(np.allclose(expected, loans["monthly_payment"], atol=0.01),
          "monthly_payment does not match amount/APR/term")

    # Payment history must be continuous and stop once a loan closes.
    ordered = payments.sort_values(["loan_id", "month_on_book"])
    grouped = ordered.groupby("loan_id")["month_on_book"]
    check((grouped.min() == 1).all() and (grouped.max() == grouped.size()).all(),
          "gaps in payment history")
    check(grouped.max().max() <= config.PERFORMANCE_MONTHS,
          "history longer than the performance window")
    closed = ((ordered["days_past_due"] >= config.DEFAULT_DPD)
              | (ordered["paid_off"] == 1))
    last_month = grouped.transform("max")
    check((ordered.loc[closed, "month_on_book"] == last_month[closed]).all(),
          "activity recorded after a loan closed")

    # The books must balance: the scheduled balance, less any cash sent beyond the
    # payments already counted in it, is what the borrower still owes.
    terms = ordered[["loan_id"]].merge(loans, on="loan_id")
    payments_made = (ordered["month_on_book"] - ordered["days_past_due"] / 30).to_numpy()
    scheduled = finance.remaining_balance(terms["loan_amount"], terms["apr"],
                                          terms["term_months"], payments_made)
    cash = ordered.groupby("loan_id")["amount_paid"].cumsum()
    extra = cash - payments_made * ordered["scheduled_payment"]
    still_open = ordered["paid_off"] == 0
    check(np.allclose((scheduled - extra)[still_open], ordered["balance"][still_open],
                      atol=1),
          "payments do not reconcile with balances")

    # Every default has exactly one recovery record.
    defaulted = set(payments.loc[payments["days_past_due"] >= config.DEFAULT_DPD,
                                 "loan_id"])
    check(set(recoveries["loan_id"]) == defaulted and recoveries["loan_id"].is_unique,
          "recoveries do not match defaults")

    if problems:
        raise ValueError("Data validation failed: " + "; ".join(problems))
    return True
