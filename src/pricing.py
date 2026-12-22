"""Is each loan priced high enough for its risk?

* Realized profit, from the actual cash flows of each loan
* Break-even APR, and the return on loans priced above and below it
* What a decline rule or a higher rate would change
"""

import numpy as np
import pandas as pd

from src import config, finance
from src.features import (CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET,
                          months_underwater, payment_ratios)
from src.losses import loss_on_default
from src.utils import bootstrap_interval

CUTOFFS = np.round(np.arange(0.02, 0.805, 0.01), 2)     # approve up to this PD


def realized_economics(df, payments, recoveries):
    """What each loan actually earned or lost over the 24-month window.

    profit = cash collected + carmaker subsidy + balance still owed
             + auction money kept - amount lent - funding and servicing costs
             - fees
    """
    p = payments.sort_values(["loan_id", "month_on_book"]).copy()
    start = p.groupby("loan_id")["balance"].shift(1)
    terms = df.set_index("loan_id")[["loan_amount", "apr", "lender_apr"]]
    p["start_balance"] = start.fillna(p["loan_id"].map(terms["loan_amount"]))

    by_loan = p.groupby("loan_id").agg(
        collected=("amount_paid", "sum"),
        balance_months=("start_balance", "sum"),
        end_balance=("balance", "last"),
    )
    losses = pd.Series(loss_on_default(recoveries).to_numpy(),
                       index=recoveries["loan_id"], name="net_loss")
    by_loan = by_loan.join(terms).join(losses).fillna({"net_loss": 0.0})
    by_loan["avg_balance_years"] = by_loan["balance_months"] / 12

    # On 0% promotions the carmaker pays the lender the interest given up.
    subsidy = (by_loan["lender_apr"] - by_loan["apr"]) * by_loan["avg_balance_years"]
    # The balance owed at the end counts in full, minus what a default lost.
    by_loan["profit"] = (
        by_loan["collected"] + subsidy
        + by_loan["end_balance"] - by_loan["net_loss"]
        - by_loan["loan_amount"]
        - by_loan["avg_balance_years"] * (config.COST_OF_FUNDS + config.SERVICING_COST)
        - config.ORIGINATION_COST)
    return by_loan[["profit", "net_loss", "avg_balance_years"]]


def scheduled_balance_years(df):
    """Average balance outstanding over 24 months if every payment is on time."""
    months = np.arange(0, config.PERFORMANCE_MONTHS)
    balance = finance.remaining_balance(
        df["loan_amount"].to_numpy()[:, None], df["apr"].to_numpy()[:, None],
        df["term_months"].to_numpy()[:, None], months)
    return balance.sum(axis=1) / 12


def break_even_apr(df, payoff_factor):
    """APR at which expected 24-month profit would be exactly zero.

        APR x balance = funding + servicing + expected loss + origination cost

    `payoff_factor` shrinks the scheduled balance for early payoffs. It has one value
    for new cars and one for used cars, whose loans are paid off sooner. A defaulting
    loan stops paying about halfway through the window on average, hence the
    (1 - PD / 2).
    """
    balance = (scheduled_balance_years(df) * df["condition"].map(payoff_factor)
               * (1 - 0.5 * df["pd"]))
    costs = df["expected_loss"] + config.ORIGINATION_COST
    return config.COST_OF_FUNDS + config.SERVICING_COST + costs / balance


def annual_return(loans):
    """Profit per dollar of average balance, per year."""
    return loans["profit"].sum() / loans["avg_balance_years"].sum()


def annual_loss(loans):
    """Net loss per dollar of average balance, per year."""
    return loans["net_loss"].sum() / loans["avg_balance_years"].sum()


def return_summary(loans):
    """What the model expected a group of loans to earn, and what it earned."""
    low, high = bootstrap_interval(loans[["profit", "avg_balance_years"]],
                                   annual_return)
    return {
        "loans": len(loans),
        "avg_apr": loans["lender_apr"].mean(),
        "avg_break_even_apr": loans["break_even_apr"].mean(),
        "default_rate": loans[TARGET].mean(),
        "underpriced_share": loans["underpriced"].mean(),
        "expected_return": np.average(loans["margin"],
                                      weights=loans["avg_balance_years"]),
        "annual_return": annual_return(loans),
        "return_low": low,
        "return_high": high,
        "profit": loans["profit"].sum(),
    }


def return_table(df, by):
    """One return summary for every group in the columns `by`."""
    return pd.DataFrame([{**dict(zip(by, key)), **return_summary(group)}
                         for key, group in df.groupby(by, observed=True)])


def funding_sensitivity(df, rates=(0.025, 0.035, 0.045, 0.055)):
    """Redo the pricing check for other funding costs.

    Funding is paid on every dollar of balance, so a higher rate raises the
    break-even APR one for one and lowers profit by the same rate x balance.
    """
    rows = []
    for rate in rates:
        extra = rate - config.COST_OF_FUNDS
        what_if = df.assign(profit=df["profit"] - extra * df["avg_balance_years"],
                            margin=df["margin"] - extra)
        what_if["underpriced"] = what_if["margin"] < 0
        below = what_if[what_if["underpriced"]]
        rows.append({
            "cost_of_funds": rate,
            "underpriced_share": what_if["underpriced"].mean(),
            "new_car_share": (below["condition"] == "New").mean(),
            "priced_return": annual_return(what_if[~what_if["underpriced"]]),
            **{key: value for key, value in return_summary(below).items()
               if key in ("loans", "annual_return", "return_low", "return_high")},
        })
    return pd.DataFrame(rows)


def example_pair(df):
    """Two prime new-car loans that look alike to the lender but not to the model.

    One is low risk. The other is high risk and priced more than a point below
    break-even. Of all such pairs, take the one with the closest credit scores and APRs.
    """
    prime = df[(df["credit_tier"] == "Prime") & (df["condition"] == "New")
               & (df["apr"] > 0)]
    low = prime[prime["risk_band"] == "A (<3%)"]
    high = prime[(prime["risk_band"] == "C (7-15%)") & prime["reprice"]]
    pairs = low.merge(high, how="cross", suffixes=("_low", "_high"))
    distance = sum((pairs[f"{c}_low"] - pairs[f"{c}_high"]).abs() / prime[c].std()
                   for c in ("credit_score", "apr"))
    closest = pairs.loc[distance.idxmin(), ["loan_id_low", "loan_id_high"]]
    return df.set_index("loan_id", drop=False).loc[closest, [
        "loan_id", "credit_score", "vehicle_class", "loan_amount", "term_months", "ltv",
        "pti_ratio", "dti_ratio", "apr", "pd", "lgd", "ead", "expected_loss",
        "break_even_apr", TARGET]]


def cutoff_curve(df, cutoffs=CUTOFFS):
    """Approve only loans with PD at or below each cutoff."""
    rows = []
    for cutoff in cutoffs:
        approved = df[df["pd"] <= cutoff]
        if approved.empty:
            continue
        rows.append({
            "cutoff": cutoff,
            "approval_rate": len(approved) / len(df),
            "bad_rate": approved[TARGET].mean(),
            "profit": approved["profit"].sum(),
        })
    return pd.DataFrame(rows)


def charge_break_even(loans, model):
    """The same loans with every APR moved to break-even.

    A higher payment takes more of the borrower's income, so the default probability
    rises too, and some loans pass the lender's own limits.
    """
    new = loans.assign(apr=loans["apr"] - loans["margin"])
    new["monthly_payment"] = finance.monthly_payment(
        new["loan_amount"], new["apr"], new["term_months"])
    new = new.assign(**payment_ratios(new), months_underwater=months_underwater(new))
    new["pd"] = model.predict_proba(new[NUMERIC_FEATURES + CATEGORICAL_FEATURES])[:, 1]
    new["over_limit"] = ((new["pti_ratio"] > config.MAX_PTI)
                         | (new["dti_ratio"] > config.MAX_DTI)
                         | (new["apr"] > config.MAX_APR))
    return new
