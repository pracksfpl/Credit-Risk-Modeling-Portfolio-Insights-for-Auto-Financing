"""What a default costs the lender, and how much loss to expect.

Expected loss = PD x LGD x EAD
* PD: the model's probability of default
* LGD (loss given default): share of the balance lost after selling the car
* EAD (exposure at default): the balance still owed at that point
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src import config, finance
from src.features import TARGET

MISSED_PAYMENTS = config.DEFAULT_DPD // 30    # behind every default


def loss_on_default(recoveries, price_shock=0.0):
    """Dollars lost on each default after the auction and fees.

    The lender keeps auction money only up to the debt plus its fees; anything
    above that belongs to the borrower, so a loss can never be negative.
    """
    owed = recoveries["balance_at_default"] + recoveries["collection_costs"]
    proceeds = recoveries["auction_proceeds"] * (1 - price_shock)
    return (owed - proceeds).clip(lower=0)


def loss_given_default(recoveries, price_shock=0.0):
    """Loss as a share of the balance. It passes 100% when a car is never
    recovered, because the lender still pays the fees."""
    return loss_on_default(recoveries, price_shock) / recoveries["balance_at_default"]


def position_at_default(df, month):
    """What a loan still owes if it defaults in `month`, in dollars and as a share of
    what the car should be worth by then."""
    balance = finance.remaining_balance(df["loan_amount"], df["apr"], df["term_months"],
                                        month - MISSED_PAYMENTS)
    value = finance.projected_value(df["market_value"], df["vehicle_class"],
                                    df["vehicle_age_years"], month)
    return balance, balance / value


def fit_loss_model(df, recoveries, price_shock=0.0):
    """Learn from defaults in the training vintages only.

    Returns the typical month of default, and a line that predicts LGD from the
    loan-to-value expected in that month.
    """
    train = df[df["vintage"] < config.TEST_VINTAGE].drop(columns="default_month")
    data = recoveries.merge(train, on="loan_id")
    month = int(data["default_month"].median())
    _, ltv = position_at_default(data, month)
    line = LinearRegression().fit(ltv[:, None], loss_given_default(data, price_shock))
    return month, line


def expected_loss(df, pd_values, loss_model):
    """PD x LGD x EAD for every loan, with its parts."""
    month, line = loss_model
    ead, ltv = position_at_default(df, month)
    lgd = np.clip(line.predict(ltv[:, None]), 0, 1)
    return pd.DataFrame({"ltv_at_default": ltv, "lgd": lgd, "ead": ead,
                         "expected_loss": pd_values * lgd * ead}, index=df.index)


def backtest_by_tier(test):
    """Predicted against actual defaults and losses on the unseen vintage."""
    return (test.groupby("credit_tier")
            .agg(loans=("loan_id", "size"), predicted_default=("pd", "mean"),
                 actual_default=(TARGET, "mean"),
                 predicted_loss=("expected_loss", "sum"),
                 actual_loss=("net_loss", "sum"))
            .reindex(config.CREDIT_TIERS).reset_index())


def multiply_odds(pd_values, factor):
    """Scale default probabilities without letting any of them pass 100%."""
    odds = factor * pd_values / (1 - pd_values)
    return odds / (1 + odds)


def stress_test(df, recoveries):
    """Expected loss by tier if defaults rise and auction prices fall together."""
    stressed_model = fit_loss_model(df, recoveries, config.STRESS_PRICE_SHOCK)
    stressed_pd = multiply_odds(df["pd"], config.STRESS_ODDS_MULTIPLIER)
    stressed = expected_loss(df, stressed_pd, stressed_model)["expected_loss"]
    table = (df.assign(base=df["expected_loss"], stressed=stressed)
             .groupby("credit_tier")[["base", "stressed", "loan_amount"]].sum()
             .reindex(config.CREDIT_TIERS).reset_index())
    table["base_el_rate"] = table["base"] / table["loan_amount"]
    table["stressed_el_rate"] = table["stressed"] / table["loan_amount"]
    totals = {"base_el": table["base"].sum(), "stressed_el": table["stressed"].sum()}
    return table.drop(columns="loan_amount"), totals
