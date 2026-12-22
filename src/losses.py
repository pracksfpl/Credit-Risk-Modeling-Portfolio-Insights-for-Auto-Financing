"""What a default costs the lender, and how much loss to expect.

Expected loss = PD x LGD x EAD
* PD: the model's probability of default
* LGD (loss given default): share of the balance lost after selling the car
* EAD (exposure at default): the balance still owed at that point
"""

import numpy as np
import pandas as pd

from src import config, finance
from src.features import TARGET

MISSED_PAYMENTS = config.DEFAULT_DPD // 30    # behind every default


def loss_on_default(recoveries):
    """Dollars lost on each default after the auction and fees.

    The lender keeps auction money only up to the debt plus its fees; anything
    above that belongs to the borrower, so a loss can never be negative.
    """
    owed = recoveries["balance_at_default"] + recoveries["collection_costs"]
    return (owed - recoveries["auction_proceeds"]).clip(lower=0)


def loss_given_default(recoveries):
    """Loss as a share of the balance. It passes 100% when a car is never
    recovered, because the lender still pays the fees."""
    return loss_on_default(recoveries) / recoveries["balance_at_default"]


def position_at_default(df, month):
    """What a loan still owes if it defaults in `month`, and what the car should be worth
    by then."""
    balance = finance.remaining_balance(df["loan_amount"], df["apr"], df["term_months"],
                                        month - MISSED_PAYMENTS)
    value = finance.projected_value(df["market_value"], df["vehicle_class"],
                                    df["vehicle_age_years"], month)
    return balance, value


def fit_loss_model(df, recoveries):
    """Learn from defaults in the training vintages only.

    Returns the typical month of default, and the auction price as a share of what the car
    was worth that month (cars that were never found count as zero). Comparing with the
    value at the time keeps falling used-car prices out of the estimate.
    """
    train = df.loc[df["vintage"] < config.TEST_VINTAGE, "loan_id"]
    data = recoveries[recoveries["loan_id"].isin(train)]
    auction_share = data["auction_proceeds"].sum() / data["vehicle_value"].sum()
    return int(data["default_month"].median()), auction_share


def expected_loss(df, pd_values, loss_model, price_shock=0.0):
    """PD x LGD x EAD for every loan, with its parts."""
    month, auction_share = loss_model
    ead, value = position_at_default(df, month)
    proceeds = auction_share * (1 - price_shock) * value
    lgd = np.clip((ead + config.REPO_COSTS - proceeds) / ead, 0, 1)
    return pd.DataFrame({"ltv_at_default": ead / value, "lgd": lgd, "ead": ead,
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


def stress_test(df, loss_model):
    """Expected loss by tier if defaults rise and auction prices fall together."""
    stressed_pd = multiply_odds(df["pd"], config.STRESS_ODDS_MULTIPLIER)
    stressed = expected_loss(df, stressed_pd, loss_model,
                             config.STRESS_PRICE_SHOCK)["expected_loss"]
    table = (df.assign(base=df["expected_loss"], stressed=stressed)
             .groupby("credit_tier")[["base", "stressed", "loan_amount"]].sum()
             .reindex(config.CREDIT_TIERS).reset_index())
    table["base_el_rate"] = table["base"] / table["loan_amount"]
    table["stressed_el_rate"] = table["stressed"] / table["loan_amount"]
    totals = {"base_el": table["base"].sum(), "stressed_el": table["stressed"].sum()}
    return table.drop(columns="loan_amount"), totals
