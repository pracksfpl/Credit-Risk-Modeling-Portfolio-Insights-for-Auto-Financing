"""Turn default probabilities into portfolio decisions.

* Expected loss  = PD x LGD x EAD
* Realized profit from the actual cash flows of each loan
* Break-even APR: is each loan priced high enough for its risk?
* Approval cutoff analysis (chosen on training data, checked on test data)
* Back-test by credit tier, stress test, vintage curves and roll rates
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_curve

from src import config, finance
from src.features import TARGET
from src.utils import bootstrap_interval, load_processed, save_metrics, save_table

PTI_BINS = [0, 0.08, 0.12, 0.16, 1]
PTI_LABELS = ["under 8%", "8-12%", "12-16%", "16%+"]
LTV_BINS = [0, 0.95, 1.10, 1.20, 10]
LTV_LABELS = ["under 95%", "95-110%", "110-120%", "120%+"]
RISK_BINS = [0, 0.03, 0.07, 0.15, 0.30, 1]
RISK_LABELS = ["A (<3%)", "B (3-7%)", "C (7-15%)", "D (15-30%)", "E (30%+)"]
# Percentage points between a loan's APR and its break-even APR.
MARGIN_BINS = [-1, -config.REPRICE_GAP, 0, 0.01, 0.02, 0.04, 1]
MARGIN_LABELS = ["-1 or less", "-1 to 0", "0 to 1", "1 to 2", "2 to 4", "4 or more"]
STATE_NAMES = ["Current", "30 DPD", "60 DPD", "90+ (default)", "Paid off"]
MISSED_PAYMENTS = config.DEFAULT_DPD // 30    # behind every default


# ---------------------------------------------------------------------------
# Loss, profit and break-even APR for each loan
# ---------------------------------------------------------------------------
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


def multiply_odds(pd_values, factor):
    """Scale default probabilities without letting any of them pass 100%."""
    odds = factor * pd_values / (1 - pd_values)
    return odds / (1 + odds)


def expected_loss(df, pd_values, loss_model):
    """PD x LGD x EAD for every loan, with its parts."""
    month, line = loss_model
    ead, ltv = position_at_default(df, month)
    lgd = np.clip(line.predict(ltv[:, None]), 0, 1)
    return pd.DataFrame({"ltv_at_default": ltv, "lgd": lgd, "ead": ead,
                         "expected_loss": pd_values * lgd * ead}, index=df.index)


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


def score_loans(df, payments, recoveries):
    """Add expected loss, profit, break-even APR and risk band to every loan.

    Also returns the loss model and the payoff factors, which the report quotes.
    """
    loss_model = fit_loss_model(df, recoveries)
    df = df.join(expected_loss(df, df["pd"], loss_model))
    df = df.merge(realized_economics(df, payments, recoveries),
                  left_on="loan_id", right_index=True, validate="one_to_one")
    # Training loans that never defaulted show how fast balances really pay down.
    good = df[(df["vintage"] < config.TEST_VINTAGE) & (df[TARGET] == 0)]
    balances = (good.assign(scheduled=scheduled_balance_years(good))
                .groupby("condition")[["avg_balance_years", "scheduled"]].sum())
    payoff_factor = balances["avg_balance_years"] / balances["scheduled"]
    df["break_even_apr"] = break_even_apr(df, payoff_factor)
    df["margin"] = df["lender_apr"] - df["break_even_apr"]
    df["underpriced"] = df["margin"] < 0
    df["reprice"] = df["margin"] < -config.REPRICE_GAP
    df["risk_band"] = pd.cut(df["pd"], RISK_BINS, labels=RISK_LABELS)
    df["ltv_band"] = pd.cut(df["ltv"], LTV_BINS, labels=LTV_LABELS)
    df["margin_band"] = pd.cut(df["margin"], MARGIN_BINS, labels=MARGIN_LABELS,
                               right=False)
    return df, loss_model, payoff_factor


# ---------------------------------------------------------------------------
# Pricing
# ---------------------------------------------------------------------------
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


def ks_threshold(y, p):
    """Cutoff that best separates defaulters from non-defaulters."""
    false_pos, true_pos, thresholds = roc_curve(y, p)
    return float(thresholds[np.argmax(true_pos - false_pos)])


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------
def segment_summary(df, by):
    """Loans, default rate, loss and return for each group in `by`."""
    grouped = df.groupby(by, observed=True)
    table = grouped.agg(
        loans=("loan_id", "size"),
        originations=("loan_amount", "sum"),
        default_rate=(TARGET, "mean"),
        avg_pd=("pd", "mean"),
        avg_apr=("apr", "mean"),
        avg_score=("credit_score", "mean"),
        avg_ltv=("ltv", "mean"),
        avg_pti=("pti_ratio", "mean"),
        expected_loss=("expected_loss", "sum"),
        net_loss=("net_loss", "sum"),
        profit=("profit", "sum"),
        underpriced_share=("underpriced", "mean"),
        balance_years=("avg_balance_years", "sum"),
    ).reset_index()
    table["el_rate"] = table["expected_loss"] / table["originations"]
    # Annual profit per dollar of average balance outstanding.
    table["annual_return"] = table["profit"] / table["balance_years"]
    for column in ["originations", "expected_loss"]:
        table[f"share_of_{column}"] = table[column] / table[column].sum()
    return table.drop(columns="balance_years")


def backtest_by_tier(test):
    """Predicted against actual defaults and losses on the unseen vintage."""
    return (test.groupby("credit_tier")
            .agg(loans=("loan_id", "size"), predicted_default=("pd", "mean"),
                 actual_default=(TARGET, "mean"),
                 predicted_loss=("expected_loss", "sum"),
                 actual_loss=("net_loss", "sum"))
            .reindex(config.CREDIT_TIERS).reset_index())


def cutoff_curve(df, cutoffs):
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


def vintage_curves(df):
    """Cumulative default rate by months since origination, per vintage."""
    rows = []
    for vintage, group in df.groupby("vintage"):
        for month in range(1, config.PERFORMANCE_MONTHS + 1):
            rows.append({
                "vintage": vintage, "month_on_book": month,
                "cum_default_rate": (group["default_month"] <= month).mean()})
    return pd.DataFrame(rows)


def roll_rates(payments):
    """Where does a loan in each delinquency bucket go the next month?"""
    p = payments.sort_values(["loan_id", "month_on_book"]).copy()
    p["state"] = (p["days_past_due"] // 30).astype(int)
    p.loc[p["paid_off"] == 1, "state"] = 4
    p["next_state"] = p.groupby("loan_id")["state"].shift(-1)
    moves = p.dropna(subset=["next_state"])
    matrix = pd.crosstab(moves["state"], moves["next_state"].astype(int),
                         normalize="index")
    matrix = matrix.reindex(index=[0, 1, 2], columns=range(5), fill_value=0)
    matrix.index = STATE_NAMES[:3]
    matrix.columns = STATE_NAMES
    matrix.index.name = "from"
    return matrix.reset_index()


def vehicle_risk(df):
    """How often each vehicle class defaults, and how much is lost when it does.

    `rate_from_tier` gives every loan the default rate of its credit tier, so it shows
    what a class would do if only its borrowers' credit mattered.
    """
    tier_rate = df.groupby("credit_tier")[TARGET].transform("mean")
    return df.assign(rate_from_tier=tier_rate).groupby("vehicle_class").agg(
        avg_score=("credit_score", "mean"),
        default_rate=(TARGET, "mean"),
        rate_from_tier=("rate_from_tier", "mean"),
        ltv=("ltv", "mean"),
        ltv_at_default=("ltv_at_default", "mean"),
        lgd=("lgd", "mean"),
        avg_months_underwater=("months_underwater", "mean"),
    ).reset_index()


def save_heatmap(df, band, name):
    """Default rate and number of loans by credit tier and band."""
    tiers = [t for t in config.CREDIT_TIERS if t != "No Score"]
    grouped = df.groupby(["credit_tier", band], observed=False)[TARGET]
    save_table(grouped.mean().unstack().reindex(tiers).reset_index(),
               f"heatmap_{name}")
    save_table(grouped.size().unstack().reindex(tiers).reset_index(),
               f"heatmap_{name}_counts")


def stress_test(df, recoveries):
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


def save_segment_tables(df, payments):
    """Default, loss and return tables that need no model decisions."""
    for column in ["credit_tier", "vehicle_class", "borrower_segment",
                   "term_months", "trade_in", "vintage"]:
        table = segment_summary(df, column)
        if column == "credit_tier":
            table = (table.set_index(column).reindex(config.CREDIT_TIERS)
                     .dropna(how="all").reset_index())
        save_table(table, f"segment_{column}")
    save_table(segment_summary(df, ["credit_tier", "risk_band"]), "tier_by_risk_band")
    save_table(segment_summary(df, ["credit_tier", "trade_in"]), "tier_by_trade_in")
    save_heatmap(df, pd.cut(df["pti_ratio"], PTI_BINS, labels=PTI_LABELS), "pti")
    save_heatmap(df, "ltv_band", "ltv")
    save_table(vintage_curves(df), "vintage_curves")
    save_table(roll_rates(payments), "roll_rates")
    save_table(vehicle_risk(df), "vehicle_risk")


def analyze_pricing(df, test, payoff_factor):
    """Compare every APR with the loan's break-even APR."""
    names = ["Above break-even", "Up to 1 point below", "More than 1 point below"]
    group = pd.Categorical(np.select([test["reprice"], test["underpriced"]],
                                     [names[2], names[1]], names[0]), names)
    save_table(return_table(test.assign(group=group), ["group"]), "pricing_test")
    save_table(return_table(test, ["margin_band"]), "return_by_margin")
    save_table(return_table(test, ["condition"]), "pricing_by_condition")
    save_table(return_table(test, ["credit_tier", "condition"]),
               "pricing_by_tier_condition")
    save_table(funding_sensitivity(test), "funding_sensitivity")
    save_table(example_pair(test), "example_pair")

    # The remaining tables use every vintage, to get enough loans per group.
    save_table(return_table(df, ["ltv_band"]), "return_by_ltv")
    save_table(return_table(df, ["credit_tier", "ltv_band"]), "return_by_tier_ltv")
    high_ltv = df["ltv"] > LTV_BINS[-2]

    underpriced, reprice = test[test["underpriced"]], test[test["reprice"]]
    below, far_below = return_summary(underpriced), return_summary(reprice)
    priced_return = annual_return(test[~test["underpriced"]])
    shortfall = -underpriced["margin"] * underpriced["avg_balance_years"]
    new = underpriced["condition"] == "New"
    save_metrics("pricing", {
        "payoff_factor": payoff_factor.to_dict(),
        "underpriced_share": test["underpriced"].mean(),
        "underpriced_return": below["annual_return"],
        "underpriced_return_interval": [below["return_low"], below["return_high"]],
        "priced_return": priced_return,
        "reprice_loans": len(reprice),
        "reprice_share": len(reprice) / len(test),
        "reprice_return": far_below["annual_return"],
        "reprice_return_interval": [far_below["return_low"], far_below["return_high"]],
        "reprice_share_of_shortfall": (shortfall[underpriced["reprice"]].sum()
                                       / shortfall.sum()),
        "shortfall": shortfall.sum(),
        "new_share_of_underpriced": new.mean(),
        "high_ltv_loans": int(high_ltv.sum()),
        "high_ltv_old_debt_share":
            (df.loc[high_ltv, "trade_in"] == "Negative equity").mean(),
        "high_ltv_return": annual_return(df[high_ltv]),
        "other_ltv_return": annual_return(df[~high_ltv]),
    })
    print(f"  {test['underpriced'].mean():.1%} of 2024 loans underpriced: they returned "
          f"{below['annual_return']:+.1%} a year, the rest {priced_return:+.1%}")
    print(f"  {len(reprice) / len(test):.1%} by more than a point: "
          f"{far_below['annual_return']:+.1%} a year")


def analyze_cutoffs(train, test):
    """Choose cutoffs on the training vintages, then apply them to the test one."""
    cutoffs = np.round(np.arange(0.02, 0.805, 0.01), 2)
    train_curve, test_curve = cutoff_curve(train, cutoffs), cutoff_curve(test, cutoffs)
    best = float(train_curve.loc[train_curve["profit"].idxmax(), "cutoff"])
    at_best = test_curve.set_index("cutoff").loc[best]

    flag_cutoff = ks_threshold(train[TARGET], train["pd"])
    flagged = test["pd"] >= flag_cutoff
    defaulted = test[TARGET] == 1
    save_metrics("cutoff", {
        "best_cutoff": best,
        "test_approval_rate": at_best["approval_rate"],
        "test_profit": at_best["profit"],
        "test_profit_approve_all": test["profit"].sum(),
        "flag_cutoff": flag_cutoff,
        "flag_rate": flagged.mean(),
        "recall": flagged[defaulted].mean(),
        "precision": defaulted[flagged].mean(),
    })
    print(f"  best cutoff PD <= {best:.0%}, approval {at_best['approval_rate']:.1%}")


def analyze_losses(df, test, recoveries, loss_model):
    """Portfolio totals, the 2024 back-test and the stress test."""
    save_table(backtest_by_tier(test), "backtest_by_tier")
    stress, stress_totals = stress_test(df, recoveries)
    save_table(stress, "stress_test")
    loss_interval = bootstrap_interval(test[["net_loss"]],
                                       lambda sample: sample["net_loss"].sum())
    _, vintage_p_value, _, _ = chi2_contingency(pd.crosstab(df["vintage"], df[TARGET]))

    default_month, lgd_line = loss_model
    total, expected = df["loan_amount"].sum(), df["expected_loss"].sum()
    subprime = df[df["credit_tier"].isin(["Deep Subprime", "Subprime"])]
    by_condition = test.groupby("condition")
    save_metrics("portfolio", {
        "loans": len(df),
        "originations": total,
        "default_rate": df[TARGET].mean(),
        "defaults": int(df[TARGET].sum()),
        "avg_credit_score": df["credit_score"].mean(),
        "avg_apr": df["apr"].mean(),
        "avg_loan": df["loan_amount"].mean(),
        "expected_loss": expected,
        "el_rate": expected / total,
        "net_loss": df["net_loss"].sum(),
        "profit": df["profit"].sum(),
        "annual_return": annual_return(df),
        "avg_lgd": loss_given_default(recoveries).mean(),
        "lgd_per_10pt_ltv": lgd_line.coef_[0] / 10,
        "payments_before_default": default_month - MISSED_PAYMENTS,
        "subprime_share_of_originations": subprime["loan_amount"].sum() / total,
        "subprime_share_of_expected_loss": subprime["expected_loss"].sum() / expected,
        "test_predicted_loss": test["expected_loss"].sum(),
        "test_actual_loss": test["net_loss"].sum(),
        "test_actual_loss_interval": list(loss_interval),
        "test_annual_loss": {"All": annual_loss(test),
                             **{name: annual_loss(g) for name, g in by_condition}},
        "test_average_ltv": by_condition["ltv"].mean().to_dict(),
        "test_used_share_of_dollars": (by_condition["loan_amount"].sum()["Used"]
                                       / test["loan_amount"].sum()),
        "test_recent_car_share": (test["vehicle_age_years"] <= 3).mean(),
        "vintage_p_value": vintage_p_value,
        "stress_base_el": stress_totals["base_el"],
        "stress_el": stress_totals["stressed_el"],
        "stress_increase": stress_totals["stressed_el"] / stress_totals["base_el"] - 1,
    })
    print(f"  expected loss ${expected:,.0f} ({expected / total:.2%} of originations)")
    print(f"  2024 back-test: predicted ${test['expected_loss'].sum():,.0f}, "
          f"actual ${test['net_loss'].sum():,.0f}")


def main():
    df = load_processed("model_dataset").merge(
        load_processed("scores"), on="loan_id", validate="one_to_one")
    payments = pd.read_csv(config.RAW_DIR / "payments.csv")
    recoveries = pd.read_csv(config.RAW_DIR / "recoveries.csv")

    df, loss_model, payoff_factor = score_loans(df, payments, recoveries)
    train = df[df["vintage"] < config.TEST_VINTAGE]
    test = df[df["vintage"] == config.TEST_VINTAGE]

    save_segment_tables(df, payments)
    analyze_losses(df, test, recoveries, loss_model)
    analyze_pricing(df, test, payoff_factor)
    analyze_cutoffs(train, test)
    df.to_csv(config.PROCESSED_DIR / "loan_portfolio.csv", index=False)


if __name__ == "__main__":
    main()
