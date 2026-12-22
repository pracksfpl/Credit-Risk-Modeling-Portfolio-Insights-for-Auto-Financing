"""Apply the model to the whole portfolio and save every table the report uses.

* Default, loss and return by segment, vintage curves and roll rates
* Expected loss, the 2024 back-test and a stress test  (src/losses.py)
* Pricing, decline rules and what the advice is worth  (src/pricing.py)
"""

import joblib
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.metrics import roc_curve

from src import config
from src.features import TARGET
from src.losses import (MISSED_PAYMENTS, backtest_by_tier, expected_loss,
                        fit_loss_model, loss_given_default, stress_test)
from src.pricing import (annual_loss, annual_return, break_even_apr, charge_break_even,
                         cutoff_curve, example_pair, funding_sensitivity,
                         realized_economics, return_summary, return_table,
                         scheduled_balance_years)
from src.utils import (bootstrap_interval, load_metrics, load_processed, save_metrics,
                       save_table)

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
# Tables by segment and over time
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


# ---------------------------------------------------------------------------
# Losses, pricing and decisions
# ---------------------------------------------------------------------------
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


def ks_threshold(y, p):
    """Cutoff that best separates defaulters from non-defaulters."""
    false_pos, true_pos, thresholds = roc_curve(y, p)
    return float(thresholds[np.argmax(true_pos - false_pos)])


def analyze_cutoffs(train, test):
    """Choose cutoffs on the training vintages, then apply them to the test one."""
    train_curve, test_curve = cutoff_curve(train), cutoff_curve(test)
    best = float(train_curve.loc[train_curve["profit"].idxmax(), "cutoff"])
    at_best = test_curve.set_index("cutoff").loc[best]

    flag_cutoff = ks_threshold(train[TARGET], train["pd"])
    flagged = test["pd"] >= flag_cutoff
    defaulted = test[TARGET] == 1
    save_metrics("cutoff", {
        "best_cutoff": best,
        "test_approval_rate": at_best["approval_rate"],
        "test_declined": int((test["pd"] > best).sum()),
        "test_gain": at_best["profit"] - test["profit"].sum(),
        "best_gain_with_hindsight": test_curve["profit"].max() - test["profit"].sum(),
        "flag_cutoff": flag_cutoff,
        "flag_rate": flagged.mean(),
        "recall": flagged[defaulted].mean(),
        "precision": defaulted[flagged].mean(),
    })
    print(f"  best cutoff PD <= {best:.0%}, approval {at_best['approval_rate']:.1%}")


def analyze_actions(test, model):
    """What acting on badly priced loans and early late payments would be worth."""
    now = test[test["reprice"]]
    raised = charge_break_even(now, model)
    late = test[(test["open_after_early_window"] == 1) & (test["early_late_months"] > 0)]
    save_metrics("actions", {
        "total_profit": test["profit"].sum(),
        "reprice_profit": now["profit"].sum(),
        "payment_now": now["monthly_payment"].mean(),
        "payment_at_break_even": raised["monthly_payment"].mean(),
        "pd_now": now["pd"].mean(),
        "pd_at_break_even": raised["pd"].mean(),
        "over_limit": int(raised["over_limit"].sum()),
        "late_payers": len(late),
        "late_payer_loss": late["net_loss"].sum(),
    })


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
    champion = load_metrics()["training"]["champion"]
    analyze_actions(test, joblib.load(config.MODEL_DIR / f"origination_{champion}.joblib"))
    df.to_csv(config.PROCESSED_DIR / "loan_portfolio.csv", index=False)


if __name__ == "__main__":
    main()
