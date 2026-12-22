"""Load every result once, for the report and the slides.

Both documents read from here, so a number cannot say one thing in the report
and another in the presentation.
"""

from functools import partial
from types import SimpleNamespace

import pandas as pd

from src import config, finance
from src.utils import load_metrics, load_table

TABLES = [
    "cv_results", "deciles", "odds_ratios", "vif",
    "importance_logistic", "importance_forest",
    "segment_credit_tier", "segment_borrower_segment", "segment_vehicle_class",
    "segment_term_months", "segment_trade_in", "segment_vintage",
    "heatmap_pti", "heatmap_pti_counts",
    "heatmap_ltv", "heatmap_ltv_counts", "roll_rates", "vehicle_risk",
    "linearity_check", "backtest_by_tier", "pricing_test", "return_by_margin",
    "pricing_by_condition", "pricing_by_tier_condition", "return_by_ltv",
    "return_by_tier_ltv", "funding_sensitivity", "example_pair",
    "stress_test", "tier_by_risk_band", "tier_by_trade_in", "vintage_curves",
    "benchmarks", "benchmarks_by_tier", "benchmarks_by_car_age", "benchmarks_trade_in",
    "benchmarks_performance", "depreciation_guide", "fair_lending_age",
    "robustness_draws", "steady_prices",
]
MIN_LOANS = 100   # rates based on fewer loans than this are not reported


def pct(value, digits=1):
    return "n/a" if pd.isna(value) else f"{value * 100:.{digits}f}%"


def signed_pct(value, digits=1):
    return f"{value * 100:+z.{digits}f}%"     # z avoids "-0.0%"


def points(value):
    """The difference between two percentages, such as '+0.3' points."""
    return f"{value * 100:+z.1f}"


def auc_gap(value):
    """The difference between two AUCs, such as '+0.019'."""
    return f"{value:+.3f}".replace("-0.000", "0.000")


def return_with_interval(row):
    """'+1.2% (+0.9% to +1.5%)' for one row of a return table."""
    return (f"{signed_pct(row.annual_return)} "
            f"({signed_pct(row.return_low)} to {signed_pct(row.return_high)})")


def money(value):
    """$1,234 / $12.3K / $4.5M, with the sign in front of the dollar."""
    sign = "-" if value < 0 else ""
    value = abs(value)
    if value >= 1e6:
        return f"{sign}${value / 1e6:,.1f}M"
    if value >= 1e4:
        return f"{sign}${value / 1e3:,.0f}K"
    return f"{sign}${value:,.0f}"


def count(value):
    return f"{int(round(value)):,}"


def join_words(words):
    """['a', 'b', 'c'] -> 'a, b and c'"""
    words = list(words)
    return " and ".join([", ".join(words[:-1]), words[-1]] if words[1:] else words)


def heatmap(tables, name):
    """Default rates by tier and band, blank where there are too few loans."""
    rates = tables[f"heatmap_{name}"].set_index("credit_tier")
    counts = tables[f"heatmap_{name}_counts"].set_index("credit_tier")
    return rates.where(counts >= MIN_LOANS)


def load_results():
    metrics = load_metrics()
    tables = {name: load_table(name) for name in TABLES}
    champion = metrics["training"]["champion"]
    models = metrics["test"]["models"]
    redraws = redraw_summary(tables["robustness_draws"])
    name = metrics["training"]["champion_name"]
    return SimpleNamespace(
        metrics=metrics,
        tables=tables,
        training=metrics["training"],
        test=metrics["test"],
        early=metrics["early_warning"],
        portfolio=metrics["portfolio"],
        pricing=metrics["pricing"],
        fairness=metrics["fair_lending"],
        cutoff=metrics["cutoff"],
        actions=metrics["actions"],
        champion_name=name,
        champion=models[name],
        benchmark=models["Credit score only"],
        importance=tables[f"importance_{champion}"],
        tiers=tables["segment_credit_tier"].set_index("credit_tier"),
        vehicles=tables["vehicle_risk"].set_index("vehicle_class"),
        heat_pti=heatmap(tables, "pti"),
        heat_ltv=heatmap(tables, "ltv"),
        odds=significant_effects(tables["odds_ratios"], redraws),
        redraws=redraws,
        price_change=used_car_price_changes(),
        steady=tables["steady_prices"].mean(),
        author=config.AUTHOR,
    )


def used_car_price_changes():
    """Average change in used-car prices over the two years after a loan, by the year in
    which the loan was made."""
    prices = finance.used_car_prices()
    change = prices.shift(-config.PERFORMANCE_MONTHS) / prices - 1
    return change.dropna().groupby(lambda month: month.year).mean()


def redraw_summary(draws):
    """This report's value of each result, with its average and range over the
    redraws. The first row of `draws` is the portfolio used in this report."""
    draws = draws.set_index("seed")
    redraws = draws.iloc[1:]
    return pd.DataFrame({"here": draws.iloc[0], "average": redraws.mean(),
                         "lowest": redraws.min(), "highest": redraws.max()})


def significant_effects(odds, redraws, level=0.05):
    """Effects with p below `level`, strongest first in either direction.

    `average` is the mean odds ratio over the redraws, and `typical` says whether
    this report's estimate falls inside their range.
    """
    keep = odds[odds["p_value"] < level]
    strength = keep["odds_ratio"].where(keep["odds_ratio"] >= 1, 1 / keep["odds_ratio"])
    again = redraws.loc["odds_" + keep["term"]].set_index(keep.index)
    return keep.assign(
        strength=strength, average=again["average"],
        typical=keep["odds_ratio"].between(again["lowest"], again["highest"]),
    ).sort_values("strength", ascending=False)


def redraw_rows(results):
    """[result, this report, average, lowest to highest] as text, by result."""
    whole = partial(pct, digits=0)
    formats = {
        "auc": ("AUC", "{:.3f}".format),
        "lead_over_score": ("AUC lead over the credit score alone", auc_gap),
        "lead_over_forest": ("AUC lead over the random forest", auc_gap),
        "default_rate_error": ("Predicted minus actual default rate (points)", points),
        "loss_ratio": ("Predicted loss as a share of actual loss", whole),
        "underpriced_share": ("Loans priced below break-even", pct),
        "priced_return": ("Return on loans above break-even", signed_pct),
        "underpriced_return": ("Return on all loans below break-even", signed_pct),
        "reprice_return": ("Return on loans more than 1 point below", signed_pct),
        "known_reprice_return": ("Same, with January 2024 knowledge only", signed_pct),
        "high_ltv_return": ("Return above 120% loan-to-value", signed_pct),
        "other_ltv_return": ("Return up to 120% loan-to-value", signed_pct),
        "late_payer_default_rate": ("Default rate after an early late payment", whole),
        "early_warning_gain": ("AUC gain from six months of payments", auc_gap),
        "electric_lgd_gap": ("Loss given default, electric minus pickup (points)",
                             points),
    }
    rows = {}
    for name, (label, show) in formats.items():
        row = results.redraws.loc[name]
        rows[name] = [label, show(row["here"]), show(row["average"]),
                      f"{show(row['lowest'])} to {show(row['highest'])}"]
    return rows


def in_redraws(results, condition):
    """How often a condition such as "loss_ratio > 1" holds: "all 20" or "19 of 20"."""
    redraws = results.tables["robustness_draws"].iloc[1:]
    times, total = len(redraws.query(condition)), len(redraws)
    return f"all {total}" if times == total else f"{times} of {total}"


def bands_for_tier(results, tier):
    """Results by model risk band within one credit tier, lowest risk first."""
    bands = results.tables["tier_by_risk_band"]
    keep = (bands["credit_tier"] == tier) & (bands["loans"] >= MIN_LOANS)
    return bands[keep].sort_values("risk_band")


def benchmark_rows(results):
    """Measure, then simulated and published for new cars and for used cars."""
    show = {"dollars": lambda v: f"${v:,.0f}", "percent": pct,
            "rate": partial(pct, digits=2), "months": "{:.1f}".format,
            "score": "{:.0f}".format}
    return [[row.measure] + [show[row.unit](value) for value in (
                row.new_simulated, row.new_published,
                row.used_simulated, row.used_published)]
            for row in results.tables["benchmarks"].itertuples()]


def performance_rows(results):
    """Measure, simulated, published and source, for what happens after booking."""
    show = {"dollars": lambda v: f"${v:,.0f}", "times": "{:.1f} times".format,
            "percent": lambda v: pct(v, 0 if v > 0.1 else 2)}
    return [[row.measure, show[row.unit](row.simulated), show[row.unit](row.published),
             row.source] for row in results.tables["benchmarks_performance"].itertuples()]


def underpriced_grid(results):
    """Share of 2024 loans priced below break-even, by tier and new/used.

    Only tiers with enough loans of both kinds are shown.
    """
    table = results.tables["pricing_by_tier_condition"]
    cells = {c: table.pivot(index="credit_tier", columns="condition", values=c)
             for c in ("loans", "underpriced_share")}
    enough = (cells["loans"] >= MIN_LOANS).all(axis=1)
    order = [t for t in config.CREDIT_TIERS if enough.get(t, False)]
    return cells["underpriced_share"].loc[order]
