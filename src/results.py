"""Load every result once, for the report and the slides.

Both documents read from here, so a number cannot say one thing in the report
and another in the presentation.
"""

from types import SimpleNamespace

import pandas as pd

from src import config
from src.utils import load_metrics, load_table

TABLES = [
    "cv_results", "deciles", "odds_ratios", "vif",
    "importance_logistic", "importance_forest", "importance_early",
    "segment_credit_tier", "segment_borrower_segment", "segment_vehicle_class",
    "segment_term_months", "segment_vintage", "heatmap_pti", "heatmap_pti_counts",
    "heatmap_ltv", "heatmap_ltv_counts", "roll_rates", "lgd_by_class",
    "linearity_check", "backtest_by_tier", "pricing_test", "return_by_margin",
    "pricing_by_condition", "pricing_by_tier_condition", "underpriced_by_condition",
    "return_by_ltv", "return_by_tier_ltv", "funding_sensitivity", "example_pair",
    "stress_test", "tier_by_risk_band", "cutoff_test", "vintage_curves",
    "benchmarks", "fair_lending_age",
]
MIN_LOANS = 100   # rates based on fewer loans than this are not reported


def pct(value, digits=1):
    return "n/a" if pd.isna(value) else f"{value * 100:.{digits}f}%"


def signed_pct(value, digits=1):
    return f"{value * 100:+.{digits}f}%"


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
    name = metrics["training"]["champion_name"]
    other = ("Random Forest" if name == "Logistic Regression"
             else "Logistic Regression")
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
        champion_name=name,
        other_name=other,
        champion=models[name],
        other=models[other],
        benchmark=models["Credit score only"],
        importance=tables[f"importance_{champion}"],
        tiers=tables["segment_credit_tier"].set_index("credit_tier"),
        lgd=tables["lgd_by_class"].set_index("vehicle_class")["lgd"],
        heat_pti=heatmap(tables, "pti"),
        heat_ltv=heatmap(tables, "ltv"),
        odds=significant_effects(tables["odds_ratios"]),
        author=config.AUTHOR,
    )


def significant_effects(odds, level=0.05):
    """Effects with p below `level`, strongest first in either direction."""
    keep = odds[odds["p_value"] < level]
    strength = keep["odds_ratio"].where(keep["odds_ratio"] >= 1, 1 / keep["odds_ratio"])
    return keep.assign(strength=strength).sort_values("strength", ascending=False)


def bands_for_tier(results, tier):
    """Results by model risk band within one credit tier, lowest risk first."""
    bands = results.tables["tier_by_risk_band"]
    keep = (bands["credit_tier"] == tier) & (bands["loans"] >= MIN_LOANS)
    return bands[keep].sort_values("risk_band")


def benchmark_rows(results):
    """[measure, simulated, published, reference] with the figures as text."""
    show = {"dollars": lambda v: f"${v:,.0f}", "percent": pct,
            "whole percent": lambda v: pct(v, 0)}
    return [[row.measure, show[row.unit](row.simulated),
             show[row.unit](row.published), f"[{row.reference}]"]
            for row in results.tables["benchmarks"].itertuples()]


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


def expected_inside_interval(results):
    """In how many margin groups the realized interval covers the expected return."""
    table = results.tables["return_by_margin"]
    inside = table["expected_return"].between(table["return_low"], table["return_high"])
    return int(inside.sum()), len(table)


def leading_vintage(results):
    """The vintage with the highest final default rate, and since which month."""
    curves = results.tables["vintage_curves"].pivot(
        index="month_on_book", columns="vintage", values="cum_default_rate")
    worst = curves.iloc[-1].idxmax()
    ahead = curves[worst] > curves.drop(columns=worst).max(axis=1)
    return worst, int(ahead[~ahead].index.max()) + 1


def gap_is_meaningful(results, model_name):
    """True when the 95% interval for (champion - model) excludes zero."""
    low, high = results.test["champion_vs"][model_name]
    return low > 0 or high < 0
