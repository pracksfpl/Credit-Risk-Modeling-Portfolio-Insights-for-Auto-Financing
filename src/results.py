"""Load every result once, for the report and the slides.

Both documents read from here, so a number cannot say one thing in the report
and another in the presentation.
"""

from types import SimpleNamespace

import pandas as pd

from src import config
from src.utils import load_metrics, load_table

TABLES = [
    "cv_results", "test_metrics", "deciles", "odds_ratios", "vif",
    "importance_logistic", "importance_forest", "importance_early",
    "segment_credit_tier", "segment_borrower_segment", "segment_vehicle_class",
    "segment_vintage", "segment_condition", "heatmap_pti", "heatmap_pti_counts",
    "heatmap_ltv", "heatmap_ltv_counts", "roll_rates", "lgd_by_class",
    "underwater_by_class", "linearity_check", "backtest_by_tier", "pricing_test",
    "stress_test", "tier_by_risk_band", "cutoff_test", "vintage_curves",
]
MIN_LOANS = 30   # rates based on fewer loans than this are not reported


def pct(value, digits=1):
    return "n/a" if pd.isna(value) else f"{value * 100:.{digits}f}%"


def signed_pct(value, digits=1):
    return f"{value * 100:+.{digits}f}%"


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


def gap_is_meaningful(results, model_name):
    """True when the 95% interval for (champion - model) excludes zero."""
    low, high = results.test["champion_vs"][model_name]
    return low > 0 or high < 0
