"""Load every result once, for the report and the slides.

Both documents read from here, so a number cannot say one thing in the report
and another in the presentation.
"""

from types import SimpleNamespace

from src import config
from src.utils import load_metrics, load_table

TABLES = [
    "cv_results", "test_metrics", "deciles", "odds_ratios", "vif",
    "importance_logistic", "importance_forest", "importance_early",
    "segment_credit_tier", "segment_borrower_segment", "segment_vehicle_class",
    "segment_vintage", "segment_condition", "heatmap_pti", "heatmap_ltv",
    "roll_rates", "lgd_by_class", "underwater_by_class", "pricing_test",
    "stress_test", "tier_by_risk_band", "cutoff_test", "vintage_curves",
]


def pct(value, digits=1):
    return f"{value * 100:.{digits}f}%"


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
        heat_pti=tables["heatmap_pti"].set_index("credit_tier"),
        heat_ltv=tables["heatmap_ltv"].set_index("credit_tier"),
        author=config.AUTHOR,
    )


def gap_is_meaningful(results, model_name):
    """True when the 95% interval for (champion - model) excludes zero."""
    low, high = results.test["champion_vs"][model_name]
    return low > 0 or high < 0
