"""Statements the report and slides make in words must still be true.

Numbers are filled in automatically, but a sentence such as "loans priced below
break-even lose money" is typed by hand. If a change to the pipeline makes one
false, the test here fails and the text has to be rewritten.
"""

import pytest

from src import config
from src.results import load_results

pytestmark = pytest.mark.skipif(not config.METRICS_FILE.exists(),
                                reason="run python run_pipeline.py first")


@pytest.fixture(scope="module")
def r():
    return load_results()


def test_model_beats_the_credit_score_alone(r):
    low, _ = r.test["champion_vs"]["Credit score only"]
    assert low > 0


def test_curves_fix_part_of_the_super_prime_error(r):
    row = r.tables["linearity_check"].set_index("credit_tier").loc["Super Prime"]
    assert abs(row["curved"] - row["actual"]) < abs(row["straight"] - row["actual"])
    assert r.training["log_loss_curved"] < r.training["log_loss_straight"]


def test_default_rate_rises_as_tier_falls(r):
    scored = [t for t in config.CREDIT_TIERS if t != "No Score"]
    assert r.tiers.loc[scored, "default_rate"].is_monotonic_decreasing


def test_affordability_and_ltv_matter_within_a_tier(r):
    assert r.heat_pti.loc["Prime", "16%+"] > 1.5 * r.heat_pti.loc["Prime", "under 8%"]
    assert r.heat_ltv.loc["Subprime", "110%+"] > 1.5 * r.heat_ltv.loc["Subprime", "80-95%"]


def test_engineered_features_add_to_the_score(r):
    odds = r.tables["odds_ratios"].set_index("term")
    for name in ["ltv", "dti_ratio", "pti_ratio"]:
        assert odds.loc[name, "odds_ratio"] > 1 and odds.loc[name, "p_value"] < 0.05
    assert odds.loc["depreciation_rate", "p_value"] > 0.05


def test_vehicle_class_changes_loss_more_than_default(r):
    classes = r.tables["lgd_by_class"]
    segments = r.tables["segment_borrower_segment"]["default_rate"]
    class_range = classes["default_rate"].max() - classes["default_rate"].min()
    assert class_range < segments.max() - segments.min()
    assert classes["lgd"].max() - classes["lgd"].min() > 0.05
    assert r.portfolio["lgd_per_10pt_ltv"] > 0


def test_subprime_is_a_small_share_of_lending_and_a_large_share_of_loss(r):
    p = r.portfolio
    assert (p["subprime_share_of_expected_loss"]
            > 2 * p["subprime_share_of_originations"])


def test_tier_returns(r):
    returns = r.tiers["annual_return"]
    assert returns["Subprime"] > 0.02
    assert 0 < returns["Super Prime"] < 0.01
    bands = r.tables["tier_by_risk_band"]
    prime = bands[(bands["credit_tier"] == "Prime") & (bands["loans"] >= 30)]
    assert prime.sort_values("risk_band")["annual_return"].is_monotonic_decreasing


def test_underpriced_loans_lose_money(r):
    assert r.pricing["underpriced_return"] < 0 < r.pricing["priced_return"]


def test_pricing_not_declining_is_the_lever(r):
    assert r.cutoff["test_approval_rate"] > 0.95


def test_late_payment_is_a_strong_warning(r):
    e = r.early
    assert e["flagged_default_rate"] > 3 * e["clean_default_rate"]
    assert e["early"]["auc"] > e["origination"]["auc"]


def test_sixty_days_late_usually_ends_in_default(r):
    row = r.tables["roll_rates"].set_index("from").loc["60 DPD"]
    assert row["90+ (default)"] > row["Current"]


def test_scores_are_stable_between_vintages(r):
    assert r.test["psi"] < 0.10
