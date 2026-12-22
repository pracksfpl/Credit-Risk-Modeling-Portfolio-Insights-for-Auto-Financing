"""Statements the report and slides make in words must still be true.

Numbers are filled in automatically, but a sentence such as "loans priced below
break-even lose money" is typed by hand. If a change to the pipeline makes one
false, the test here fails and the text has to be rewritten.
"""

import pytest

from src import config
from src.results import (bands_for_tier, expected_inside_interval, leading_vintage,
                         load_results, lucky_results, underpriced_grid,
                         wins_over_design)
from src.robustness import REDRAWS

pytestmark = pytest.mark.skipif(not config.METRICS_FILE.exists(),
                                reason="run python run_pipeline.py first")


@pytest.fixture(scope="module")
def r():
    return load_results()


@pytest.mark.parametrize("other", ["Random Forest", "Credit score only"])
def test_logistic_regression_beats_the_others(r, other):
    assert r.champion_name == "Logistic Regression"
    low, _ = r.test["champion_vs"][other]
    assert low > 0


def test_2024_errors_are_within_the_margin_of_error(r):
    gap = abs(r.champion["mean_predicted"] - r.champion["actual_rate"])
    assert gap < r.test["calibration_margin"]
    low, high = r.portfolio["test_actual_loss_interval"]
    assert low < r.portfolio["test_predicted_loss"] < high


@pytest.mark.parametrize("name", ["logistic", "forest"])
def test_feature_ranking(r, name):
    table = r.tables[f"importance_{name}"]
    assert table["label"][0] == "Credit score"
    assert table["lowest"][0] > table["highest"][1]      # "by far"
    assert table["lowest"][1] < table["highest"][2]      # "the black lines overlap"


def test_curves_fix_part_of_the_super_prime_error(r):
    row = r.tables["linearity_check"].set_index("credit_tier").loc["Super Prime"]
    assert abs(row["curved"] - row["actual"]) < abs(row["straight"] - row["actual"])
    assert r.training["log_loss_curved"] < r.training["log_loss_straight"]


def test_default_rate_rises_as_tier_falls(r):
    scored = [t for t in config.CREDIT_TIERS if t != "No Score"]
    assert r.tiers.loc[scored, "default_rate"].is_monotonic_decreasing


def test_affordability_and_ltv_matter_within_a_tier(r):
    assert r.heat_pti.loc["Prime", "16%+"] > 1.5 * r.heat_pti.loc["Prime", "under 8%"]
    subprime = r.heat_ltv.loc["Subprime"]
    assert subprime["120%+"] > 1.3 * subprime["95-110%"]


def test_2022_loans_are_the_worst_vintage(r):
    worst, since = leading_vintage(r)
    assert worst == 2022 and since <= 18
    assert r.portfolio["vintage_p_value"] > 0.10     # "could be chance"


def test_simulation_is_close_to_published_figures(r):
    table = r.tables["benchmarks"].set_index("measure")
    share = table.index.str.endswith("share")
    for cars in ("new", "used"):
        simulated, published = table[f"{cars}_simulated"], table[f"{cars}_published"]
        assert (simulated - published).abs()[share].max() < 0.02
        assert (simulated / published - 1).abs()[~share].max() < 0.05
    # Fewer late loans than published, because mine are younger. But not far fewer.
    late = r.tables["benchmarks_late"]
    assert (late["simulated"] / late["published"]).between(0.7, 1).all()
    assert r.portfolio["test_average_ltv"]["New"] < 1.10    # Experian's averages
    assert r.portfolio["test_average_ltv"]["Used"] < 1.17


def test_engineered_features_add_to_the_score(r):
    odds = r.tables["odds_ratios"].set_index("term")
    for name in ["ltv", "dti_ratio", "pti_ratio"]:
        assert odds.loc[name, "odds_ratio"] > 1 and odds.loc[name, "p_value"] < 0.05
    assert odds.loc["depreciation_rate", "p_value"] > 0.05


def test_electric_cars_lose_value_fastest_and_pickups_slowest():
    first_year = {name: car["first_year"] for name, car in config.DEPRECIATION.items()}
    assert max(first_year, key=first_year.get) == "Electric"
    assert min(first_year, key=first_year.get) == "Pickup"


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


def test_loss_level_compared_with_ally(r):
    """Below the 2.16% Ally reported, and higher for used cars than for new ones."""
    loss = r.portfolio["test_annual_loss"]
    assert loss["New"] < loss["All"] < loss["Used"]
    assert 0.0108 < loss["All"] < 0.0216
    assert r.portfolio["test_used_share_of_dollars"] < 0.69


def test_funding_rates_cover_the_published_ones(r):
    """In 2024 US banks paid 2.61% for funding and consumer lenders 3.84%."""
    assert 0.0261 < config.COST_OF_FUNDS < 0.0384
    tried = r.tables["funding_sensitivity"]["cost_of_funds"]
    assert tried.min() < 0.0261 and tried.max() > 0.0384


def test_stress_case_matches_the_shocks_quoted():
    """Auto delinquency went from 3.42% to 4.57%, used-car prices fell 14.9%."""
    rise_in_odds = (0.0457 / (1 - 0.0457)) / (0.0342 / (1 - 0.0342))
    assert config.STRESS_ODDS_MULTIPLIER == pytest.approx(rise_in_odds, abs=0.01)
    assert config.STRESS_PRICE_SHOCK == pytest.approx(0.149, abs=0.005)


def test_tier_returns(r):
    returns = r.tiers["annual_return"]
    assert returns["Subprime"] > 0.02
    assert 0 < returns["Super Prime"] < 0.01
    assert bands_for_tier(r, "Prime")["annual_return"].is_monotonic_decreasing


def test_underpriced_loans_lose_money(r):
    low, high = r.pricing["underpriced_return_interval"]
    assert r.pricing["underpriced_return"] < 0 < r.pricing["priced_return"]
    assert low < 0 <= high < 0.005      # "just reaches zero"
    above, below = r.tables["pricing_test"].to_dict("records")
    assert above["avg_apr"] > above["avg_break_even_apr"]
    assert below["avg_apr"] < below["avg_break_even_apr"]


def test_defaulting_loans_stop_paying_halfway(r):
    """The break-even APR assumes this."""
    share = r.portfolio["payments_before_default"] / config.PERFORMANCE_MONTHS
    assert share == pytest.approx(0.5, abs=0.05)


def test_2022_loans_had_lower_rates_and_more_underpricing(r):
    years = r.tables["segment_vintage"].set_index("vintage")
    assert years["avg_apr"].idxmin() == years["underpriced_share"].idxmax() == 2022
    assert years["underpriced_share"].idxmin() == config.TEST_VINTAGE


def test_realized_returns_follow_the_expected_ones(r):
    table = r.tables["return_by_margin"]
    assert table["annual_return"].is_monotonic_increasing
    inside, groups = expected_inside_interval(r)
    assert inside >= groups - 1
    # "Loans less than a point short roughly broke even. Most of the loss came from
    # the loans that were further below."
    assert table["return_low"][1] < 0 < table["return_high"][1]
    assert table["profit"][0] < table["profit"][1] < 0


def test_most_underpriced_loans_are_new_cars(r):
    cars = r.tables["pricing_by_condition"].set_index("condition")
    assert cars.loc["New", "loans"] < cars.loc["Used", "loans"]
    assert r.pricing["new_share_of_underpriced"] > 0.5
    assert r.pricing["new_share_of_shortfall"] > 0.5
    assert underpriced_grid(r).loc["Super Prime", "New"] > 0.4


def test_apr_ignores_loan_to_value_but_break_even_does_not(r):
    table = r.tables["return_by_tier_ltv"]
    for tier, rise in [("Prime", 0.015), ("Subprime", 0.05)]:
        rows = table[table["credit_tier"] == tier]
        assert rows["avg_apr"].max() - rows["avg_apr"].min() < 0.005
        assert rows["avg_break_even_apr"].is_monotonic_increasing
        change = rows["avg_break_even_apr"].iloc[-1] - rows["avg_break_even_apr"].iloc[0]
        assert change > rise
    # The advice is to act above 120%, not 110%.
    bands = r.tables["return_by_ltv"].set_index("ltv_band")
    assert bands.loc["120%+", "return_high"] < bands.loc["110-120%", "return_low"]
    assert bands.loc["110-120%", "return_low"] > 0


def test_pricing_pattern_holds_at_every_funding_cost(r):
    table = r.tables["funding_sensitivity"]
    assert (table["annual_return"] < 0).all()
    assert (table["return_high"] < 0).tolist() == [False, False, True, True]
    assert table["loans"].is_monotonic_increasing
    assert (table["priced_return"] > 0).all()
    assert (table["new_car_share"] > 0.5).all()
    # The row for the assumed rate must repeat the main result.
    main = table.set_index("cost_of_funds").loc[config.COST_OF_FUNDS]
    assert main["underpriced_share"] == pytest.approx(
        r.pricing["underpriced_share"], rel=1e-4)


def test_longer_loans_carry_more_risk(r):
    terms = r.tables["segment_term_months"].set_index("term_months")
    assert terms.loc[84, "default_rate"] > 1.2 * terms.loc[36, "default_rate"]
    assert terms.loc[84, "el_rate"] > terms.loc[36, "el_rate"]
    assert terms["avg_score"].is_monotonic_decreasing


def test_example_loans_have_one_rate_and_opposite_margins(r):
    low, high = (row for _, row in r.tables["example_pair"].iterrows())
    assert low["apr"] == pytest.approx(high["apr"], abs=0.0005)
    assert low["apr"] > low["break_even_apr"]
    assert high["apr"] < high["break_even_apr"]


def test_pricing_not_declining_is_the_lever(r):
    assert r.cutoff["test_approval_rate"] > 0.95


def test_late_payment_is_a_strong_warning(r):
    e = r.early
    assert e["flagged_default_rate"] > 3 * e["clean_default_rate"]
    assert e["auc_gain"][0] > 0


def test_sixty_days_late_usually_ends_in_default(r):
    row = r.tables["roll_rates"].set_index("from").loc["60 DPD"]
    assert row["90+ (default)"] > row["Current"]


def test_fair_lending_statements(r):
    ages, fair = r.tables["fair_lending_age"], r.fairness
    error = (ages["predicted_default"] - ages["actual_default"]).abs()
    assert (error <= ages["margin"]).all()
    assert ages["approved"].min() > 0.95
    # Bands run from youngest to oldest: reviews fall with age, repricing rises.
    assert ages["not_reviewed"].is_monotonic_increasing
    assert ages["not_repriced"].is_monotonic_decreasing
    assert ages["not_reviewed_ratio"].iloc[0] < 0.80 < ages["not_repriced_ratio"].min()
    assert fair["auc_without"] > fair["auc_with"] - 0.001   # "nothing was lost"
    cv = r.tables["cv_results"].set_index(["stage", "model"])["cv_auc"]
    assert fair["auc_without"] == pytest.approx(
        cv["origination", "Logistic Regression"], abs=1e-4)
    retired = r.tables["odds_ratios"].set_index("term").loc["employment_type_Retired"]
    assert retired["odds_ratio"] < 1 and retired["p_value"] > 0.05


@pytest.fixture
def redraws(r):
    return r.tables["robustness_draws"].iloc[1:]


def test_first_draw_repeats_the_main_results(r):
    here = r.redraws["here"]
    for name, value in {
            "auc": r.champion["auc"],
            "underpriced_return": r.pricing["underpriced_return"],
            "high_ltv_return": r.pricing["high_ltv_return"],
            "late_payer_default_rate": r.early["flagged_default_rate"],
            "electric_lgd_gap": r.lgd["Electric"] - r.lgd["Pickup"]}.items():
        assert here[name] == pytest.approx(value, rel=1e-3), name


def test_engineered_features_help_a_little(r):
    gain = r.redraws.loc["auc"] - r.redraws.loc["auc_dollar_amounts"]
    assert gain["here"] > 0 and 0 < gain["average"] < 0.01
    assert wins_over_design(r, "auc_dollar_amounts") >= 0.7 * REDRAWS
    assert wins_over_design(r, "auc_plain") >= 0.8 * REDRAWS


def test_results_hold_without_hindsight(r, redraws):
    here, average = r.redraws["here"], r.redraws["average"]
    defaults = r.training["train_loans"] * r.training["train_default_rate"]
    assert here["known_defaults"] < defaults / 2
    for column in (here, average):       # "ranks loans nearly as well"
        assert 0 < column["auc"] - column["known_auc"] < 0.01
    assert here["known_priced_return"] > 0.02
    # "The check does not depend on hindsight. The loss forecast gets a little worse."
    assert here["known_underpriced_return"] < 0
    assert (redraws["known_underpriced_return"] < 0).mean() >= 0.8
    assert average["known_loss_ratio"] > average["loss_ratio"] > 1


def test_conclusions_hold_in_every_redraw(r, redraws):
    assert len(redraws) == REDRAWS
    assert (redraws["lead_over_score"] > 0).all()
    lead = r.redraws.loc["lead_over_score"]
    assert lead["here"] > lead["average"]        # "won every time, but by less"
    assert (redraws["lead_over_forest"] > 0).mean() > 0.7
    assert (redraws["underpriced_return"] < 0).all()
    assert (redraws["high_ltv_return"] < redraws["other_ltv_return"] - 0.01).all()
    assert (redraws["worst_vintage"] == 2022).mean() > 0.6
    assert (redraws["electric_lgd_gap"] > 0).all()
    # "Predicted loss usually runs high."
    assert (redraws["loss_ratio"] > 1).mean() >= 0.8
    # "Close to the bootstrap interval in section 6."
    auc = r.redraws.loc["auc"]
    assert auc["lowest"] == pytest.approx(r.champion["auc_ci_low"], abs=0.015)
    assert auc["highest"] == pytest.approx(r.champion["auc_ci_high"], abs=0.015)


def test_there_are_lucky_results_to_list(r):
    """Sections 7 and 11 and the redraw slide introduce these lists in words."""
    names = [name for name, _, _ in lucky_results(r)]
    assert "AUC lead over the credit score alone" in names
    assert any(name.startswith("Odds ratio") for name in names)


def test_scores_are_stable_between_vintages(r):
    assert r.test["psi"] < 0.10
