"""Statements the report and slides make in words must still be true.

Numbers are filled in automatically, but a sentence such as "loans priced below
break-even lose money" is typed by hand. If a change to the pipeline makes one
false, the test here fails and the text has to be rewritten.
"""

import pytest

from src import config
from src.generate_data import PAYOFF_RATE
from src.results import (bands_for_tier, in_redraws, leading_vintage, load_results,
                         underpriced_grid)
from src.robustness import REDRAWS
from src.utils import load_processed

pytestmark = pytest.mark.skipif(not config.METRICS_FILE.exists(),
                                reason="run python run_pipeline.py first")


@pytest.fixture(scope="module")
def r():
    return load_results()


@pytest.fixture
def redraws(r):
    """The 20 new random portfolios. The first row of the table is this report's own."""
    return r.tables["robustness_draws"].iloc[1:]


def test_logistic_regression_beats_the_score_and_ties_with_the_forest(r):
    assert r.champion_name == "Logistic Regression"
    assert r.test["champion_vs"]["Credit score only"][0] > 0
    low, high = r.test["champion_vs"]["Random Forest"]
    assert low < 0 < high < 0.02     # "too small to be sure of"


def test_2024_errors_are_within_the_margin_of_error(r):
    gap = abs(r.champion["mean_predicted"] - r.champion["actual_rate"])
    assert gap < r.test["calibration_margin"]
    low, high = r.portfolio["test_actual_loss_interval"]
    predicted = r.portfolio["test_predicted_loss"]
    assert low < predicted < high
    assert (predicted - low) / (high - low) > 0.8     # "at the top of the margin"


@pytest.mark.parametrize("name", ["logistic", "forest"])
def test_feature_ranking(r, name):
    table = r.tables[f"importance_{name}"]
    assert list(table["label"].head(3)) == ["Credit score", "Debt-to-income",
                                            "Payment-to-income"]
    assert table["lowest"][0] > table["highest"][1]      # "by far"
    # "The black lines of the smaller effects overlap."
    assert all(table["lowest"][i] < table["highest"][i + 1] for i in range(2, 9))


def test_curves_fix_part_of_the_super_prime_error(r):
    row = r.tables["linearity_check"].set_index("credit_tier").loc["Super Prime"]
    assert abs(row["curved"] - row["actual"]) < abs(row["straight"] - row["actual"])
    assert r.training["log_loss_curved"] < r.training["log_loss_straight"]


def test_default_rate_rises_as_tier_falls(r):
    scored = [t for t in config.CREDIT_TIERS if t != "No Score"]
    assert r.tiers.loc[scored, "default_rate"].is_monotonic_decreasing


def test_credit_tier_separates_risk_best(r):
    spread = {name: rates.max() - rates.min() for name, rates in {
        "tier": r.tiers["default_rate"],
        "segment": r.tables["segment_borrower_segment"]["default_rate"],
        "vehicle": r.vehicles["default_rate"]}.items()}
    assert spread["tier"] > 3 * max(spread["segment"], spread["vehicle"])


def test_affordability_and_ltv_matter_within_a_tier(r):
    assert r.heat_pti.loc["Prime", "16%+"] > 1.5 * r.heat_pti.loc["Prime", "under 8%"]
    subprime = r.heat_ltv.loc["Subprime"]
    assert subprime["120%+"] > 1.3 * subprime["95-110%"]


def test_2022_loans_are_the_worst_vintage(r, redraws):
    worst, since = leading_vintage(r)
    assert worst == 2022 and since <= 20
    # "Not quite enough to prove the difference", but it repeats in the redraws.
    assert 0.05 < r.portfolio["vintage_p_value"] < 0.10
    assert (redraws["worst_vintage"] == 2022).mean() > 0.8


def test_simulation_is_close_to_published_figures(r):
    table = r.tables["benchmarks"].set_index("measure")
    share = table.index.str.endswith("share")
    for cars in ("new", "used"):
        simulated, published = table[f"{cars}_simulated"], table[f"{cars}_published"]
        assert (simulated - published).abs()[share].max() < 0.03
        assert (simulated / published - 1).abs()[~share].max() < 0.05
    later = r.tables["benchmarks_performance"].set_index("measure")
    ratio = later["simulated"] / later["published"]
    assert ratio.between(0.8, 1.3).all()
    assert ratio["Average debt left after the car is sold"] > 1    # "more debt is left"
    assert PAYOFF_RATE["New"] == PAYOFF_RATE["Used"] / 2
    assert r.portfolio["test_average_ltv"]["New"] < 1.10    # Experian's averages
    assert r.portfolio["test_average_ltv"]["Used"] < 1.17


def test_engineered_features_add_to_the_score(r):
    odds = r.tables["odds_ratios"].set_index("term")
    for name in ["ltv", "dti_ratio", "pti_ratio"]:
        assert odds.loc[name, "odds_ratio"] > 1 and odds.loc[name, "p_value"] < 0.05
    assert odds.loc["depreciation_rate", "p_value"] > 0.05


def test_depreciation_guide_follows_the_two_studies(r):
    guide = r.tables["depreciation_guide"].set_index("vehicle_class")
    gap = (guide["five_years"] - guide["published"]).abs()
    assert gap[["Electric", "SUV", "Pickup"]].max() < 0.005    # iSeeCars, by class
    assert gap["Average of my loans"] < 0.015                  # and for all cars
    # Yearly losses by age from the Bureau of Labor Statistics: new, 1-6 and 7-10 years.
    assert config.FIRST_YEAR_FACTOR == pytest.approx(0.239 / 0.124, abs=0.1)
    assert config.OLD_CAR_FACTOR == pytest.approx(0.076 / 0.124, abs=0.05)


def test_credit_tier_explains_the_gaps_between_vehicle_classes(r):
    vehicles, rate = r.vehicles, r.vehicles["default_rate"]
    assert (rate - vehicles["rate_from_tier"]).abs().max() < 0.01
    assert rate[["Compact", "Sedan"]].min() > 2 * rate["SUV"]
    assert set(vehicles["avg_score"].nsmallest(2).index) == {"Compact", "Sedan"}


def test_depreciation_changes_the_loss_after_a_default(r):
    vehicles = r.vehicles
    assert vehicles["ltv"].idxmin() == "Electric"
    assert vehicles["ltv_at_default"].idxmax() == vehicles["lgd"].idxmax() == "Electric"
    assert vehicles["lgd"].idxmin() == "Pickup"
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
    assert returns.idxmax() == "Subprime"
    assert 0 < returns["Super Prime"] < 0.01
    assert bands_for_tier(r, "Prime")["annual_return"].is_monotonic_decreasing


def test_loans_priced_far_below_break_even_lose_money(r):
    pr = r.pricing
    above, just_below, far_below = r.tables["pricing_test"].to_dict("records")
    assert above["return_low"] > 0
    assert just_below["return_low"] < 0 < just_below["return_high"]     # "about even"
    assert abs(just_below["annual_return"]) < 0.005
    assert far_below["return_high"] < 0
    assert pr["reprice_return_interval"] == pytest.approx(
        [far_below["return_low"], far_below["return_high"]], rel=1e-4)
    assert pr["underpriced_return_interval"][1] < 0
    # "They are the ones to fix first."
    assert pr["reprice_share"] < pr["underpriced_share"] / 2
    assert pr["reprice_share_of_shortfall"] > 0.6


def test_defaulting_loans_stop_paying_halfway(r):
    """The break-even APR assumes this."""
    share = r.portfolio["payments_before_default"] / config.PERFORMANCE_MONTHS
    assert share == pytest.approx(0.5, abs=0.05)


def test_2022_loans_had_lower_rates_and_more_underpricing(r):
    years = r.tables["segment_vintage"].set_index("vintage")
    assert years["avg_apr"].idxmin() == years["underpriced_share"].idxmax() == 2022
    assert years["underpriced_share"].idxmin() == config.TEST_VINTAGE


def test_realized_returns_follow_the_expected_ones(r):
    table = r.tables["return_by_margin"].set_index("margin_band")
    assert table["annual_return"].is_monotonic_increasing
    difference = table["annual_return"] - table["expected_return"]
    assert difference.abs().max() < 0.01
    assert difference[["-1 to 0", "0 to 1", "1 to 2"]].min() > 0    # "slightly better"


def test_most_underpriced_loans_are_new_cars(r):
    cars = r.tables["pricing_by_condition"].set_index("condition")
    assert cars.loc["New", "loans"] < cars.loc["Used", "loans"]
    assert r.pricing["new_share_of_underpriced"] > 0.5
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
    assert bands.loc["120%+", "return_low"] < 0 < bands.loc["110-120%", "return_low"]
    assert bands.loc["120%+", "annual_return"] < bands.loc["110-120%", "annual_return"]


def test_pricing_pattern_holds_at_every_funding_cost(r):
    table = r.tables["funding_sensitivity"]
    assert (table["return_high"] < 0).all()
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


def test_example_loans_look_alike_but_differ_in_risk(r):
    low, high = (row for _, row in r.tables["example_pair"].iterrows())
    assert low["credit_score"] == pytest.approx(high["credit_score"], abs=3)
    assert low["apr"] == pytest.approx(high["apr"], abs=0.0005)
    assert low["apr"] > low["break_even_apr"]
    assert high["apr"] < high["break_even_apr"] - config.REPRICE_GAP
    assert high["pti_ratio"] > 2 * low["pti_ratio"]    # the payment warns about Loan B
    assert high["ltv"] > low["ltv"] + 0.05             # and so does the collateral


def test_pricing_not_declining_is_the_lever(r):
    cut = r.cutoff
    assert cut["test_approval_rate"] > 0.95
    gain = cut["test_profit"] - cut["test_profit_approve_all"]
    assert abs(gain) < r.pricing["shortfall"] / 2


def test_late_payment_is_a_strong_warning(r):
    e = r.early
    assert e["flagged_default_rate"] > 3 * e["clean_default_rate"]
    assert e["auc_gain"][0] > 0


def test_the_time_to_act_is_the_first_missed_payment(r):
    rates = r.tables["roll_rates"].set_index("from")
    assert rates.loc["30 DPD", "Current"] > 0.5
    assert rates.loc["60 DPD", "Current"] < rates.loc["30 DPD", "Current"] / 2


def test_fair_lending_statements(r):
    ages, fair = r.tables["fair_lending_age"], r.fairness
    error = (ages["predicted_default"] - ages["actual_default"]).abs()
    assert (error <= ages["margin"]).all()
    assert ages["approved"].min() > 0.95
    # Bands run from youngest to oldest. Reviews fall with age.
    assert ages["not_reviewed"].is_monotonic_increasing
    assert ages["not_reviewed_ratio"].iloc[0] < 0.80
    # Repricing only the large gaps is even; repricing every gap hits older borrowers.
    assert ages["not_repriced_ratio"].min() > 0.95
    assert ages["not_underpriced"].idxmin() == len(ages) - 1
    assert ages["not_underpriced"].iloc[-1] < ages["not_underpriced"].iloc[0] - 0.05
    loans = load_processed("loan_portfolio")
    super_prime = (loans["credit_tier"] == "Super Prime").groupby(loans["age"] >= 62)
    assert super_prime.mean()[True] > super_prime.mean()[False]
    assert fair["auc_without"] > fair["auc_with"] - 0.002   # "little was lost"
    cv = r.tables["cv_results"].set_index(["stage", "model"])["cv_auc"]
    assert fair["auc_without"] == pytest.approx(
        cv["origination", "Logistic Regression"], abs=1e-4)
    retired = r.tables["odds_ratios"].set_index("term").loc["employment_type_Retired"]
    assert retired["odds_ratio"] < 0.9      # "works in favor of older borrowers"


def test_first_draw_repeats_the_main_results(r):
    here = r.redraws["here"]
    for name, value in {
            "auc": r.champion["auc"],
            "underpriced_return": r.pricing["underpriced_return"],
            "reprice_return": r.pricing["reprice_return"],
            "high_ltv_return": r.pricing["high_ltv_return"],
            "late_payer_default_rate": r.early["flagged_default_rate"],
            "electric_lgd_gap": r.vehicles.loc["Electric", "lgd"]
            - r.vehicles.loc["Pickup", "lgd"]}.items():
        assert here[name] == pytest.approx(value, rel=1e-3), name


def test_counting_redraws(r, redraws):
    assert in_redraws(r, "auc > 0") == f"all {REDRAWS}"
    assert in_redraws(r, "auc > 1") == f"0 of {REDRAWS}"


def test_engineered_features_help_a_little(r, redraws):
    gain = r.redraws.loc["auc"] - r.redraws.loc["auc_dollar_amounts"]
    assert gain["here"] > 0 and 0 < gain["average"] < 0.01
    assert (redraws["auc"] > redraws["auc_dollar_amounts"]).mean() >= 0.8


def test_results_hold_without_hindsight(r, redraws):
    here, average = r.redraws["here"], r.redraws["average"]
    defaults = r.training["train_loans"] * r.training["train_default_rate"]
    assert here["known_defaults"] < defaults / 2
    for column in (here, average):       # "ranks loans nearly as well"
        assert 0 < column["auc"] - column["known_auc"] < 0.01
    # "The check does not depend on hindsight. The loss forecast gets a little worse."
    assert here["known_reprice_return"] < 0
    assert (redraws["known_reprice_return"] < 0).mean() >= 0.9
    assert average["known_loss_ratio"] > average["loss_ratio"] > 1


def test_conclusions_hold_in_every_redraw(r, redraws):
    assert len(redraws) == REDRAWS
    assert (redraws["lead_over_score"] > 0).all()
    assert (redraws["lead_over_forest"] > 0).mean() > 0.7
    assert (redraws["reprice_return"] < 0).all()
    assert (redraws["high_ltv_return"] < redraws["other_ltv_return"]).all()
    assert (redraws["electric_lgd_gap"] > 0).all()
    loss = r.redraws.loc["reprice_return"]
    assert loss["here"] < loss["average"]        # "partly bad luck"
    # "The model leans high", because it learned from riskier years.
    assert (redraws["loss_ratio"] > 1).mean() >= 0.8
    assert r.redraws.loc["default_rate_error", "average"] > 0
    assert r.training["train_default_rate"] > r.training["test_default_rate"]
    # "That spread is about as wide as the bootstrap interval."
    auc = r.redraws.loc["auc"]
    interval = r.champion["auc_ci_high"] - r.champion["auc_ci_low"]
    assert auc["highest"] - auc["lowest"] == pytest.approx(interval, rel=0.25)


def test_most_effects_repeat_in_the_redraws(r):
    assert r.odds["typical"].mean() > 0.5


def test_scores_are_stable_between_vintages(r):
    assert r.test["psi"] < 0.10
