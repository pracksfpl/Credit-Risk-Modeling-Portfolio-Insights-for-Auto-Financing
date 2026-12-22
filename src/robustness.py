"""Would another random draw of the data tell the same story?

Every other result comes from one simulated portfolio, so some of them could be
luck. This step simulates 20 more portfolios with new seeds, refits both models
with the settings already tuned, and recomputes the main results on each one.

It also tries other inputs for the logistic regression, repeats the pricing check
with only what a lender knew in January 2024 (src/hindsight.py), and shows what
changes if used-car prices had not fallen after 2022.
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from src import config, finance
from src.evaluate import odds_ratios, score_only_benchmark
from src.features import (CATEGORICAL_FEATURES, DOLLAR_AMOUNTS, EARLY_FEATURES,
                          ENGINEERED_FEATURES, NUMERIC_FEATURES, TARGET, build_features)
from src.generate_data import generate
from src.hindsight import results_without_hindsight
from src.portfolio import LTV_BINS, score_loans, vintage_curves
from src.pricing import annual_return, charge_break_even, cutoff_curve
from src.train import SPLINE_FEATURES, make_pipeline, split_by_vintage
from src.utils import save_table

REDRAWS = 20


def auc_with_inputs(numeric, logistic, train, test):
    """2024 AUC of the logistic regression with other numeric features."""
    columns = numeric + CATEGORICAL_FEATURES
    curves = [c for c in numeric if c in SPLINE_FEATURES + DOLLAR_AMOUNTS]
    model = make_pipeline(clone(logistic["model"]), numeric, splines=curves)
    model.fit(train[columns], train[TARGET])
    return roc_auc_score(test[TARGET], model.predict_proba(test[columns])[:, 1])


def early_warning_gain(early, loans):
    """How much payment history adds to the 2024 AUC, on loans still open after month 6."""
    train, test = split_by_vintage(loans[loans["open_after_early_window"] == 1])
    columns = NUMERIC_FEATURES + EARLY_FEATURES + CATEGORICAL_FEATURES
    model = clone(early).fit(train[columns], train[TARGET])
    return (roc_auc_score(test[TARGET], model.predict_proba(test[columns])[:, 1])
            - roc_auc_score(test[TARGET], test["pd"]))


def simulate_and_score(seed, logistic, used_prices=None):
    """A new portfolio, scored by a logistic regression refit on its 2022-2023 loans."""
    tables = generate(seed=seed, used_prices=used_prices)
    df = build_features(tables)
    columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    train, _ = split_by_vintage(df)
    logistic = clone(logistic).fit(train[columns], train[TARGET])
    # Only the 2024 results use these probabilities, so it does not matter that the
    # model has already seen the training loans.
    df["pd"] = logistic.predict_proba(df[columns])[:, 1]
    loans, _, _ = score_loans(df, tables["payments"], tables["recoveries"])
    return tables, loans, logistic


def defaults_and_errors(loans):
    """Default rate by year, and how far off the predictions for 2024 are."""
    _, test = split_by_vintage(loans)
    rates = loans.groupby("vintage")[TARGET].mean()
    return {
        **rates.add_prefix("default_"),
        "worst_vintage": rates.idxmax(),
        "default_rate_error": test["pd"].mean() - test[TARGET].mean(),
        "loss_ratio": test["expected_loss"].sum() / test["net_loss"].sum(),
    }


def with_steady_prices(seed, logistic):
    """Default rates and errors if used-car prices had only risen with inflation."""
    prices = finance.used_car_prices()
    steady = pd.Series((1 + config.INFLATION) ** (np.arange(len(prices)) / 12),
                       prices.index)
    _, loans, _ = simulate_and_score(seed, logistic, steady / steady["2024"].mean())
    return {"seed": seed, **defaults_and_errors(loans)}


def one_draw(seed, logistic, forest, early):
    """Simulate one portfolio. Returns its main results, and its default curves by year."""
    tables, loans, logistic = simulate_and_score(seed, logistic)
    columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    train, test = split_by_vintage(loans)
    forest = clone(forest).fit(train[columns], train[TARGET])

    def auc(predicted):
        return roc_auc_score(test[TARGET], predicted)

    below, above = test[test["underpriced"]], test[~test["underpriced"]]
    reprice = test[test["reprice"]]
    high_ltv = loans["ltv"] > LTV_BINS[-2]
    paid_late = ((test["open_after_early_window"] == 1)
                 & (test["early_late_months"] > 0))
    lgd = loans.groupby("vehicle_class")["lgd"].mean()
    plain = [c for c in NUMERIC_FEATURES if c not in ENGINEERED_FEATURES]
    results = {
        "seed": seed,
        "auc": auc(test["pd"]),
        "lead_over_score": auc(test["pd"]) - auc(score_only_benchmark(train, test)),
        "lead_over_forest": (auc(test["pd"])
                             - auc(forest.predict_proba(test[columns])[:, 1])),
        **defaults_and_errors(loans),
        "underpriced_share": test["underpriced"].mean(),
        "underpriced_return": annual_return(below),
        "priced_return": annual_return(above),
        "reprice_return": annual_return(reprice),
        "reprice_profit": reprice["profit"].sum(),
        "over_limit_share": charge_break_even(reprice, logistic)["over_limit"].mean(),
        "best_cutoff_gain": cutoff_curve(test)["profit"].max() - test["profit"].sum(),
        "high_ltv_return": annual_return(loans[high_ltv]),
        "other_ltv_return": annual_return(loans[~high_ltv]),
        "late_payer_default_rate": test.loc[paid_late, TARGET].mean(),
        "early_warning_gain": early_warning_gain(early, loans),
        "electric_lgd_gap": lgd["Electric"] - lgd["Pickup"],
        "auc_plain": auc_with_inputs(plain, logistic, train, test),
        "auc_dollar_amounts": auc_with_inputs(plain + DOLLAR_AMOUNTS, logistic,
                                              train, test),
        **results_without_hindsight(logistic, train, test, tables["payments"],
                                    tables["recoveries"]),
        **odds_ratios(train).set_index("term")["odds_ratio"].add_prefix("odds_"),
    }
    return results, vintage_curves(loans)


def main():
    models = [joblib.load(config.MODEL_DIR / f"{name}.joblib") for name in
              ("origination_logistic", "origination_forest", "early_logistic")]
    # The first row repeats this report's own portfolio.
    seeds = [config.RANDOM_SEED, *range(1, REDRAWS + 1)]
    jobs = [joblib.delayed(one_draw)(seed, *models) for seed in seeds]
    jobs += [joblib.delayed(with_steady_prices)(seed, models[0]) for seed in seeds[1:]]
    output = joblib.Parallel(n_jobs=config.WORKERS)(jobs)
    results, curves = zip(*output[:len(seeds)])
    draws = pd.DataFrame(results)
    save_table(draws, "robustness_draws")
    save_table(pd.DataFrame(output[len(seeds):]), "steady_prices")

    # Default curves by year, averaged over the new portfolios: one alone is too noisy.
    average = pd.concat(curves[1:]).groupby(["vintage", "month_on_book"]).mean()
    save_table(average.reset_index(), "vintage_curves")

    redraws = draws.iloc[1:]
    print(f"  {REDRAWS} new portfolios: AUC {redraws['auc'].min():.3f} to "
          f"{redraws['auc'].max():.3f}, loans more than a point below break-even "
          f"returned {redraws['reprice_return'].min():+.1%} to "
          f"{redraws['reprice_return'].max():+.1%} a year")


if __name__ == "__main__":
    main()
