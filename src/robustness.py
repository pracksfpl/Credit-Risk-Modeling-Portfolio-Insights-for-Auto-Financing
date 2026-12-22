"""Would another random draw of the data tell the same story?

Every other result comes from one simulated portfolio, so some of them could be
luck. This step simulates 20 more portfolios with new seeds, refits both models
with the settings already tuned, and recomputes the main results on each one.

It also tries other inputs for the logistic regression, and repeats the pricing
check with only what a lender knew in January 2024 (src/hindsight.py).
"""

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from src import config
from src.evaluate import odds_ratios, score_only_benchmark
from src.features import (CATEGORICAL_FEATURES, DOLLAR_AMOUNTS, ENGINEERED_FEATURES,
                          NUMERIC_FEATURES, TARGET, build_features)
from src.generate_data import generate
from src.hindsight import results_without_hindsight
from src.portfolio import LTV_BINS, score_loans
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


def one_draw(seed, logistic, forest):
    """Simulate one portfolio and return its main results in a dictionary."""
    tables = generate(seed=seed)
    df = build_features(tables)
    columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    train, _ = split_by_vintage(df)
    logistic = clone(logistic).fit(train[columns], train[TARGET])
    forest = clone(forest).fit(train[columns], train[TARGET])

    # Only the 2024 results below use these probabilities, so it does not matter
    # that the model has already seen the training loans.
    df["pd"] = logistic.predict_proba(df[columns])[:, 1]
    loans, _, _ = score_loans(df, tables["payments"], tables["recoveries"])
    train, test = split_by_vintage(loans)

    def auc(predicted):
        return roc_auc_score(test[TARGET], predicted)

    below, above = test[test["underpriced"]], test[~test["underpriced"]]
    reprice = test[test["reprice"]]
    high_ltv = loans["ltv"] > LTV_BINS[-2]
    paid_late = ((test["open_after_early_window"] == 1)
                 & (test["early_late_months"] > 0))
    lgd = loans.groupby("vehicle_class")["lgd"].mean()
    plain = [c for c in NUMERIC_FEATURES if c not in ENGINEERED_FEATURES]
    return {
        "seed": seed,
        "auc": auc(test["pd"]),
        "lead_over_score": auc(test["pd"]) - auc(score_only_benchmark(train, test)),
        "lead_over_forest": (auc(test["pd"])
                             - auc(forest.predict_proba(test[columns])[:, 1])),
        "default_rate_error": test["pd"].mean() - test[TARGET].mean(),
        "loss_ratio": test["expected_loss"].sum() / test["net_loss"].sum(),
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
        "electric_lgd_gap": lgd["Electric"] - lgd["Pickup"],
        "worst_vintage": loans.groupby("vintage")[TARGET].mean().idxmax(),
        "auc_plain": auc_with_inputs(plain, logistic, train, test),
        "auc_dollar_amounts": auc_with_inputs(plain + DOLLAR_AMOUNTS, logistic,
                                              train, test),
        **results_without_hindsight(logistic, train, test, tables["payments"],
                                    tables["recoveries"]),
        **odds_ratios(train).set_index("term")["odds_ratio"].add_prefix("odds_"),
    }


def main():
    logistic, forest = (joblib.load(config.MODEL_DIR / f"origination_{name}.joblib")
                        for name in ("logistic", "forest"))
    # The first row repeats this report's own portfolio.
    seeds = [config.RANDOM_SEED, *range(1, REDRAWS + 1)]
    draws = pd.DataFrame(joblib.Parallel(n_jobs=-1)(
        joblib.delayed(one_draw)(seed, logistic, forest) for seed in seeds))
    save_table(draws, "robustness_draws")

    redraws = draws.iloc[1:]
    print(f"  {REDRAWS} new portfolios: AUC {redraws['auc'].min():.3f} to "
          f"{redraws['auc'].max():.3f}, loans more than a point below break-even "
          f"returned {redraws['reprice_return'].min():+.1%} to "
          f"{redraws['reprice_return'].max():+.1%} a year")


if __name__ == "__main__":
    main()
