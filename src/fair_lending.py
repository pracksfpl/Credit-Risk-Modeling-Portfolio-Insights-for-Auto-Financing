"""Does the model treat age groups fairly?

Age is not a model input, but a model can still treat age groups differently
through features that move with age. Three checks:

  1. Accuracy: is the predicted default rate right for every age band?
  2. Outcomes: how often would each band be approved, sent to manual review or
     repriced? The impact ratio divides a band's rate of the better outcome by
     the best band's rate. Below 0.80 (the "four-fifths rule") deserves a closer
     look.
  3. Did leaving out two features tied to age cost any accuracy?
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from src import config
from src.features import AGE_PROXIES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET
from src.train import SPLINE_FEATURES, make_folds, make_pipeline, split_by_vintage
from src.utils import load_metrics, load_processed, save_metrics, save_table

# Regulation B gives extra protection to applicants aged 62 and over.
AGE_BINS = [0, 24, 39, 61, 120]
AGE_LABELS = ["Under 25", "25-39", "40-61", "62+"]


def age_table(df, approve_at, review_at):
    """Compare age bands. Loans with a PD of `review_at` or more get reviewed."""
    band = pd.cut(df["age"], AGE_BINS, labels=AGE_LABELS)
    table = df.groupby(band, observed=True).agg(
        loans=("loan_id", "size"),
        predicted_default=("pd", "mean"),
        actual_default=(TARGET, "mean"))
    # How far the actual rate could land from the prediction by chance (95%).
    p = table["predicted_default"]
    table["margin"] = 1.96 * np.sqrt(p * (1 - p) / table["loans"])

    better_outcomes = {
        "approved": df["pd"] <= approve_at,
        "not_reviewed": df["pd"] < review_at,
        "not_repriced": ~df["underpriced"],
    }
    for name, outcome in better_outcomes.items():
        table[name] = outcome.groupby(band, observed=True).mean()
        table[f"{name}_ratio"] = table[name] / table[name].max()
    return table.reset_index(names="age_band")


def proxy_check(df, alpha):
    """Cross-validated AUC with and without the two features tied to age."""
    train, _ = split_by_vintage(df)
    result = {}
    for name, extra in [("auc_without", []), ("auc_with", AGE_PROXIES)]:
        numeric = NUMERIC_FEATURES + extra
        model = make_pipeline(LogisticRegression(alpha=alpha, max_iter=5000),
                              numeric, splines=SPLINE_FEATURES)
        predicted = cross_val_predict(
            model, train[numeric + CATEGORICAL_FEATURES], train[TARGET],
            cv=make_folds(), method="predict_proba", n_jobs=-1)[:, 1]
        result[name] = roc_auc_score(train[TARGET], predicted)
    return result


def age_correlations(df):
    flags = df[AGE_PROXIES].assign(retired=df["employment_type"] == "Retired")
    return flags.corrwith(df["age"]).to_dict()


def main():
    cutoff = load_metrics()["cutoff"]
    df = load_processed("loan_portfolio")
    table = age_table(df, cutoff["best_cutoff"], cutoff["flag_cutoff"])
    save_table(table, "fair_lending_age")

    logistic = joblib.load(config.MODEL_DIR / "origination_logistic.joblib")
    save_metrics("fair_lending", {
        **proxy_check(df, logistic.named_steps["model"].alpha),
        "age_correlation": age_correlations(df),
    })
    for row in table.itertuples():
        print(f"  {row.age_band:<9} predicted {row.predicted_default:.1%}, actual "
              f"{row.actual_default:.1%}, impact ratio: approval "
              f"{row.approved_ratio:.2f}, review {row.not_reviewed_ratio:.2f}, "
              f"repricing {row.not_repriced_ratio:.2f}")


if __name__ == "__main__":
    main()
