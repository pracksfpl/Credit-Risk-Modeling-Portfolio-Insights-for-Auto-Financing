"""Measure model quality on the 2024 test vintage and explain the predictions."""

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             log_loss, roc_auc_score, roc_curve)
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src import config
from src.features import CATEGORICAL_FEATURES, EARLY_FEATURES, NUMERIC_FEATURES, TARGET
from src.train import MODEL_NAMES, make_folds, make_pipeline, split_by_vintage
from src.utils import (bootstrap_interval, load_metrics, load_processed,
                       margin_of_error, save_metrics, save_table)

FEATURE_LABELS = {
    "credit_score": "Credit score",
    "log_income": "Annual income (log)",
    "employment_length_years": "Years at job",
    "num_delinquencies_2y": "Delinquencies, last 2 years",
    "num_open_accounts": "Open accounts",
    "recent_inquiries": "Recent credit inquiries",
    "revolving_utilization": "Card utilization",
    "term_months": "Loan term",
    "pti_ratio": "Payment-to-income",
    "dti_ratio": "Debt-to-income",
    "ltv": "Loan-to-value",
    "vehicle_age_years": "Vehicle age",
    "depreciation_rate": "Depreciation rate",
    "months_underwater": "Months underwater",
    "employment_type": "Employment type",
    "home_ownership": "Home ownership",
    "vehicle_class": "Vehicle class",
    "condition": "New vs. used",
    "channel": "Dealer vs. direct",
    "early_late_months": "Late months in months 1-6",
    "early_max_dpd": "Worst delinquency in months 1-6",
    "early_paid_ratio": "Share of payments made in months 1-6",
}


def ks_statistic(y, p):
    """Largest gap between the cumulative bad and good distributions."""
    false_pos, true_pos, _ = roc_curve(y, p)
    return float(np.max(true_pos - false_pos))


def score_metrics(y, p):
    y = np.asarray(y)
    p = np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    auc = roc_auc_score(y, p)
    return {
        "auc": auc,
        "gini": 2 * auc - 1,
        "ks": ks_statistic(y, p),
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, p),
        "mean_predicted": p.mean(),
        "actual_rate": y.mean(),
    }


def auc_interval(loans, model, minus=None):
    """95% interval for a model's AUC, or for its lead over another model."""
    def statistic(sample):
        auc = roc_auc_score(sample[TARGET], sample[model])
        return auc - roc_auc_score(sample[TARGET], sample[minus]) if minus else auc
    return bootstrap_interval(loans, statistic)


def score_only_benchmark(train, test):
    """What you get from the bureau credit score alone (with the same curve)."""
    model = make_pipeline(LogisticRegression(alpha=1.0), ["credit_score"], [],
                          splines=["credit_score"])
    model.fit(train[["credit_score"]], train[TARGET])
    return model.predict_proba(test[["credit_score"]])[:, 1]


def decile_table(y, p):
    """Sort loans into ten equal risk groups, riskiest first."""
    frame = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    frame["decile"] = pd.qcut(frame["p"].rank(method="first", ascending=False),
                              10, labels=range(1, 11))
    table = frame.groupby("decile", observed=True).agg(
        loans=("y", "size"), defaults=("y", "sum"),
        avg_predicted=("p", "mean"), default_rate=("y", "mean")).reset_index()
    table["lift"] = table["default_rate"] / frame["y"].mean()
    table["cum_defaults_captured"] = table["defaults"].cumsum() / table["defaults"].sum()
    return table


def population_stability(expected, actual, bins=10):
    """PSI: has the score distribution shifted between train and test?

    Rule of thumb: under 0.10 is stable, above 0.25 is a major shift.
    """
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def odds_ratios(train):
    """Plain (unpenalized, straight-line) logistic regression for interpretation.

    Numeric features are standardized, so each odds ratio is the effect of a
    one standard deviation increase. Categories are compared with the most
    common level.
    """
    labels = {"credit_score_missing": "No credit score on file", **FEATURE_LABELS}
    x = train[NUMERIC_FEATURES].copy()
    x = x.fillna(x.median())
    x = (x - x.mean()) / x.std()
    x["credit_score_missing"] = train["credit_score"].isna().astype(float)
    for column in CATEGORICAL_FEATURES:
        common = train[column].mode()[0]
        dummies = pd.get_dummies(train[column], prefix=column, dtype=float)
        x = x.join(dummies.drop(columns=f"{column}_{common}"))
        for level in train[column].unique():
            labels[f"{column}_{level}"] = f"{level} (vs. {common})"
    x = sm.add_constant(x)
    fit = sm.Logit(train[TARGET], x).fit(disp=False, maxiter=200)
    interval = fit.conf_int()
    table = pd.DataFrame({
        "term": fit.params.index,
        "label": [labels.get(term, term) for term in fit.params.index],
        "odds_ratio": np.exp(fit.params.values),
        "ci_low": np.exp(interval[0].values),
        "ci_high": np.exp(interval[1].values),
        "p_value": fit.pvalues.values,
    })
    return table[table["term"] != "const"].sort_values("odds_ratio", ascending=False)


def vif_table(train):
    """Variance inflation factors: how much features duplicate each other."""
    x = train[NUMERIC_FEATURES].fillna(train[NUMERIC_FEATURES].median())
    x = sm.add_constant((x - x.mean()) / x.std())
    values = x.to_numpy()
    return pd.DataFrame({
        "feature": NUMERIC_FEATURES,
        "vif": [variance_inflation_factor(values, i)
                for i in range(1, values.shape[1])],
    }).sort_values("vif", ascending=False)


def importance_table(model, train, test, columns):
    """Drop in AUC when a feature is shuffled, on loans the model has not seen.

    Averages six groups of unseen loans: each cross-validation fold, scored by
    a copy of the model fitted on the other four, and the 2024 vintage. One
    group alone has too few defaults to rank the smaller effects.
    """
    groups = [(clone(model).fit(train[columns].iloc[fit], train[TARGET].iloc[fit]),
               train.iloc[held_out])
              for fit, held_out in make_folds().split(train, train[TARGET])]
    groups.append((model, test))
    drops = np.array([
        permutation_importance(
            fitted, loans[columns], loans[TARGET], scoring="roc_auc", n_repeats=5,
            random_state=config.RANDOM_SEED, n_jobs=-1).importances_mean
        for fitted, loans in groups])
    return pd.DataFrame({
        "feature": columns,
        "label": [FEATURE_LABELS[c] for c in columns],
        "importance": drops.mean(axis=0),
        "lowest": drops.min(axis=0),
        "highest": drops.max(axis=0),
    }).sort_values("importance", ascending=False)


def evaluate_origination(df, champion):
    train, test = split_by_vintage(df)
    y = test[TARGET].to_numpy()
    predictions = {
        MODEL_NAMES["logistic"]: test["pd_logistic"].to_numpy(),
        MODEL_NAMES["forest"]: test["pd_forest"].to_numpy(),
        "Credit score only": score_only_benchmark(train, test),
    }
    champion_name = MODEL_NAMES[champion]
    scored = pd.DataFrame({"loan_id": test["loan_id"], TARGET: y, **predictions})
    scored.to_csv(config.PROCESSED_DIR / "test_predictions.csv", index=False)

    models = {name: score_metrics(y, p) for name, p in predictions.items()}
    for name, values in models.items():
        values["auc_ci_low"], values["auc_ci_high"] = auc_interval(scored, name)
    lead = {name: list(auc_interval(scored, champion_name, minus=name))
            for name in predictions if name != champion_name}

    deciles = decile_table(y, predictions[champion_name])
    save_table(deciles, "deciles")

    columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    for key, name in MODEL_NAMES.items():
        model = joblib.load(config.MODEL_DIR / f"origination_{key}.joblib")
        save_table(importance_table(model, train, test, columns), f"importance_{key}")

    save_table(odds_ratios(train), "odds_ratios")
    vifs = vif_table(train)
    save_table(vifs, "vif")

    return {
        "models": models,
        "champion_vs": lead,
        "calibration_margin": margin_of_error(predictions[champion_name].mean(), len(y)),
        "psi": population_stability(train["pd"], test["pd"]),
        "top_decile_capture": deciles["cum_defaults_captured"].iloc[0],
        "top_two_decile_capture": deciles["cum_defaults_captured"].iloc[1],
        "top_three_decile_capture": deciles["cum_defaults_captured"].iloc[2],
        "top_decile_rate": deciles["default_rate"].iloc[0],
        "bottom_half_rate": deciles["default_rate"].iloc[5:].mean(),
    }


def evaluate_early_warning(df, champion):
    """Compare with the origination score on the same still-open loans."""
    train, test = split_by_vintage(df[df["open_after_early_window"] == 1])
    y = test[TARGET].to_numpy()
    before = score_metrics(y, test["pd"])
    after = score_metrics(y, test["pd_early"])

    model = joblib.load(config.MODEL_DIR / f"early_{champion}.joblib")
    columns = NUMERIC_FEATURES + EARLY_FEATURES + CATEGORICAL_FEATURES
    save_table(importance_table(model, train, test, columns), "importance_early")

    # Simple rule a collections team could use: any late payment in months 1-6.
    late = test["early_late_months"] > 0
    return {
        "loans": len(test),
        "default_rate": y.mean(),
        "origination": before,
        "early": after,
        "auc_gain": list(auc_interval(test, "pd_early", minus="pd")),
        "flagged_loans": int(late.sum()),
        "flagged_share": late.mean(),
        "flagged_default_rate": test.loc[late, TARGET].mean(),
        "clean_default_rate": test.loc[~late, TARGET].mean(),
        "flagged_capture": test.loc[late, TARGET].sum() / y.sum(),
    }


def main():
    training = load_metrics()["training"]
    df = load_processed("model_dataset").merge(
        load_processed("scores"), on="loan_id", validate="one_to_one")

    results = evaluate_origination(df, training["champion"])
    save_metrics("test", results)
    early = evaluate_early_warning(df, training["early_champion"])
    save_metrics("early_warning", early)

    for name, values in results["models"].items():
        print(f"  {name:<20} AUC {values['auc']:.3f}  KS {values['ks']:.3f}  "
              f"Brier {values['brier']:.4f}")
    print(f"  early warning AUC {early['origination']['auc']:.3f} -> "
          f"{early['early']['auc']:.3f}")


if __name__ == "__main__":
    main()
