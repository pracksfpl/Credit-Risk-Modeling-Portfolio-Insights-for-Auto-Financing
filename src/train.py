"""Train the default models.

* Out-of-time split: fit on 2022-2023 originations, test on 2024.
* 5-fold cross-validation on the training vintages to tune each model.
* The "champion" model is picked by cross-validation log loss, never by test
  results.

Also trains the early-warning model, which adds the first six months of
payment behavior and predicts default in months 7-24.
"""

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from src import config
from src.features import CATEGORICAL_FEATURES, EARLY_FEATURES, NUMERIC_FEATURES, TARGET
from src.utils import load_processed, save_metrics, save_table

MODEL_NAMES = {"logistic": "Logistic Regression", "forest": "Random Forest"}

# A plain logistic regression assumes each feature has a straight-line effect on
# the log-odds. These four also get a smooth curve; `linearity_check` shows why.
SPLINE_FEATURES = ["credit_score", "pti_ratio", "dti_ratio", "ltv"]


def split_by_vintage(df):
    train = df[df["vintage"] < config.TEST_VINTAGE].copy()
    test = df[df["vintage"] == config.TEST_VINTAGE].copy()
    return train, test


def make_pipeline(model, numeric=NUMERIC_FEATURES, categorical=CATEGORICAL_FEATURES,
                  splines=()):
    numeric_steps = Pipeline([
        # Missing credit score etc.: fill with the median and flag that we did.
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    curve_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("curve", SplineTransformer(n_knots=4, knots="quantile", include_bias=False)),
        ("scale", StandardScaler()),
    ])
    # Scale the 0/1 columns too. Otherwise the penalty shrinks small groups (gig
    # workers, retirees) far more than other features and misstates their risk.
    category_steps = Pipeline([
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ("scale", StandardScaler()),
    ])
    preprocess = ColumnTransformer([
        ("num", numeric_steps, numeric),
        ("curve", curve_steps, list(splines)),
        ("cat", category_steps, categorical),
    ])
    return Pipeline([("prep", preprocess), ("model", model)])


def model_grid():
    """Each candidate: model, features to curve, and the settings to try."""
    seed = config.RANDOM_SEED
    return {
        # No class_weight="balanced": it would distort the probabilities, and
        # the expected-loss math needs probabilities that mean what they say.
        "logistic": (
            LogisticRegression(max_iter=5000), SPLINE_FEATURES,
            # alpha = regularization strength (larger means simpler model)
            {"model__alpha": [1, 10, 30, 100, 300, 1000]},
        ),
        # Trees find curves and thresholds on their own.
        "forest": (
            RandomForestClassifier(n_estimators=400, random_state=seed), [],
            {"model__min_samples_leaf": [10, 25, 50, 100],
             "model__max_features": ["sqrt", 0.3, 0.5]},
        ),
    }


def make_folds():
    return StratifiedKFold(5, shuffle=True, random_state=config.RANDOM_SEED)


def tune(x, y, numeric, categorical):
    """Grid-search every model and return the fitted searches."""
    folds = make_folds()
    searches = {}
    for name, (model, splines, grid) in model_grid().items():
        # Tune on log loss, not just ranking: the probabilities are used in the
        # expected-loss calculations, so they need to be well calibrated.
        search = GridSearchCV(
            make_pipeline(model, numeric, categorical, splines), grid,
            scoring={"auc": "roc_auc", "log_loss": "neg_log_loss"},
            refit="log_loss", cv=folds, n_jobs=-1)
        searches[name] = search.fit(x, y)
    return searches


def cv_summary(searches, stage):
    rows = []
    for name, search in searches.items():
        best = search.best_index_
        rows.append({
            "stage": stage,
            "model": MODEL_NAMES[name],
            "cv_auc": search.cv_results_["mean_test_auc"][best],
            "cv_auc_std": search.cv_results_["std_test_auc"][best],
            "cv_log_loss": -search.cv_results_["mean_test_log_loss"][best],
            "best_params": str({k.replace("model__", ""): v
                                for k, v in search.best_params_.items()}),
        })
    return rows


def train_stage(df, numeric, categorical, stage):
    """Tune on the training vintages and score every loan.

    Training loans get out-of-fold scores (each loan is scored by a model that
    never saw it), so portfolio summaries are not flattered by overfitting.
    Returns the scores, the tuned searches and the name of the champion.
    """
    train, test = split_by_vintage(df)
    columns = numeric + categorical
    searches = tune(train[columns], train[TARGET], numeric, categorical)

    scores = pd.DataFrame({"loan_id": df["loan_id"]}).set_index("loan_id")
    for name, search in searches.items():
        model = search.best_estimator_
        out_of_fold = cross_val_predict(
            model, train[columns], train[TARGET], cv=make_folds(),
            method="predict_proba", n_jobs=-1)[:, 1]
        scores.loc[train["loan_id"], f"pd_{name}"] = out_of_fold
        scores.loc[test["loan_id"], f"pd_{name}"] = model.predict_proba(test[columns])[:, 1]
        joblib.dump(model, config.MODEL_DIR / f"{stage}_{name}.joblib")

    champion = max(searches, key=lambda n: searches[n].best_score_)
    return scores, searches, champion


def linearity_check(df, alpha):
    """Does the logistic model need curves? Uses training vintages only.

    Compares predicted and actual default rates by credit tier, on loans held
    out of each fold, for straight-line effects against curved ones.
    """
    train, _ = split_by_vintage(df)
    x, y = train[NUMERIC_FEATURES + CATEGORICAL_FEATURES], train[TARGET]
    predicted, losses = {}, {}
    for name, splines in [("straight", []), ("curved", SPLINE_FEATURES)]:
        model = make_pipeline(LogisticRegression(alpha=alpha, max_iter=5000),
                              splines=splines)
        predicted[name] = cross_val_predict(model, x, y, cv=make_folds(),
                                            method="predict_proba", n_jobs=-1)[:, 1]
        losses[name] = log_loss(y, predicted[name])
    table = (train.assign(**predicted)
             .groupby("credit_tier")[[TARGET, "straight", "curved"]].mean()
             .rename(columns={TARGET: "actual"})
             .reindex(config.CREDIT_TIERS).reset_index())
    return table, losses


def main():
    config.ensure_dirs()
    df = load_processed("model_dataset")

    scores, searches, champion = train_stage(
        df, NUMERIC_FEATURES, CATEGORICAL_FEATURES, "origination")
    scores["pd"] = scores[f"pd_{champion}"]
    alpha = searches["logistic"].best_params_["model__alpha"]
    curve_table, curve_losses = linearity_check(df, alpha)
    save_table(curve_table, "linearity_check")

    early = df[df["open_after_early_window"] == 1]
    early_scores, early_searches, early_champion = train_stage(
        early, NUMERIC_FEATURES + EARLY_FEATURES, CATEGORICAL_FEATURES, "early")
    scores["pd_early"] = early_scores[f"pd_{early_champion}"]

    scores.reset_index().to_csv(config.PROCESSED_DIR / "scores.csv", index=False)
    cv_rows = cv_summary(searches, "origination") + cv_summary(early_searches, "early")
    save_table(pd.DataFrame(cv_rows), "cv_results")

    train, test = split_by_vintage(df)
    save_metrics("training", {
        "champion": champion,
        "champion_name": MODEL_NAMES[champion],
        "early_champion": early_champion,
        "early_champion_name": MODEL_NAMES[early_champion],
        "train_loans": len(train),
        "train_default_rate": train[TARGET].mean(),
        "test_loans": len(test),
        "test_default_rate": test[TARGET].mean(),
        "n_features": len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES),
        "log_loss_straight": curve_losses["straight"],
        "log_loss_curved": curve_losses["curved"],
    })
    for row in cv_rows:
        print(f"  {row['stage']:<12} {row['model']:<20} "
              f"CV AUC {row['cv_auc']:.3f}  {row['best_params']}")
    print(f"  champion: {MODEL_NAMES[champion]}")


if __name__ == "__main__":
    main()
