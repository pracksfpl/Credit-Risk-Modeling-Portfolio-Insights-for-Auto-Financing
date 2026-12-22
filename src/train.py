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
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.features import CATEGORICAL_FEATURES, EARLY_FEATURES, NUMERIC_FEATURES, TARGET
from src.utils import load_processed, save_metrics, save_table

MODEL_NAMES = {"logistic": "Logistic Regression", "forest": "Random Forest"}


def split_by_vintage(df):
    train = df[df["vintage"] < config.TEST_VINTAGE].copy()
    test = df[df["vintage"] == config.TEST_VINTAGE].copy()
    return train, test


def make_pipeline(model, numeric=NUMERIC_FEATURES, categorical=CATEGORICAL_FEATURES):
    numeric_steps = Pipeline([
        # Missing credit score etc.: fill with the median and flag that we did.
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    preprocess = ColumnTransformer([
        ("num", numeric_steps, numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("prep", preprocess), ("model", model)])


def model_grid():
    """Each candidate model with the settings to try."""
    seed = config.RANDOM_SEED
    return {
        # No class_weight="balanced": it would distort the probabilities, and
        # the expected-loss math needs probabilities that mean what they say.
        "logistic": (
            LogisticRegression(max_iter=5000),
            # alpha = regularization strength (larger means simpler model)
            {"model__alpha": [1, 3, 10, 30, 100]},
        ),
        "forest": (
            RandomForestClassifier(n_estimators=400, random_state=seed),
            {"model__min_samples_leaf": [25, 50, 100],
             "model__max_features": ["sqrt", 0.3]},
        ),
    }


def tune(x, y, numeric, categorical):
    """Grid-search every model and return the fitted searches."""
    folds = StratifiedKFold(5, shuffle=True, random_state=config.RANDOM_SEED)
    searches = {}
    for name, (model, grid) in model_grid().items():
        # Tune on log loss, not just ranking: the probabilities are used in the
        # expected-loss calculations, so they need to be well calibrated.
        search = GridSearchCV(
            make_pipeline(model, numeric, categorical), grid,
            scoring={"auc": "roc_auc", "log_loss": "neg_log_loss"},
            refit="log_loss", cv=folds, n_jobs=-1)
        searches[name] = search.fit(x, y)
    return searches, folds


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
    """
    train, test = split_by_vintage(df)
    columns = numeric + categorical
    searches, folds = tune(train[columns], train[TARGET], numeric, categorical)

    scores = pd.DataFrame({"loan_id": df["loan_id"]}).set_index("loan_id")
    for name, search in searches.items():
        model = search.best_estimator_
        out_of_fold = cross_val_predict(
            model, train[columns], train[TARGET], cv=folds,
            method="predict_proba", n_jobs=-1)[:, 1]
        scores.loc[train["loan_id"], f"pd_{name}"] = out_of_fold
        scores.loc[test["loan_id"], f"pd_{name}"] = model.predict_proba(test[columns])[:, 1]
        joblib.dump(model, config.MODEL_DIR / f"{stage}_{name}.joblib")

    champion = max(searches, key=lambda n: searches[n].best_score_)
    return scores, cv_summary(searches, stage), champion


def main():
    config.ensure_dirs()
    df = load_processed("model_dataset")

    scores, cv_rows, champion = train_stage(
        df, NUMERIC_FEATURES, CATEGORICAL_FEATURES, "origination")
    scores["pd"] = scores[f"pd_{champion}"]

    early = df[df["open_after_early_window"] == 1]
    early_scores, early_rows, early_champion = train_stage(
        early, NUMERIC_FEATURES + EARLY_FEATURES, CATEGORICAL_FEATURES, "early")
    scores["pd_early"] = early_scores[f"pd_{early_champion}"]

    scores.reset_index().to_csv(config.PROCESSED_DIR / "scores.csv", index=False)
    save_table(pd.DataFrame(cv_rows + early_rows), "cv_results")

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
    })
    for row in cv_rows + early_rows:
        print(f"  {row['stage']:<12} {row['model']:<20} "
              f"CV AUC {row['cv_auc']:.3f}  {row['best_params']}")
    print(f"  champion: {MODEL_NAMES[champion]}")


if __name__ == "__main__":
    main()
