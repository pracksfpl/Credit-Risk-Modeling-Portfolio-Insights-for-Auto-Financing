"""Join the raw tables and engineer model features.

Output: data/processed/model_dataset.csv (one row per loan).

Two kinds of features:
  * origination features - known on the day the loan is approved
  * early-behavior features - from the first 6 months of payments, used only
    by the early-warning model
"""

import numpy as np
import pandas as pd

from src import config, finance
from src.validate import validate_tables

TARGET = "default_24m"

NUMERIC_FEATURES = [
    "credit_score", "log_income", "employment_length_years",
    "num_delinquencies_2y", "num_open_accounts", "recent_inquiries",
    "revolving_utilization", "term_months",
    "pti_ratio", "dti_ratio", "ltv",
    "vehicle_age_years", "depreciation_rate", "months_underwater",
]
CATEGORICAL_FEATURES = ["employment_type", "home_ownership", "channel"]
EARLY_FEATURES = ["early_late_months", "early_max_dpd", "early_paid_ratio"]

# The features built in this file, and the dollar amounts they are built from.
# src/robustness.py tests whether building them was worth it.
ENGINEERED_FEATURES = ["pti_ratio", "dti_ratio", "ltv", "depreciation_rate",
                       "months_underwater"]
DOLLAR_AMOUNTS = ["annual_income", "loan_amount", "monthly_payment",
                  "existing_monthly_debt", "market_value"]

# Tied to age and no help to accuracy (src/fair_lending.py checks both).
AGE_PROXIES = ["credit_history_years", "first_time_buyer"]

# Deliberately left out of the models:
#   age  - protected under the Equal Credit Opportunity Act
#   AGE_PROXIES - would bring age back in indirectly
#   apr, lender_apr - set *by* the lender's own risk view, so using them would
#       be circular
#   down_payment_pct - nearly the mirror image of ltv
#   loan_amount and projected_ltv_24m - mostly repeat PTI/income and
#       months_underwater (high variance inflation factors)
#   vehicle_class and condition (new or used) - depreciation_rate is calculated from
#       the class and age of the car, so a regression cannot tell their effects apart
#   trade_in and mileage - work through ltv and vehicle_age_years


def load_raw():
    names = ["borrowers", "vehicles", "loans", "payments", "recoveries"]
    missing = [n for n in names if not (config.RAW_DIR / f"{n}.csv").exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing raw data {missing}. Run: python run_pipeline.py")
    return {n: pd.read_csv(config.RAW_DIR / f"{n}.csv") for n in names}


def months_underwater(df):
    """Months over the life of the loan where the balance exceeds the car's value.

    Compares the amortization schedule with the depreciation guide.
    """
    def column(name):   # shape (loans, 1), so it lines up against every month
        return df[name].to_numpy()[:, None]

    months = np.arange(1, df["term_months"].max() + 1)
    term = column("term_months")
    balance = finance.remaining_balance(column("loan_amount"), column("apr"),
                                        term, months)
    value = finance.projected_value(column("market_value"), column("vehicle_class"),
                                    column("vehicle_age_years"), months)
    return ((balance > value) & (months <= term)).sum(axis=1)


def target_from_payments(payments):
    """Default flag and timing for each loan, taken from its payment history."""
    bad = payments[payments["days_past_due"] >= config.DEFAULT_DPD]
    default_month = bad.groupby("loan_id")["month_on_book"].min()
    payoff = payments[payments["paid_off"] == 1]
    payoff_month = payoff.groupby("loan_id")["month_on_book"].min()
    return default_month, payoff_month


def early_behavior(payments):
    """Summaries of the first EARLY_WINDOW months of each loan."""
    early = payments[payments["month_on_book"] <= config.EARLY_WINDOW]
    grouped = early.assign(late=early["days_past_due"] > 0).groupby("loan_id")
    summary = grouped.agg(
        early_late_months=("late", "sum"),
        early_max_dpd=("days_past_due", "max"),
        paid=("amount_paid", "sum"),
        due=("scheduled_payment", "sum"),
    )
    summary["early_paid_ratio"] = (summary["paid"] / summary["due"]).clip(upper=1.5)
    return summary[EARLY_FEATURES]


def assign_segment(df):
    """Plain-English borrower segments for reporting (first match wins)."""
    return np.select(
        [df["first_time_buyer"] == 1,
         df["employment_type"] == "Retired",
         df["employment_type"].isin(["Self-Employed", "Gig/Contract"]),
         df["employment_type"] == "Hourly",
         df["annual_income"] >= 100_000],
        ["First-Time Buyer", "Retired", "Self-Employed / Gig",
         "Hourly Wage", "High-Income Salaried"],
        default="Core Salaried",
    )


def payment_ratios(df):
    """Payment-to-income and debt-to-income."""
    total = df["existing_monthly_debt"] + df["monthly_payment"]
    return {"pti_ratio": df["monthly_payment"] / df["monthly_income"],
            "dti_ratio": total / df["monthly_income"]}


def build_features(tables):
    validate_tables(tables)
    df = (tables["loans"]
          .merge(tables["borrowers"], on="borrower_id", validate="one_to_one")
          .merge(tables["vehicles"], on="vehicle_id", validate="one_to_one"))

    # Affordability
    df["monthly_income"] = df["annual_income"] / 12
    df["log_income"] = np.log(df["annual_income"])
    df = df.assign(**payment_ratios(df))

    # Collateral
    df["ltv"] = df["loan_amount"] / df["market_value"]
    df["down_payment_pct"] = df["down_payment"] / (df["loan_amount"] + df["down_payment"])
    vclass = df["vehicle_class"].to_numpy()
    age = df["vehicle_age_years"].to_numpy()
    # Share of its value the car is expected to lose over the next year.
    df["depreciation_rate"] = 1 - finance.projected_value(1, vclass, age, 12)
    value_24 = finance.projected_value(df["market_value"], vclass, age, 24)
    balance_24 = finance.remaining_balance(df["loan_amount"], df["apr"],
                                           df["term_months"], 24)
    df["projected_ltv_24m"] = balance_24 / value_24
    df["months_underwater"] = months_underwater(df)

    # Outcome
    default_month, payoff_month = target_from_payments(tables["payments"])
    df["default_month"] = df["loan_id"].map(default_month)
    df["payoff_month"] = df["loan_id"].map(payoff_month)
    df[TARGET] = df["default_month"].notna().astype(int)

    # Early behavior (only meaningful for loans still open after the window)
    df = df.merge(early_behavior(tables["payments"]), left_on="loan_id",
                  right_index=True, how="left")
    closed_early = ((df["default_month"] <= config.EARLY_WINDOW)
                    | (df["payoff_month"] <= config.EARLY_WINDOW))
    df["open_after_early_window"] = (~closed_early).astype(int)

    # Reporting groups
    df["vintage"] = pd.to_datetime(df["origination_date"]).dt.year
    df["credit_tier"] = finance.score_to_tier(df["credit_score"].to_numpy())
    df["borrower_segment"] = assign_segment(df)
    return df


def main():
    config.ensure_dirs()
    df = build_features(load_raw())
    df.to_csv(config.PROCESSED_DIR / "model_dataset.csv", index=False)
    print(f"  model_dataset: {len(df):,} loans, "
          f"default rate {df[TARGET].mean():.2%}")


if __name__ == "__main__":
    main()
