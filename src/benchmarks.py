"""Compare the simulated 2024 loans with published US auto-finance figures.

The published numbers were copied by hand from Experian's "State of the Automotive
Finance Market" for the fourth quarter of 2024 (loans only, no leases), the New York
Fed's household debt report for the same quarter, and a 2021 study of subprime auto
loans by the Consumer Financial Protection Bureau (CFPB).
"""

import pandas as pd

from src import config
from src.features import TARGET, load_raw
from src.utils import load_processed, save_table

# measure: (unit, new-car loans, used-car loans)
EXPERIAN = {
    "Average loan": ("dollars", 41_572, 26_468),
    "Average loan / average car value": ("percent", 0.970, 1.026),
    "Average monthly payment": ("dollars", 742, 525),
    "Average APR": ("rate", 0.0635, 0.1162),
    "Average term in months": ("months", 68.0, 67.2),
    "Average credit score": ("score", 748, 691),
    "Super prime share": ("percent", 0.4687, 0.2257),
    "Prime share": ("percent", 0.3657, 0.3701),
    "Near prime share": ("percent", 0.1088, 0.1875),
    "Subprime and deep subprime share": ("percent", 0.0568, 0.2167),
}
# From Experian (the first two), the New York Fed and the CFPB.
LATE_PAYMENTS = {
    "30 days late in a typical month": 0.0317,
    "60 days late in a typical month": 0.0099,
    "Reaching 90+ days late, per year": 0.0296,
    "Ever 60+ days late, credit score up to 620": 0.27,
}


def loan_measures(df):
    """The Experian measures for one group of simulated loans."""
    scored = df.loc[df["credit_tier"] != "No Score", "credit_tier"]
    share = scored.value_counts(normalize=True)
    return {
        "Average loan": df["loan_amount"].mean(),
        "Average loan / average car value":
            df["loan_amount"].mean() / df["market_value"].mean(),
        "Average monthly payment": df["monthly_payment"].mean(),
        "Average APR": df["apr"].mean(),
        "Average term in months": df["term_months"].mean(),
        "Average credit score": df["credit_score"].mean(),
        "Super prime share": share["Super Prime"],
        "Prime share": share["Prime"],
        "Near prime share": share["Near Prime"],
        "Subprime and deep subprime share": share["Subprime"] + share["Deep Subprime"],
    }


def late_measures(df, payments):
    """The late-payment measures for one group of simulated loans."""
    payments = payments[payments["loan_id"].isin(df["loan_id"])]
    days_late = payments["days_past_due"]
    open_months = days_late[days_late < config.DEFAULT_DPD]
    worst = days_late.groupby(payments["loan_id"]).max()
    low_scores = df.loc[df["credit_score"] <= 620, "loan_id"]
    return {
        "30 days late in a typical month": (open_months == 30).mean(),
        "60 days late in a typical month": (open_months == 60).mean(),
        "Reaching 90+ days late, per year":
            df[TARGET].mean() * 12 / config.PERFORMANCE_MONTHS,
        "Ever 60+ days late, credit score up to 620": (worst[low_scores] >= 60).mean(),
    }


def compare(df, payments):
    new, used = (loan_measures(df[df["condition"] == c]) for c in ("New", "Used"))
    loans = pd.DataFrame([
        {"measure": name, "unit": unit, "new_simulated": new[name],
         "new_published": published_new, "used_simulated": used[name],
         "used_published": published_used}
        for name, (unit, published_new, published_used) in EXPERIAN.items()])
    simulated = late_measures(df, payments)
    late = pd.DataFrame([
        {"measure": name, "simulated": simulated[name], "published": published}
        for name, published in LATE_PAYMENTS.items()])
    return loans, late


def main():
    df = load_processed("model_dataset")
    loans, late = compare(df[df["vintage"] == config.TEST_VINTAGE],
                          load_raw()["payments"])
    save_table(loans, "benchmarks")
    save_table(late, "benchmarks_late")
    print(loans.drop(columns="unit").round(3).to_string(index=False))
    print(late.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
