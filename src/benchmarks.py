"""Compare the simulation with published US figures.

The published numbers were copied by hand from Experian's "State of the Automotive
Finance Market" for the fourth quarter of 2024 (loans only, no leases), the New York
Fed's household debt report for the same quarter, a 2021 study of subprime auto loans
by the Consumer Financial Protection Bureau (CFPB) and iSeeCars' 2025 depreciation
study. The report lists the links.
"""

import pandas as pd

from src import config, finance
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
# measure: (unit, published rate). From Experian (the first five), the New York Fed
# (90+ days) and the CFPB (last row). Experian's rates by type of car do not average to
# its overall rate, so only the ratios between them are compared.
LATE_PAYMENTS = {
    "30 days late in a typical month": ("percent", 0.0317),
    "60 days late in a typical month": ("percent", 0.0099),
    "60 days late, used cars / new cars": ("times", 0.0176 / 0.0088),
    "60 days late, compacts and sedans / SUVs": ("times", 0.0199 / 0.0113),
    "60 days late, pickups / SUVs": ("times", 0.0102 / 0.0113),
    "Reaching 90+ days late, per year": ("percent", 0.0296),
    "Ever 60+ days late, credit score up to 620": ("percent", 0.27),
}
# Share of value lost in the first five years, from iSeeCars. It has no figure for
# compacts, sedans or luxury cars.
FIVE_YEAR_LOSS = {"Electric": 0.588, "SUV": 0.489, "Pickup": 0.404}
FIVE_YEAR_LOSS_ALL = 0.456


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
    """The late-payment measures for the simulated loans."""
    worst = payments.groupby("loan_id")["days_past_due"].max()
    low_scores = df.loc[df["credit_score"] <= 620, "loan_id"]
    still_open = payments[payments["days_past_due"] < config.DEFAULT_DPD].merge(
        df[["loan_id", "condition", "vehicle_class"]], on="loan_id")
    late_60 = still_open["days_past_due"] == 60
    condition = late_60.groupby(still_open["condition"]).mean()
    body = late_60.groupby(still_open["vehicle_class"].replace(
        {"Compact": "Car", "Sedan": "Car"})).mean()
    return {
        "30 days late in a typical month": (still_open["days_past_due"] == 30).mean(),
        "60 days late in a typical month": late_60.mean(),
        "60 days late, used cars / new cars": condition["Used"] / condition["New"],
        "60 days late, compacts and sedans / SUVs": body["Car"] / body["SUV"],
        "60 days late, pickups / SUVs": body["Pickup"] / body["SUV"],
        "Reaching 90+ days late, per year":
            df[TARGET].mean() * 12 / config.PERFORMANCE_MONTHS,
        "Ever 60+ days late, credit score up to 620": (worst[low_scores] >= 60).mean(),
    }


def compare_loans(df):
    new, used = (loan_measures(df[df["condition"] == c]) for c in ("New", "Used"))
    return pd.DataFrame([
        {"measure": name, "unit": unit, "new_simulated": new[name],
         "new_published": published_new, "used_simulated": used[name],
         "used_published": published_used}
        for name, (unit, published_new, published_used) in EXPERIAN.items()])


def compare_late_payments(df, payments):
    simulated = late_measures(df, payments)
    return pd.DataFrame([
        {"measure": name, "unit": unit, "simulated": simulated[name],
         "published": published}
        for name, (unit, published) in LATE_PAYMENTS.items()])


def depreciation_guide(df):
    """Share of value lost by vehicle class and age, next to the published losses."""
    classes = list(config.DEPRECIATION)
    kept = {age: finance.retention(classes, age) for age in (1, 2, 5, 8, 9)}
    guide = pd.DataFrame({
        "vehicle_class": classes,
        "year_1": 1 - kept[1],
        "years_2_to_7": 1 - kept[2] / kept[1],
        "year_8_on": 1 - kept[9] / kept[8],
        "five_years": 1 - kept[5],
        "published": [FIVE_YEAR_LOSS.get(name) for name in classes],
    }).sort_values("five_years", ascending=False)
    share = df["vehicle_class"].value_counts(normalize=True)
    average = (guide.set_index("vehicle_class")["five_years"] * share).sum()
    guide.loc[len(guide)] = {"vehicle_class": "Average of my loans",
                             "five_years": average, "published": FIVE_YEAR_LOSS_ALL}
    return guide


def main():
    df = load_processed("model_dataset")
    # Loan sizes and rates change by year. Experian's late payments cover loans made in
    # any year, so those are compared with all of mine.
    tables = {
        "benchmarks": compare_loans(df[df["vintage"] == config.TEST_VINTAGE]),
        "benchmarks_late": compare_late_payments(df, load_raw()["payments"]),
        "depreciation_guide": depreciation_guide(df),
    }
    for name, table in tables.items():
        save_table(table, name)
        print(table.drop(columns="unit", errors="ignore").round(4)
              .to_string(index=False, na_rep=""))


if __name__ == "__main__":
    main()
