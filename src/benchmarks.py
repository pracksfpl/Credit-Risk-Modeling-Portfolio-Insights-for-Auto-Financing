"""Compare the simulated 2024 loans with published US auto-finance figures.

The published numbers were copied by hand from public web pages. The last
column is the reference number of the source in the report's reference list.
"""

import pandas as pd

from src import config
from src.features import TARGET
from src.utils import load_processed, save_table

# (measure, unit, published value, reference)
PUBLISHED = [
    ("Average new-car loan", "dollars", 41_068, 1),
    ("Average used-car loan", "dollars", 26_091, 1),
    ("Average new-car payment", "dollars", 737, 1),
    ("Average used-car payment", "dollars", 520, 1),
    ("Average new-car APR", "percent", 0.0661, 1),
    ("Average used-car APR", "percent", 0.117, 2),
    ("Prime and super prime share", "whole percent", 0.71, 1),
    ("Reached 90+ days late, per year", "percent", 0.0296, 3),
]


def simulated_values(df):
    """The same measures for one vintage of simulated loans."""
    new, used = df[df["condition"] == "New"], df[df["condition"] == "Used"]
    return {
        "Average new-car loan": new["loan_amount"].mean(),
        "Average used-car loan": used["loan_amount"].mean(),
        "Average new-car payment": new["monthly_payment"].mean(),
        "Average used-car payment": used["monthly_payment"].mean(),
        "Average new-car APR": new["apr"].mean(),
        "Average used-car APR": used["apr"].mean(),
        "Prime and super prime share":
            df["credit_tier"].isin(["Prime", "Super Prime"]).mean(),
        "Reached 90+ days late, per year":
            df[TARGET].mean() * 12 / config.PERFORMANCE_MONTHS,
    }


def compare(df):
    simulated = simulated_values(df)
    return pd.DataFrame([
        {"measure": measure, "unit": unit, "simulated": simulated[measure],
         "published": published, "reference": reference}
        for measure, unit, published, reference in PUBLISHED])


def main():
    df = load_processed("model_dataset")
    table = compare(df[df["vintage"] == config.TEST_VINTAGE])
    save_table(table, "benchmarks")
    for row in table.itertuples():
        show = "{:,.0f}" if row.unit == "dollars" else "{:.1%}"
        print(f"  {row.measure:<32} {show.format(row.simulated):>8} simulated, "
              f"{show.format(row.published):>8} published")


if __name__ == "__main__":
    main()
