"""Compare the simulation with published US figures.

I copied the published numbers by hand. Most come from Experian's "State of the
Automotive Finance Market" for the fourth quarter of 2024 (loans only, no leases). The
report lists the links to every source.
"""

import pandas as pd

from src import config, finance
from src.features import TARGET, load_raw
from src.utils import load_processed, save_table

# measure: (unit, new-car loans, used-car loans). Edmunds reports the down payments,
# Experian all the others.
LOANS = {
    "Average down payment": ("dollars", 6_856, 4_219),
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
# Experian's average loan by credit tier, (new cars, used cars).
LOAN_BY_TIER = {
    "Deep Subprime": (34_323, 20_199),
    "Subprime": (38_688, 22_051),
    "Near Prime": (43_405, 25_187),
    "Prime": (43_695, 27_681),
    "Super Prime": (39_889, 28_712),
}
# Experian's average used-car loan by the age of the car in model years, for 2024.
LOAN_BY_CAR_AGE = {"up to 3": 32_381, "4 to 8": 24_198, "9 or more": 19_376}
# From the CFPB's data on 2018-2022 loans: (share of loans, average loan-to-value, share
# of the new-car loans sent to repossession within two years).
TRADE_INS = {
    "No trade-in": (0.563, 1.017, 0.030),
    "Positive equity": (0.321, 0.891, 0.013),
    "Negative equity": (0.116, 1.193, 0.043),
}
# What happens after a loan is made. measure: (unit, published, source), where the source
# is a key of REFERENCES in src/report.py. Experian's rates by type of car do not average
# to its overall rate, so only the ratios between them are compared.
PERFORMANCE = {
    "30 days late in a typical month": ("percent", 0.0317, "experian"),
    "60 days late in a typical month": ("percent", 0.0099, "experian"),
    "60 days late, used cars / new cars": ("times", 0.0176 / 0.0088, "experian"),
    "60 days late, compacts and sedans / SUVs":
        ("times", 0.0199 / 0.0113, "experian"),
    "60 days late, pickups / SUVs": ("times", 0.0102 / 0.0113, "experian"),
    "Reaching 90+ days late, per year": ("percent", 0.0296, "new york fed"),
    "Ever 60+ days late, credit score up to 620": ("percent", 0.27, "cfpb"),
    "Paid off early, first 12 months": ("percent", 0.15, "prepayments"),
    "Paid off early, months 13-24 of 72-month loans":
        ("percent", 0.182, "prepayments"),
    "Recovered after a default, credit score above 660": ("percent", 0.4938, "kbra"),
    "Recovered after a default, credit score up to 600": ("percent", 0.3614, "kbra"),
    "Average debt left after the car is sold": ("dollars", 11_340, "repossessions"),
}
# Share of value lost in the first five years, from iSeeCars. It has no figure for
# compacts, sedans or luxury cars.
FIVE_YEAR_LOSS = {"Electric": 0.588, "SUV": 0.489, "Pickup": 0.404}
FIVE_YEAR_LOSS_ALL = 0.456


def loan_measures(df):
    """The measures in LOANS for one group of simulated loans."""
    scored = df.loc[df["credit_tier"] != "No Score", "credit_tier"]
    share = scored.value_counts(normalize=True)
    return {
        "Average down payment": df["down_payment"].mean(),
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
    """How often the simulated borrowers fall behind."""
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
        "Reaching 90+ days late, per year": df[TARGET].sum() / (len(still_open) / 12),
        "Ever 60+ days late, credit score up to 620": (worst[low_scores] >= 60).mean(),
    }


def payoff_measures(df, payments):
    """Share of loans paid off early, in year 1 and in year 2 of those still open."""
    last = payments.groupby("loan_id").agg(month=("month_on_book", "max"),
                                           paid_off=("paid_off", "max"))
    last = df.set_index("loan_id")[["term_months"]].join(last)
    still_open = last[(last["month"] > 12) & (last["term_months"] == 72)]
    return {
        "Paid off early, first 12 months":
            ((last["paid_off"] == 1) & (last["month"] <= 12)).mean(),
        "Paid off early, months 13-24 of 72-month loans": still_open["paid_off"].mean(),
    }


def recovery_measures(df, recoveries):
    """Share of the balance a default gives back after fees, and the debt that is left."""
    data = recoveries.merge(df[["loan_id", "credit_score"]], on="loan_id")
    data["kept"] = data["auction_proceeds"] - data["collection_costs"]

    def recovered(group):
        return group["kept"].sum() / group["balance_at_default"].sum()

    debt_left = data["balance_at_default"] - data["kept"]
    return {
        "Recovered after a default, credit score above 660":
            recovered(data[data["credit_score"] > 660]),
        "Recovered after a default, credit score up to 600":
            recovered(data[data["credit_score"] <= 600]),
        "Average debt left after the car is sold":
            debt_left[(data["auction_proceeds"] > 0) & (debt_left > 0)].mean(),
    }


def compare_loans(df):
    new, used = (loan_measures(df[df["condition"] == c]) for c in ("New", "Used"))
    return pd.DataFrame([
        {"measure": name, "unit": unit, "new_simulated": new[name],
         "new_published": published_new, "used_simulated": used[name],
         "used_published": published_used}
        for name, (unit, published_new, published_used) in LOANS.items()])


def compare_loan_by_tier(df):
    simulated = df.groupby(["credit_tier", "condition"])["loan_amount"].agg(
        loans="size", simulated="mean").reset_index()
    published = pd.DataFrame(LOAN_BY_TIER, index=["New", "Used"]).unstack()
    published = published.rename_axis(["credit_tier", "condition"]).reset_index(
        name="published")
    return published.merge(simulated, on=["credit_tier", "condition"])


def compare_loan_by_car_age(df):
    used = df[df["condition"] == "Used"]
    age = pd.cut(used["vehicle_age_years"], [0, 3, 8, 99], labels=list(LOAN_BY_CAR_AGE))
    table = used.groupby(age, observed=False)["loan_amount"].agg(
        loans="size", simulated="mean")
    return table.assign(published=LOAN_BY_CAR_AGE.values()).reset_index()


def compare_trade_ins(df):
    """Repossession is the closest published figure to my defaults on new-car loans."""
    groups = df.groupby("trade_in")
    simulated = pd.DataFrame({
        "share": groups.size() / len(df),
        "ltv": groups["ltv"].mean(),
        "new_car_defaults": df[df["condition"] == "New"].groupby("trade_in")[TARGET].mean(),
    })
    published = pd.DataFrame(TRADE_INS, index=[
        "published_share", "published_ltv", "published_repossessions"]).T
    return simulated.reindex(list(TRADE_INS)).join(published).reset_index()


def compare_performance(df, payments, recoveries):
    simulated = {**late_measures(df, payments), **payoff_measures(df, payments),
                 **recovery_measures(df, recoveries)}
    return pd.DataFrame([
        {"measure": name, "unit": unit, "simulated": simulated[name],
         "published": published, "source": source}
        for name, (unit, published, source) in PERFORMANCE.items()])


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
    df, raw = load_processed("model_dataset"), load_raw()
    # Loan sizes and rates change by year, so those compare the same year. What happens
    # after a loan is made is compared for all my loans.
    latest = df[df["vintage"] == config.TEST_VINTAGE]
    tables = {
        "benchmarks": compare_loans(latest),
        "benchmarks_by_tier": compare_loan_by_tier(latest),
        "benchmarks_by_car_age": compare_loan_by_car_age(latest),
        "benchmarks_trade_in": compare_trade_ins(df),
        "benchmarks_performance": compare_performance(df, raw["payments"],
                                                      raw["recoveries"]),
        "depreciation_guide": depreciation_guide(df),
    }
    for name, table in tables.items():
        save_table(table, name)
        print(table.drop(columns="unit", errors="ignore").round(4)
              .to_string(index=False, na_rep=""))


if __name__ == "__main__":
    main()
