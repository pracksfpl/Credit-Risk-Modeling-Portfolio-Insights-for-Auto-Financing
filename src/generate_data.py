"""Generate a synthetic auto-loan portfolio.

Five tables are written to data/raw/:

  borrowers.csv   one row per borrower (income, credit file, employment)
  vehicles.csv    one row per financed vehicle
  loans.csv       loan terms at origination
  payments.csv    one row per loan per month (the performance history)
  recoveries.csv  repossession results for loans that defaulted

The data is simulated, not real. The idea is to build in the relationships a
lender would expect (weak credit, stretched budgets, negative equity and income
shocks all raise delinquency) with enough randomness that no model can be
close to perfect. Loan sizes, rates, credit mix and default rates were tuned to
published US figures; src/benchmarks.py shows the comparison.
"""

import numpy as np
import pandas as pd
from scipy import stats

from src import config, finance

# Average APR by credit tier, (new car, used car). Published by Experian for the
# second quarter of 2024 (reference 4 in the report).
APR_TABLE = {
    "Deep Subprime": (0.1577, 0.2155),
    "Subprime":      (0.1318, 0.1886),
    "Near Prime":    (0.0983, 0.1392),
    "Prime":         (0.0687, 0.0936),
    "Super Prime":   (0.0525, 0.0713),
}
TERM_RATE_SHIFT = {36: -0.004, 48: -0.003, 60: -0.002, 72: 0.002, 84: 0.007}

# Market conditions differ by origination year. Used cars cost more than the
# depreciation guide says, most of all in 2022.
VINTAGE_RATE_SHIFT = {2022: -0.014, 2023: -0.001, 2024: 0.0}
VINTAGE_USED_PREMIUM = {2022: 0.22, 2023: 0.14, 2024: 0.10}
VINTAGE_RISK_SHIFT = {2022: 0.12, 2023: 0.05, 2024: 0.0}

# Underwriting limits, as shares of gross monthly income.
MAX_PTI = 0.20
MAX_DTI = 0.55


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def score_to_tier(score):
    """Map a credit score to the usual auto-lending tiers."""
    return np.select(
        [np.isnan(score), score <= 500, score <= 600, score <= 660, score <= 780],
        ["No Score", "Deep Subprime", "Subprime", "Near Prime", "Prime"],
        default="Super Prime",
    )


def make_borrowers(n, rng):
    age = np.clip(np.round(19 + rng.gamma(shape=2.8, scale=8.5, size=n)), 19, 80)

    retired = (age >= 60) & (rng.random(n) < np.clip((age - 58) / 15, 0, 0.9))
    working_type = rng.choice(
        ["Salaried", "Hourly", "Self-Employed", "Gig/Contract"],
        size=n, p=[0.56, 0.28, 0.11, 0.05])
    employment = np.where(retired, "Retired", working_type)

    # Income rises with age until the mid-40s, then flattens.
    age_effect = 0.35 * (1 - np.exp(-(age - 19) / 12)) - 0.004 * np.maximum(age - 55, 0)
    type_effect = pd.Series(employment).map(
        {"Salaried": 0.12, "Hourly": -0.18, "Self-Employed": 0.05,
         "Gig/Contract": -0.30, "Retired": -0.22}).to_numpy()
    income_noise = rng.normal(0, 0.40, n)
    income = np.exp(np.log(56_000) + age_effect + type_effect + income_noise)
    income = np.round(np.clip(income, 18_000, 350_000), -2)

    max_history = np.maximum(age - 18, 0.5)
    history = np.round(max_history * rng.beta(4, 2.2, n), 1)

    # Credit score: left-skewed like real bureau scores, and correlated with
    # income and length of credit history.
    latent = (0.40 * income_noise / 0.40 + 0.35 * (history - 16) / 11
              + rng.normal(0, 0.80, n))
    pct = stats.norm.cdf((latent - latent.mean()) / latent.std())
    score = 850 - stats.gamma.ppf(1 - pct, a=2.9, scale=52)
    score = np.round(np.clip(score, 350, 850))

    weakness = (700 - score) / 80   # positive for weaker credit
    delinq = rng.poisson(np.clip(0.18 * np.exp(1.1 * weakness), 0, 3.0))
    utilization = np.clip(rng.beta(2, 4, n) + 0.14 * weakness, 0.0, 1.0)
    open_accounts = np.clip(rng.poisson(7 + 0.05 * (age - 40)), 1, 30)
    inquiries = rng.poisson(np.clip(0.9 + 0.45 * weakness, 0.2, 4))

    emp_years = np.minimum(rng.exponential(5.5, n), np.maximum(age - 18, 0.2))
    emp_years = np.where(employment == "Gig/Contract", emp_years * 0.5, emp_years)
    emp_years = np.where(employment == "Retired", 0.0, np.round(emp_years, 1))

    # Debt-to-income before the new car payment.
    pre_dti = np.clip(rng.beta(3.2, 10, n) + 0.035 * weakness, 0.02, 0.48)
    existing_debt = np.round(pre_dti * income / 12, 0)

    home = np.where(
        rng.random(n) < sigmoid((age - 38) / 9 + (np.log(income) - 11.1)),
        rng.choice(["Mortgage", "Own"], size=n, p=[0.75, 0.25]), "Rent")

    first_time = (rng.random(n) < sigmoid(-(age - 25) / 3 - 0.8)).astype(int)

    return pd.DataFrame({
        "borrower_id": [f"B{i:06d}" for i in range(1, n + 1)],
        "age": age.astype(int),
        "employment_type": employment,
        "employment_length_years": emp_years,
        "annual_income": income,
        "home_ownership": home,
        "credit_score": score,
        "credit_history_years": history,
        "num_delinquencies_2y": delinq,
        "num_open_accounts": open_accounts,
        "recent_inquiries": inquiries,
        "revolving_utilization": np.round(utilization, 3),
        "existing_monthly_debt": existing_debt,
        "first_time_buyer": first_time,
    })


def make_vehicles_and_loans(borrowers, rng):
    n = len(borrowers)
    income = borrowers["annual_income"].to_numpy()
    score = borrowers["credit_score"].to_numpy()
    tier = score_to_tier(score)

    months = pd.date_range(config.FIRST_ORIGINATION, config.LAST_ORIGINATION, freq="MS")
    orig_date = months[rng.integers(0, len(months), n)]
    year = orig_date.year.to_numpy()

    # --- vehicle choice -----------------------------------------------------
    rich = np.clip((np.log(income) - np.log(65_000)) / 0.5, -2, 3)
    classes = np.array(list(config.DEPRECIATION))
    base_p = np.array([0.13, 0.19, 0.36, 0.17, 0.08, 0.07])
    tilt = np.array([-0.45, -0.20, 0.05, 0.05, 0.75, 0.25])
    weights = base_p * np.exp(np.outer(rich, tilt))
    weights /= weights.sum(axis=1, keepdims=True)
    picks = (weights.cumsum(axis=1) < rng.random(n)[:, None]).sum(axis=1)
    vehicle_class = classes[np.minimum(picks, len(classes) - 1)]

    # Largest monthly payment underwriting will allow.
    monthly_income = income / 12
    payment_cap = np.minimum(
        MAX_PTI * monthly_income,
        MAX_DTI * monthly_income - borrowers["existing_monthly_debt"].to_numpy())

    p_new = sigmoid(-0.35 + 0.008 * (np.nan_to_num(score, nan=680) - 705) + 0.5 * rich)
    # Buyers limited to under about $500 a month shop for used cars.
    is_new = (rng.random(n) < p_new) & (payment_cap > 500)
    used_age = np.clip(1 + rng.gamma(2.0, 1.4, n), 1, 12)
    age_years = np.where(is_new, 0.0, np.round(used_age))

    base_msrp = pd.Series(vehicle_class).map(
        {k: v["msrp"] for k, v in config.DEPRECIATION.items()}).to_numpy()
    msrp = base_msrp * np.exp(0.10 * rich + rng.normal(0, 0.12, n))
    market_value = msrp * finance.retention(vehicle_class, age_years)
    premium = pd.Series(year).map(VINTAGE_USED_PREMIUM).to_numpy()
    market_value = market_value * np.where(is_new, 1.0, 1 + premium)
    mileage = np.where(is_new, rng.integers(5, 300, n),
                       np.maximum(age_years * rng.normal(12_000, 3_000, n), 2_000))

    # --- loan structure -----------------------------------------------------
    safe_score = np.where(np.isnan(score), 640, score)
    down_mean = np.clip(0.10 + 0.0005 * (safe_score - 700) + 0.02 * rich, 0.03, 0.35)
    down_pct = rng.beta(down_mean * 9, (1 - down_mean) * 9)
    down_pct = np.where(rng.random(n) < 0.09, 0.0, down_pct)
    # Some buyers roll negative equity from their trade-in into the new loan.
    rolled = np.where(rng.random(n) < 0.14, rng.uniform(0.05, 0.28, n), 0.0)
    amount = market_value * (1.08 - down_pct + rolled)   # 8% taxes and fees

    term_choices = np.array([36, 48, 60, 72, 84])
    expensive = np.clip((amount - 30_000) / 15_000, -1.5, 2) + (safe_score < 660) * 0.4
    term_weights = np.array([0.07, 0.13, 0.30, 0.37, 0.13]) * np.exp(
        np.outer(expensive, [-0.9, -0.5, 0.0, 0.35, 0.6]))
    term_weights /= term_weights.sum(axis=1, keepdims=True)
    term_pick = (term_weights.cumsum(axis=1) < rng.random(n)[:, None]).sum(axis=1)
    term = term_choices[np.minimum(term_pick, 4)]
    # Loans on cars 8 or more years old are limited to 60 months.
    term = np.where((age_years >= 8) & (term > 60), 60, term)

    apr_tier = np.where(tier == "No Score", "Near Prime", tier)
    new_rate = pd.Series(apr_tier).map({k: v[0] for k, v in APR_TABLE.items()}).to_numpy()
    used_rate = pd.Series(apr_tier).map({k: v[1] for k, v in APR_TABLE.items()}).to_numpy()
    apr = np.where(is_new, new_rate, used_rate)
    apr += pd.Series(year).map(VINTAGE_RATE_SHIFT).to_numpy()
    apr += pd.Series(term).map(TERM_RATE_SHIFT).to_numpy()
    apr += rng.normal(0, 0.008, n)
    lender_apr = np.round(np.clip(apr, 0.029, 0.249), 4)
    # 0% promotions on new cars for top credit. The carmaker pays the lender the
    # interest it gives up, so the lender still earns `lender_apr`.
    promo = is_new & (safe_score > 740) & (rng.random(n) < 0.12)
    apr = np.where(promo, 0.0, lender_apr)

    # A buyer over the payment limit picks a cheaper car, so the price and the
    # loan shrink together and the LTV is unchanged.
    payment = finance.monthly_payment(amount, apr, term)
    scale = np.where(payment > payment_cap,
                     rng.uniform(0.70, 1.0, n) * payment_cap / payment, 1.0)
    msrp, market_value = msrp * scale, np.round(market_value * scale, -1)
    amount = np.round(amount * scale, 0)
    down_payment = np.maximum(market_value * (1.08 + rolled) - amount, 0)
    payment = np.round(finance.monthly_payment(amount, apr, term), 2)

    vehicles = pd.DataFrame({
        "vehicle_id": [f"V{i:06d}" for i in range(1, n + 1)],
        "vehicle_class": vehicle_class,
        "condition": np.where(is_new, "New", "Used"),
        "model_year": (year - age_years).astype(int),
        "vehicle_age_years": age_years.astype(int),
        "mileage": np.round(mileage, -1).astype(int),
        "msrp": np.round(msrp, -1),
        "market_value": market_value,
    })

    loans = pd.DataFrame({
        "loan_id": [f"L{i:06d}" for i in range(1, n + 1)],
        "borrower_id": borrowers["borrower_id"],
        "vehicle_id": vehicles["vehicle_id"],
        "origination_date": orig_date.strftime("%Y-%m-%d"),
        "channel": rng.choice(["Dealer", "Direct"], size=n, p=[0.76, 0.24]),
        "loan_amount": amount,
        "down_payment": np.round(down_payment, 0),
        "term_months": term.astype(int),
        "apr": apr,
        "lender_apr": lender_apr,
        "monthly_payment": payment,
    })
    return vehicles, loans


def baseline_risk(borrowers, vehicles, loans, rng):
    """Latent risk score for each loan (the models never see this)."""
    income = borrowers["annual_income"].to_numpy() / 12
    score = borrowers["credit_score"].to_numpy()
    pti = loans["monthly_payment"].to_numpy() / income
    dti = (borrowers["existing_monthly_debt"].to_numpy()
           + loans["monthly_payment"].to_numpy()) / income
    ltv = loans["loan_amount"].to_numpy() / vehicles["market_value"].to_numpy()

    emp_effect = borrowers["employment_type"].map(
        {"Salaried": 0.0, "Hourly": 0.15, "Self-Employed": 0.18,
         "Gig/Contract": 0.35, "Retired": -0.20}).to_numpy()
    class_effect = vehicles["vehicle_class"].map(
        {"Compact": 0.05, "Sedan": 0.02, "SUV": -0.03, "Pickup": -0.08,
         "Luxury": 0.15, "Electric": 0.05}).to_numpy()

    z = (-0.0070 * (score - 700)
         - 0.0045 * np.maximum(score - 680, 0)
         + 7.0 * np.maximum(pti - 0.09, 0)
         + 1.8 * (dti - 0.34)
         + 3.5 * np.maximum(dti - 0.45, 0)
         + 1.3 * (ltv - 1.0)
         + 0.20 * np.minimum(borrowers["num_delinquencies_2y"], 4)
         + 0.60 * (borrowers["revolving_utilization"] - 0.4)
         - 0.035 * np.minimum(borrowers["employment_length_years"], 10)
         + 0.30 * borrowers["first_time_buyer"]
         + emp_effect + class_effect
         + 0.22 * (loans["term_months"] >= 72)
         + 0.10 * (loans["channel"] == "Dealer")
         # Weak credit AND little equity is worse than the sum of the parts.
         + 0.55 * ((score < 620) & (ltv > 1.15)))
    # Things no lender observes (health, family, habits).
    return np.asarray(z) + rng.normal(0, 0.45, len(loans))


def simulate_payments(borrowers, vehicles, loans, rng):
    """Month-by-month delinquency simulation.

    Each loan is in one state: current (0), 30 days past due, 60 days past
    due, or 90+ (default). Every month it can stay, roll forward, or cure.
    """
    n = len(loans)
    z = baseline_risk(borrowers, vehicles, loans, rng)
    year = pd.to_datetime(loans["origination_date"]).dt.year.to_numpy()
    vintage = pd.Series(year).map(VINTAGE_RISK_SHIFT).to_numpy()

    amount = loans["loan_amount"].to_numpy()
    apr = loans["apr"].to_numpy()
    term = loans["term_months"].to_numpy()
    installment = loans["monthly_payment"].to_numpy()
    vclass = vehicles["vehicle_class"].to_numpy()
    age0 = vehicles["vehicle_age_years"].to_numpy()
    value0 = vehicles["market_value"].to_numpy()
    used_2022 = (year == 2022) & (vehicles["condition"].to_numpy() == "Used")

    # Chance each month of a job loss / medical bill / other income shock.
    shock_rate = borrowers["employment_type"].map(
        {"Salaried": 0.0040, "Hourly": 0.0065, "Self-Employed": 0.0065,
         "Gig/Contract": 0.0095, "Retired": 0.0025}).to_numpy()

    state = np.zeros(n, dtype=int)          # 0, 1, 2 = payments behind
    shocked = np.zeros(n, dtype=bool)
    active = np.ones(n, dtype=bool)
    records = []

    for month in range(1, config.PERFORMANCE_MONTHS + 1):
        shocked |= rng.random(n) < shock_rate

        value = finance.projected_value(value0, vclass, age0, month)
        # The 2022 used-car price bubble deflates over the following two years.
        value = value * np.where(used_2022, 1 - 0.09 * min(month / 24, 1), 1.0)
        balance_now = finance.remaining_balance(amount, apr, term, month)
        underwater = np.clip(balance_now / value - 1, 0, 0.5)

        seasoning = -1.1 * np.exp(-month / 4) - 0.012 * max(month - 15, 0)
        miss_logit = (-5.36 + 0.62 * z + vintage + seasoning + 1.9 * shocked
                      + 0.5 * underwater)
        roll_30 = sigmoid(-0.90 + 0.22 * z + 1.2 * underwater + 0.9 * shocked)
        roll_60 = sigmoid(-0.30 + 0.18 * z + 1.2 * underwater + 0.7 * shocked)

        u = rng.random(n)
        u2 = rng.random(n)
        new_state = state.copy()

        # From current: miss a payment?
        missed = (state == 0) & (u < sigmoid(miss_logit))
        new_state[missed] = 1
        # From 30: roll to 60, cure, or keep paying one month behind.
        roll_a = (state == 1) & (u < roll_30)
        cure_a = (state == 1) & ~roll_a & (u2 < 0.65)
        new_state[roll_a] = 2
        new_state[cure_a] = 0
        # From 60: roll to 90 (default), cure, or stay at 60.
        roll_b = (state == 2) & (u < roll_60)
        cure_b = (state == 2) & ~roll_b & (u2 < 0.30)
        new_state[roll_b] = 3
        new_state[cure_b] = 0

        # Borrowers who are current sometimes pay off early (sell / refinance).
        payoff_rate = 0.007 + 0.004 * (borrowers["credit_score"].to_numpy() > 740)
        payoff = (state == 0) & (new_state == 0) & (rng.random(n) < payoff_rate)

        # Cash received this month.
        paid = np.zeros(n)
        paid[(state == 0) & (new_state == 0)] = 1.0
        partial = missed & (rng.random(n) < 0.30)
        paid[partial] = rng.uniform(0.2, 0.8, partial.sum())
        paid[(state == 1) & (new_state == 1)] = 1.0
        paid[(state == 2) & (new_state == 2)] = 1.0
        paid[cure_a] = 2.0      # current payment plus the one that was missed
        paid[cure_b] = 3.0
        paid = paid * installment

        installments_covered = month - np.minimum(new_state, 3)
        balance = finance.remaining_balance(amount, apr, term, installments_covered)
        payoff_amount = balance.copy()
        paid = np.where(payoff, installment + payoff_amount, paid)
        balance = np.where(payoff, 0.0, balance)

        idx = np.flatnonzero(active)
        records.append(pd.DataFrame({
            "loan_id": loans["loan_id"].to_numpy()[idx],
            "month_on_book": month,
            "scheduled_payment": installment[idx],
            "amount_paid": np.round(paid[idx], 2),
            "days_past_due": np.minimum(new_state[idx], 3) * 30,
            "balance": np.round(balance[idx], 2),
            "paid_off": payoff[idx].astype(int),
            "vehicle_value": np.round(value[idx], 0),
        }))

        state = new_state
        active &= ~(payoff | (state >= 3))

    payments = pd.concat(records, ignore_index=True)
    return payments.sort_values(["loan_id", "month_on_book"], ignore_index=True)


def make_recoveries(payments, rng):
    """What the lender gets back after repossessing a defaulted vehicle."""
    defaults = payments[payments["days_past_due"] >= config.DEFAULT_DPD]
    n = len(defaults)
    # Repossessed cars sell wholesale, well below the guide's retail value.
    auction_ratio = np.clip(rng.normal(0.68, 0.10, n), 0.35, 0.95)
    # About 8% of vehicles are never recovered (hidden, wrecked, stolen).
    lost = rng.random(n) < 0.08
    proceeds = np.where(lost, 0.0, defaults["vehicle_value"].to_numpy() * auction_ratio)
    return pd.DataFrame({
        "loan_id": defaults["loan_id"].to_numpy(),
        "default_month": defaults["month_on_book"].to_numpy(),
        "balance_at_default": defaults["balance"].to_numpy(),
        "auction_proceeds": np.round(proceeds, 2),
        "collection_costs": float(config.REPO_COSTS),
    })


def application_view(borrowers, rng):
    """What the lender sees: thin credit files and some blank fields.

    The simulation keeps the full record, because how a borrower behaves does
    not depend on whether the credit bureau has a file on them.
    """
    seen = borrowers.copy()
    n = len(seen)
    seen.loc[rng.random(n) < 0.04, "employment_length_years"] = np.nan
    seen.loc[rng.random(n) < 0.02, "revolving_utilization"] = np.nan

    thin_file = rng.random(n) < np.where(seen["first_time_buyer"] == 1, 0.09, 0.006)
    seen.loc[thin_file, ["credit_score", "revolving_utilization"]] = np.nan
    seen.loc[thin_file, "num_delinquencies_2y"] = 0
    seen.loc[thin_file, "num_open_accounts"] = 1
    seen.loc[thin_file, "credit_history_years"] = np.round(
        rng.uniform(0, 0.5, thin_file.sum()), 1)
    return seen


def generate(n_loans=config.N_LOANS, seed=config.RANDOM_SEED):
    """Build every raw table and return them in a dictionary."""
    rng = np.random.default_rng(seed)
    borrowers = make_borrowers(n_loans, rng)
    applications = application_view(borrowers, rng)
    vehicles, loans = make_vehicles_and_loans(applications, rng)
    payments = simulate_payments(borrowers, vehicles, loans, rng)
    recoveries = make_recoveries(payments, rng)
    payments = payments.drop(columns="vehicle_value")
    return {"borrowers": applications, "vehicles": vehicles, "loans": loans,
            "payments": payments, "recoveries": recoveries}


def main():
    config.ensure_dirs()
    tables = generate()
    for name, frame in tables.items():
        frame.to_csv(config.RAW_DIR / f"{name}.csv", index=False)
        print(f"  {name:<11} {len(frame):>8,} rows")


if __name__ == "__main__":
    main()
