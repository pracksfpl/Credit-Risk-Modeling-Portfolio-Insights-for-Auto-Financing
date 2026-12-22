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
close to perfect. Credit mix, loan sizes, rates, terms, late payments, early
payoffs and recoveries were tuned to published US figures; src/benchmarks.py shows
the comparison.
"""

import numpy as np
import pandas as pd
from scipy import stats

from src import config, finance

# Share of auto loans at or below each credit score. The middle four cutoffs are
# the usual tier limits (Experian, fourth quarter of 2024).
SCORE_CUTOFFS = [400, 500, 600, 660, 780, 850]
SHARE_BELOW = [0, 0.020, 0.158, 0.316, 0.685, 1]

# Average APR by credit tier, (new car, used car). Experian, second quarter of 2024.
APR_TABLE = {
    "Deep Subprime": (0.1577, 0.2155),
    "Subprime":      (0.1318, 0.1886),
    "Near Prime":    (0.0983, 0.1392),
    "Prime":         (0.0687, 0.0936),
    "Super Prime":   (0.0525, 0.0713),
}
TERM_RATE_SHIFT = {36: -0.004, 48: -0.003, 60: -0.002, 72: 0.002, 84: 0.007}

# Market conditions differ by origination year. Used cars cost more than the
# depreciation guide says, most of all in 2022. The premium was tuned until the
# average used car cost what Experian reports.
VINTAGE_RATE_SHIFT = {2022: -0.014, 2023: -0.001, 2024: 0.0}
VINTAGE_USED_PREMIUM = {2022: 0.20, 2023: 0.16, 2024: 0.13}
VINTAGE_RISK_SHIFT = {2022: 0.12, 2023: 0.05, 2024: 0.0}

# Share of each vehicle class for a typical buyer, (new cars, used cars). The new-car
# shares are based on Experian's split of new financing in 2024.
VEHICLE_MIX = {
    "Compact":  (0.065, 0.10),
    "Sedan":    (0.100, 0.19),
    "SUV":      (0.510, 0.43),
    "Pickup":   (0.190, 0.18),
    "Luxury":   (0.090, 0.08),
    "Electric": (0.045, 0.02),
}

# Chance each month that a loan with no missed payment is paid off early. A Federal
# Reserve study finds that this is about half as likely for new cars as for used ones.
PAYOFF_RATE = {"New": 0.010, "Used": 0.020}

# Underwriting limits, as shares of gross monthly income.
MAX_PTI = 0.20
MAX_DTI = 0.55


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def lookup(keys, table):
    """The dictionary value for every key, as an array."""
    return pd.Series(np.asarray(keys)).map(table).to_numpy()


def pick_weighted(choices, weights, rng):
    """One random choice per row, where every row has its own weights."""
    weights = weights / weights.sum(axis=1, keepdims=True)
    picks = (weights.cumsum(axis=1) < rng.random(len(weights))[:, None]).sum(axis=1)
    return np.array(choices)[np.minimum(picks, len(choices) - 1)]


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
    type_effect = lookup(employment, {
        "Salaried": 0.12, "Hourly": -0.18, "Self-Employed": 0.05,
        "Gig/Contract": -0.30, "Retired": -0.22})
    income_noise = rng.normal(0, 0.40, n)
    income = np.exp(np.log(56_000) + age_effect + type_effect + income_noise)
    income = np.round(np.clip(income, 18_000, 350_000), -2)

    max_history = np.maximum(age - 18, 0.5)
    history = np.round(max_history * rng.beta(4, 2.2, n), 1)

    # Credit scores follow the published mix. Borrowers with more income and a
    # longer credit history tend to rank higher.
    latent = (0.40 * income_noise / 0.40 + 0.35 * (history - 16) / 11
              + rng.normal(0, 0.80, n))
    rank = stats.norm.cdf((latent - latent.mean()) / latent.std())
    score = np.round(np.interp(rank, SHARE_BELOW, SCORE_CUTOFFS))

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


def wealth(borrowers):
    """Income relative to $65,000, on a log scale (0 = typical)."""
    income = borrowers["annual_income"].to_numpy()
    return np.clip((np.log(income) - np.log(65_000)) / 0.5, -2, 3)


def choose_vehicles(borrowers, payment_cap, year, rng):
    """New or used, then the vehicle class, age and price."""
    n = len(borrowers)
    rich = wealth(borrowers)
    credit = (borrowers["credit_score"].fillna(680).to_numpy() - 705) / 80

    # Buyers limited to under about $500 a month shop for used cars.
    p_new = sigmoid(-0.70 + 0.50 * credit + 0.5 * rich)
    is_new = (rng.random(n) < p_new) & (payment_cap > 500)
    used_age = np.clip(1 + rng.gamma(2.0, 1.6, n), 1, 12)
    age_years = np.where(is_new, 0.0, np.round(used_age))

    # Better-off buyers lean toward luxury cars. Weak credit goes with compacts and
    # sedans, strong credit with electric cars and pickups.
    new_mix, used_mix = np.array(list(VEHICLE_MIX.values())).T
    income_tilt = np.array([-0.45, -0.20, 0.05, 0.05, 0.75, 0.25])
    credit_tilt = np.array([-0.30, -0.30, 0.10, 0.20, 0.00, 0.50])
    vehicle_class = pick_weighted(
        list(VEHICLE_MIX), np.where(is_new[:, None], new_mix, used_mix)
        * np.exp(np.outer(rich, income_tilt) + np.outer(credit, credit_tilt)), rng)

    base_msrp = lookup(vehicle_class,
                       {k: v["msrp"] for k, v in config.DEPRECIATION.items()})
    msrp = base_msrp * np.exp(0.05 * rich + rng.normal(0, 0.12, n))
    used_premium = np.where(is_new, 0.0, lookup(year, VINTAGE_USED_PREMIUM))
    mileage = np.where(is_new, rng.integers(5, 300, n),
                       np.maximum(age_years * rng.normal(12_000, 3_000, n), 2_000))
    return pd.DataFrame({
        "vehicle_id": [f"V{i:06d}" for i in range(1, n + 1)],
        "vehicle_class": vehicle_class,
        "condition": np.where(is_new, "New", "Used"),
        "model_year": (year - age_years).astype(int),
        "vehicle_age_years": age_years.astype(int),
        "mileage": np.round(mileage, -1).astype(int),
        "msrp": msrp,
        "market_value": (msrp * finance.retention(vehicle_class, age_years)
                         * (1 + used_premium)),
    })


def choose_terms(borrowers, vehicles, year, rng):
    """Amount financed, length and rate, before the payment limit is applied."""
    n = len(borrowers)
    is_new = (vehicles["condition"] == "New").to_numpy()
    tier = score_to_tier(borrowers["credit_score"].to_numpy())
    score = borrowers["credit_score"].fillna(640).to_numpy()

    down_mean = np.clip(0.085 + 0.0008 * (score - 700) + 0.02 * wealth(borrowers),
                        0.03, 0.35)
    down_share = rng.beta(down_mean * 9, (1 - down_mean) * 9)
    down_share = np.where(rng.random(n) < 0.09, 0.0, down_share)
    # Some buyers roll negative equity from their trade-in into the new loan.
    rolled = np.where(rng.random(n) < 0.14, rng.uniform(0.05, 0.28, n), 0.0)
    amount = (vehicles["market_value"].to_numpy()
              * (1.08 - down_share + rolled))   # 8% taxes and fees

    # Loans that are large next to income lean toward longer terms. Borrowers with
    # top scores choose shorter ones.
    size = amount / borrowers["annual_income"].to_numpy()
    stretch = np.clip(1.5 * (size - 0.45), -0.45, 0.6) - (score > 780)
    term_share = np.array([0.02, 0.07, 0.19, 0.44, 0.28])
    term = pick_weighted([36, 48, 60, 72, 84], term_share * np.exp(
        np.outer(stretch, [-0.9, -0.5, 0.0, 0.35, 0.6])), rng)
    # Loans on cars 8 or more years old are limited to 60 months.
    too_long = (vehicles["vehicle_age_years"].to_numpy() >= 8) & (term > 60)
    term = np.where(too_long, 60, term)

    apr_tier = np.where(tier == "No Score", "Near Prime", tier)
    apr = np.where(is_new, lookup(apr_tier, {k: v[0] for k, v in APR_TABLE.items()}),
                   lookup(apr_tier, {k: v[1] for k, v in APR_TABLE.items()}))
    apr += lookup(year, VINTAGE_RATE_SHIFT)
    apr += lookup(term, TERM_RATE_SHIFT)
    apr += rng.normal(0, 0.008, n)
    lender_apr = np.round(np.clip(apr, 0.029, 0.249), 4)
    # 0% promotions on new cars for top credit. The carmaker pays the lender the
    # interest it gives up, so the lender still earns `lender_apr`.
    promo = is_new & (score > 740) & (rng.random(n) < 0.12)
    return amount, rolled, term, np.where(promo, 0.0, lender_apr), lender_apr


def make_vehicles_and_loans(borrowers, rng):
    n = len(borrowers)
    months = pd.date_range(config.FIRST_ORIGINATION, config.LAST_ORIGINATION, freq="MS")
    orig_date = months[rng.integers(0, len(months), n)]
    year = orig_date.year.to_numpy()

    # Largest monthly payment underwriting will allow.
    monthly_income = borrowers["annual_income"].to_numpy() / 12
    payment_cap = np.minimum(
        MAX_PTI * monthly_income,
        MAX_DTI * monthly_income - borrowers["existing_monthly_debt"].to_numpy())

    vehicles = choose_vehicles(borrowers, payment_cap, year, rng)
    amount, rolled, term, apr, lender_apr = choose_terms(borrowers, vehicles, year, rng)

    # A buyer over the payment limit picks a cheaper car, so the price and the
    # loan shrink together and the LTV is unchanged.
    payment = finance.monthly_payment(amount, apr, term)
    scale = np.where(payment > payment_cap,
                     rng.uniform(0.70, 1.0, n) * payment_cap / payment, 1.0)
    vehicles["msrp"] = np.round(vehicles["msrp"] * scale, -1)
    vehicles["market_value"] = np.round(vehicles["market_value"] * scale, -1)
    amount = np.round(amount * scale, 0)
    down_payment = vehicles["market_value"] * (1.08 + rolled) - amount

    loans = pd.DataFrame({
        "loan_id": [f"L{i:06d}" for i in range(1, n + 1)],
        "borrower_id": borrowers["borrower_id"],
        "vehicle_id": vehicles["vehicle_id"],
        "origination_date": orig_date.strftime("%Y-%m-%d"),
        "channel": rng.choice(["Dealer", "Direct"], size=n, p=[0.76, 0.24]),
        "loan_amount": amount,
        "down_payment": np.round(np.maximum(down_payment, 0), 0),
        "term_months": term,
        "apr": apr,
        "lender_apr": lender_apr,
        "monthly_payment": np.round(finance.monthly_payment(amount, apr, term), 2),
    })
    return vehicles, loans


def baseline_risk(borrowers, vehicles, loans, rng):
    """Latent risk score for each loan (the models never see this).

    Vehicle class is not in it. Classes differ in risk because different borrowers
    buy them, and because some lose value faster than the loan pays down.
    """
    income = borrowers["annual_income"].to_numpy() / 12
    score = borrowers["credit_score"].to_numpy()
    pti = loans["monthly_payment"].to_numpy() / income
    dti = (borrowers["existing_monthly_debt"].to_numpy()
           + loans["monthly_payment"].to_numpy()) / income
    ltv = loans["loan_amount"].to_numpy() / vehicles["market_value"].to_numpy()

    emp_effect = lookup(borrowers["employment_type"], {
        "Salaried": 0.0, "Hourly": 0.15, "Self-Employed": 0.18,
        "Gig/Contract": 0.35, "Retired": -0.20})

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
         + emp_effect
         + 0.22 * (loans["term_months"] >= 72)
         + 0.10 * (loans["channel"] == "Dealer")
         # Weak credit AND little equity is worse than the sum of the parts.
         + 0.55 * ((score < 620) & (ltv > 1.15)))
    # Things no lender observes (health, family, habits).
    return np.asarray(z) + rng.normal(0, 0.45, len(loans))


def next_state(state, p_miss, p_roll_30, p_roll_60, rng):
    """Move every loan one month ahead: miss a payment, fall further behind,
    catch up, or stay.

    0 = current, 1 = 30 days late, 2 = 60 days late, 3 = 90+ (default)
    """
    worse, cure = rng.random(len(state)), rng.random(len(state))
    new = state.copy()
    new[(state == 0) & (worse < p_miss)] = 1
    new[(state == 1) & (cure < 0.65)] = 0
    new[(state == 1) & (worse < p_roll_30)] = 2     # falling behind beats curing
    new[(state == 2) & (cure < 0.30)] = 0
    new[(state == 2) & (worse < p_roll_60)] = 3
    return new


def installments_paid(state, new, part_paid, rng):
    """How many monthly payments each borrower sends this month.

    Some borrowers who miss a payment still send part of it (`part_paid`). When
    they catch up they owe this month's payment and the missed ones, less that.
    """
    paid = np.zeros(len(state))
    paid[(new == state) & (state < 3)] = 1.0
    caught_up = (state > 0) & (new == 0)
    paid[caught_up] = (1 + state - part_paid)[caught_up]
    partial = (state == 0) & (new == 1) & (rng.random(len(state)) < 0.30)
    paid[partial] = rng.uniform(0.2, 0.8, partial.sum())
    return paid


def simulate_payments(borrowers, vehicles, loans, rng):
    """Every loan's monthly payment history, until it closes or month 24."""
    n = len(loans)
    z = baseline_risk(borrowers, vehicles, loans, rng)
    year = pd.to_datetime(loans["origination_date"]).dt.year.to_numpy()
    amount, apr, term, installment = (
        loans[c].to_numpy() for c in
        ("loan_amount", "apr", "term_months", "monthly_payment"))
    vehicle_class, vehicle_age, value_at_start = (
        vehicles[c].to_numpy() for c in
        ("vehicle_class", "vehicle_age_years", "market_value"))
    used_2022 = (year == 2022) & (vehicles["condition"].to_numpy() == "Used")

    # Chance each month of a job loss / medical bill / other income shock.
    shock_rate = lookup(borrowers["employment_type"], {
        "Salaried": 0.0040, "Hourly": 0.0065, "Self-Employed": 0.0065,
        "Gig/Contract": 0.0095, "Retired": 0.0025})
    payoff_rate = lookup(vehicles["condition"], PAYOFF_RATE)

    state = np.zeros(n, dtype=int)
    shocked = np.zeros(n, dtype=bool)
    active = np.ones(n, dtype=bool)
    part_paid = np.zeros(n)     # share of a missed payment that was still sent
    records = []
    for month in range(1, config.PERFORMANCE_MONTHS + 1):
        shocked |= rng.random(n) < shock_rate

        value = finance.projected_value(value_at_start, vehicle_class, vehicle_age,
                                        month)
        # The 2022 used-car price bubble deflates over the following two years.
        value = value * np.where(used_2022, 1 - 0.09 * min(month / 24, 1), 1.0)
        scheduled = finance.remaining_balance(amount, apr, term, month)
        underwater = np.clip(scheduled / value - 1, 0, 0.5)

        seasoning = -1.1 * np.exp(-month / 4) - 0.012 * max(month - 15, 0)
        p_miss = sigmoid(-4.30 + 0.62 * z + lookup(year, VINTAGE_RISK_SHIFT)
                         + seasoning + 1.9 * shocked + 0.5 * underwater)
        p_roll_30 = sigmoid(-2.25 + 0.22 * z + 1.2 * underwater + 0.9 * shocked)
        p_roll_60 = sigmoid(-1.50 + 0.18 * z + 1.2 * underwater + 0.7 * shocked)
        new = next_state(state, p_miss, p_roll_30, p_roll_60, rng)

        # Borrowers who are current sometimes pay off the whole loan early.
        payoff = (state == 0) & (new == 0) & (rng.random(n) < payoff_rate)
        sent = installments_paid(state, new, part_paid, rng)
        part_paid = np.where(new == 0, 0.0, np.where(state == 0, sent, part_paid))
        balance = (finance.remaining_balance(amount, apr, term, month - new)
                   - part_paid * installment)
        paid = np.where(payoff, installment + balance, sent * installment)
        balance = np.where(payoff, 0.0, balance)

        records.append(pd.DataFrame({
            "loan_id": loans["loan_id"],
            "month_on_book": month,
            "scheduled_payment": installment,
            "amount_paid": np.round(paid, 2),
            "days_past_due": new * 30,
            "balance": np.round(balance, 2),
            "paid_off": payoff.astype(int),
            "vehicle_value": np.round(value, 0),
        })[active])

        state = new
        active &= ~(payoff | (state == 3))

    payments = pd.concat(records, ignore_index=True)
    return payments.sort_values(["loan_id", "month_on_book"], ignore_index=True)


def make_recoveries(payments, rng):
    """What the lender gets back after repossessing a defaulted vehicle."""
    defaults = payments[payments["days_past_due"] >= config.DEFAULT_DPD]
    n = len(defaults)
    # Repossessed cars sell at auction, well below the guide's retail value.
    auction_ratio = np.clip(rng.normal(0.58, 0.10, n), 0.30, 0.95)
    # About 12% of vehicles are never recovered (hidden, wrecked, stolen).
    lost = rng.random(n) < 0.12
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
