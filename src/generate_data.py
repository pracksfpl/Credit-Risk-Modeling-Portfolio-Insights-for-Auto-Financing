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
close to perfect. Incomes, credit mix, car ages, loan sizes, down payments, rates,
terms, late payments, early payoffs and recoveries were tuned to published US figures;
src/benchmarks.py shows the comparison.
"""

import numpy as np
import pandas as pd
from scipy import stats

from src import config, finance

# Share of auto loans at or below each credit score. The middle four cutoffs are
# the usual tier limits (Experian, fourth quarter of 2024).
SCORE_CUTOFFS = [400, 500, 600, 660, 780, 850]
SHARE_BELOW = [0, 0.020, 0.158, 0.316, 0.685, 1]

# Average APR by credit tier (Experian, second quarter of 2024). Borrowers without a score
# are priced as near prime.
APR_NEW = {"Deep Subprime": 0.1577, "Subprime": 0.1318, "Near Prime": 0.0983,
           "Prime": 0.0687, "Super Prime": 0.0525, "No Score": 0.0983}
APR_USED = {"Deep Subprime": 0.2155, "Subprime": 0.1886, "Near Prime": 0.1392,
            "Prime": 0.0936, "Super Prime": 0.0713, "No Score": 0.1392}
TERM_RATE_SHIFT = {36: -0.004, 48: -0.003, 60: -0.002, 72: 0.002, 84: 0.007}

VINTAGE_RATE_SHIFT = {2022: -0.014, 2023: -0.001, 2024: 0.0}

# In 2024 used cars cost this much more than the depreciation guide says, tuned until the
# average used car cost what Experian reports. Other months follow the price index.
USED_PREMIUM_2024 = 0.08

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

# Trade-ins: (share of loans, average down payment as a share of the price). The shares
# of loans are from the CFPB's data on 2018-2022 loans. The down payments, which include
# any equity in the old car, were tuned to its loan-to-value ratios.
TRADE_IN = {
    "No trade-in":     (0.56, 0.13),
    "Positive equity": (0.32, 0.22),
    "Negative equity": (0.12, 0.07),
}
# Average debt on the old car that these buyers add to the new loan (same data).
NEGATIVE_EQUITY = {"New": 5_073, "Used": 3_284}
SALES_TAX = 0.07
FEES_AND_EXTRAS = 2_700     # average for registration, dealer fees, service contracts

# Chance each month that a loan with no missed payment is paid off early. A Federal
# Reserve study finds that this is about half as likely for new cars as for used ones.
PAYOFF_RATE = {"New": 0.010, "Used": 0.020}

# Underwriting limits. Those on payments and total debt are in src/config.py.
MIN_LTV, MAX_LTV = 0.40, 1.40
MAX_CAR_AGE = 14     # years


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
    income_noise = rng.normal(0, 0.55, n)
    income = np.exp(np.log(58_000) + age_effect + type_effect + income_noise)
    # Lenders want a minimum income, so nobody earns less than $20,000.
    income = np.where(income < 20_000, rng.uniform(20_000, 28_000, n), income)
    income = np.round(np.minimum(income, 500_000), -2)

    max_history = np.maximum(age - 18, 0.5)
    history = np.round(max_history * rng.beta(4, 2.2, n), 1)

    # Credit scores follow the published mix. Borrowers with more income and a
    # longer credit history tend to rank higher.
    latent = (0.32 * income_noise / 0.55 + 0.35 * (history - 16) / 11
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
    pre_dti = np.clip(rng.beta(3.2, 10, n) + 0.035 * weakness, 0.02, 0.40)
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


def credit_strength(borrowers):
    """Credit score on a scale where 0 is typical. No score counts as 640."""
    return (borrowers["credit_score"].fillna(640).to_numpy() - 705) / 80


def choose_vehicles(borrowers, budget, origination, used_prices, rng):
    """Buyers have a class and an age in mind, and settle for an older car of that
    class if the price is over budget."""
    n = len(borrowers)
    log_budget = np.log(budget / 45_000)     # 0 = a typical budget

    # Most used-car buyers want a car up to 3 years old. Not all can afford one.
    wants_new = rng.random(n) < sigmoid(0.05 + 0.25 * credit_strength(borrowers)
                                        + 0.35 * log_budget)
    older_age = 4 + (MAX_CAR_AGE - 3) * rng.beta(1, 1.6, n)
    used_age = np.where(rng.random(n) < 0.60, rng.integers(1, 4, n), older_age)
    wanted_age = np.where(wants_new, 0, used_age).astype(int)

    # Tight budgets go with compacts and sedans, big ones with luxury and electric cars.
    new_mix, used_mix = np.array(list(VEHICLE_MIX.values())).T
    tilt = np.array([-1.60, -1.40, 0.05, 0.15, 0.50, 0.90])
    vehicle_class = pick_weighted(
        list(VEHICLE_MIX), np.where(wants_new[:, None], new_mix, used_mix)
        * np.exp(np.outer(log_budget, tilt)), rng)
    base_msrp = lookup(vehicle_class,
                       {k: v["msrp"] for k, v in config.DEPRECIATION.items()})
    msrp = np.round(base_msrp * np.exp(0.05 * log_budget + rng.normal(0, 0.12, n)), -1)

    # The price at every age from 0 (new) up. Prices fall with age, so the number of
    # ages that cost too much is also the first age the buyer can afford.
    ages = np.arange(MAX_CAR_AGE + 1)
    prices = msrp[:, None] * finance.retention(vehicle_class[:, None], ages)
    price_level = used_prices[origination].to_numpy()
    prices[:, 1:] *= (1 + USED_PREMIUM_2024) * price_level[:, None]
    affordable_age = (prices > budget[:, None]).sum(axis=1)
    age_years = np.minimum(np.maximum(wanted_age, affordable_age), MAX_CAR_AGE)

    is_new = age_years == 0
    mileage = np.where(is_new, rng.integers(5, 300, n),
                       np.maximum(age_years * rng.normal(12_000, 3_000, n), 2_000))
    return pd.DataFrame({
        "vehicle_id": [f"V{i:06d}" for i in range(1, n + 1)],
        "vehicle_class": vehicle_class,
        "condition": np.where(is_new, "New", "Used"),
        "model_year": origination.year - age_years,
        "vehicle_age_years": age_years,
        "mileage": np.round(mileage, -1).astype(int),
        "msrp": msrp,
        "market_value": np.round(prices[np.arange(n), age_years], -1),
    })


def choose_amounts(borrowers, vehicles, rng):
    """The trade-in, everything the buyer has to pay for, and how much is borrowed."""
    n = len(borrowers)
    price = vehicles["market_value"].to_numpy()
    credit = credit_strength(borrowers)

    # First-time buyers have no car to trade in. Weak credit goes with negative equity.
    share = np.array([v[0] for v in TRADE_IN.values()])
    weights = share * np.exp(np.outer(credit, [0.0, 0.2, -0.2]))
    weights[borrowers["first_time_buyer"] == 1] = [1, 0, 0]
    trade_in = pick_weighted(list(TRADE_IN), weights, rng)

    old_debt = (trade_in == "Negative equity") * rng.gamma(2, 1 / 2, n) * lookup(
        vehicles["condition"], NEGATIVE_EQUITY)
    cost = np.round(price * (1 + SALES_TAX) + rng.exponential(FEES_AND_EXTRAS, n)
                    + old_debt)

    # Stronger credit puts more down. Amounts under $500 count as nothing.
    mean_down = np.clip(lookup(trade_in, {k: v[1] for k, v in TRADE_IN.items()})
                        * np.exp(0.15 * credit), 0.02, 0.60)
    down = np.round(price * rng.beta(4 * mean_down, 4 * (1 - mean_down)), -2)
    down = np.where(down < 500, 0, down)
    return trade_in, cost, np.clip(cost - down, MIN_LTV * price, MAX_LTV * price)


def choose_terms(borrowers, vehicles, amount, payment_limit, year, rng):
    """Length and rate of each loan."""
    n = len(borrowers)
    is_new = (vehicles["condition"] == "New").to_numpy()
    tier = finance.score_to_tier(borrowers["credit_score"].to_numpy())
    score = borrowers["credit_score"].fillna(640).to_numpy()
    apr = (np.where(is_new, lookup(tier, APR_NEW), lookup(tier, APR_USED))
           + lookup(year, VINTAGE_RATE_SHIFT) + rng.normal(0, 0.008, n))

    # New cars get longer loans, and borrowers with top scores choose shorter ones.
    longer = 1.1 * is_new - 1.0 * (score > 780)
    term_share = np.array([0.05, 0.14, 0.25, 0.40, 0.16])
    term = pick_weighted([36, 48, 60, 72, 84], term_share * np.exp(
        np.outer(longer, [-0.9, -0.5, 0.0, 0.35, 0.6])), rng)
    # Buyers over their payment limit take the longest loan they can get: 84 months, or
    # 72 on cars that are 9 or more years old.
    over_limit = finance.monthly_payment(amount, apr, term) > payment_limit
    longest = np.where(vehicles["vehicle_age_years"] >= 9, 72, 84)
    term = np.minimum(np.where(over_limit, 84, term), longest)

    lender_apr = np.round(np.clip(apr + lookup(term, TERM_RATE_SHIFT), 0.029,
                                  config.MAX_APR), 4)
    # 0% promotions on new cars for top credit. The carmaker pays the lender the
    # interest it gives up, so the lender still earns `lender_apr`.
    promo = is_new & (score > 740) & (rng.random(n) < 0.12)
    return term, np.where(promo, 0.0, lender_apr), lender_apr


def make_vehicles_and_loans(borrowers, used_prices, rng):
    n = len(borrowers)
    months = pd.period_range(config.FIRST_ORIGINATION, config.LAST_ORIGINATION, freq="M")
    origination = months[rng.integers(0, len(months), n)]

    # Largest payment underwriting will allow. Most buyers stop a little short of it.
    income = borrowers["annual_income"].to_numpy() / 12
    other_debt = borrowers["existing_monthly_debt"].to_numpy()
    payment_limit = (np.minimum(config.MAX_PTI * income,
                                config.MAX_DTI * income - other_debt)
                     * rng.uniform(0.70, 1.0, n))
    # The price that goes with it, if the loan runs 72 months at the average used-car
    # rate and is 10% larger than the price.
    tier = finance.score_to_tier(borrowers["credit_score"].to_numpy())
    budget = payment_limit / finance.monthly_payment(1.10, lookup(tier, APR_USED), 72)

    vehicles = choose_vehicles(borrowers, budget, origination, used_prices, rng)
    trade_in, cost, amount = choose_amounts(borrowers, vehicles, rng)
    term, apr, lender_apr = choose_terms(
        borrowers, vehicles, amount, payment_limit, origination.year, rng)
    # A buyer who is still over the limit borrows less and pays the rest up front.
    largest_loan = payment_limit / finance.monthly_payment(1, apr, term)
    amount = np.floor(np.minimum(amount, largest_loan))

    loans = pd.DataFrame({
        "loan_id": [f"L{i:06d}" for i in range(1, n + 1)],
        "borrower_id": borrowers["borrower_id"],
        "vehicle_id": vehicles["vehicle_id"],
        "origination_date": origination.strftime("%Y-%m-01"),
        "channel": rng.choice(["Dealer", "Direct"], size=n, p=[0.76, 0.24]),
        "trade_in": trade_in,
        "loan_amount": amount,
        "down_payment": cost - amount,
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


def simulate_payments(borrowers, vehicles, loans, used_prices, rng):
    """Every loan's monthly payment history, until it closes or month 24."""
    n = len(loans)
    z = baseline_risk(borrowers, vehicles, loans, rng)
    origination = pd.PeriodIndex(loans["origination_date"], freq="M")
    amount, apr, term, installment = (
        loans[c].to_numpy() for c in
        ("loan_amount", "apr", "term_months", "monthly_payment"))
    vehicle_class, vehicle_age, value_at_start = (
        vehicles[c].to_numpy() for c in
        ("vehicle_class", "vehicle_age_years", "market_value"))
    is_used = vehicles["condition"].to_numpy() == "Used"
    price_at_start = used_prices[origination].to_numpy()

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

        # What the lender expected the car to be worth, and what it really is worth.
        # Used-car prices did not rise steadily: they followed the published index.
        value = finance.projected_value(value_at_start, vehicle_class, vehicle_age, month)
        actual_growth = used_prices[origination + month].to_numpy() / price_at_start
        expected_growth = (1 + config.INFLATION) ** (month / 12)
        value = np.where(is_used, value * actual_growth / expected_growth, value)
        scheduled = finance.remaining_balance(amount, apr, term, month)
        underwater = np.clip(scheduled / value - 1, 0, 0.5)

        seasoning = -1.1 * np.exp(-month / 4) - 0.012 * max(month - 15, 0)
        p_miss = sigmoid(-4.26 + 0.62 * z + seasoning + 1.9 * shocked
                         + 0.5 * underwater)
        p_roll_30 = sigmoid(-2.35 + 0.22 * z + 1.2 * underwater + 0.9 * shocked)
        p_roll_60 = sigmoid(-1.75 + 0.18 * z + 1.2 * underwater + 0.7 * shocked)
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
        "vehicle_value": defaults["vehicle_value"].to_numpy(),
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


def generate(n_loans=config.N_LOANS, seed=config.RANDOM_SEED, used_prices=None):
    """Build every raw table and return them in a dictionary.

    `used_prices` replaces the published used-car prices, to see what they change.
    """
    if used_prices is None:
        used_prices = finance.used_car_prices()
    rng = np.random.default_rng(seed)
    borrowers = make_borrowers(n_loans, rng)
    applications = application_view(borrowers, rng)
    vehicles, loans = make_vehicles_and_loans(applications, used_prices, rng)
    payments = simulate_payments(borrowers, vehicles, loans, used_prices, rng)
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
