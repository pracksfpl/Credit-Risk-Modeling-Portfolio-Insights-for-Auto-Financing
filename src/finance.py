"""Small loan and vehicle helpers shared by the generator, features and analysis."""

import numpy as np
import pandas as pd

from src import config


def score_to_tier(score):
    """Map a credit score to the usual auto-lending tiers."""
    return np.select(
        [np.isnan(score), score <= 500, score <= 600, score <= 660, score <= 780],
        ["No Score", "Deep Subprime", "Subprime", "Near Prime", "Prime"],
        default="Super Prime",
    )


def monthly_payment(principal, apr, term_months):
    """Level payment of a fully amortizing loan.

    Handles 0% promotional APR loans, where the usual annuity formula would
    divide by zero.
    """
    principal = np.asarray(principal, dtype=float)
    rate = np.asarray(apr, dtype=float) / 12
    term = np.asarray(term_months, dtype=float)
    safe_rate = np.where(rate == 0, 1.0, rate)
    annuity = principal * safe_rate / (1 - (1 + safe_rate) ** -term)
    return np.where(rate == 0, principal / term, annuity)


def remaining_balance(principal, apr, term_months, payments_made):
    """Scheduled balance left after `payments_made` monthly payments."""
    principal = np.asarray(principal, dtype=float)
    rate = np.asarray(apr, dtype=float) / 12
    term = np.asarray(term_months, dtype=float)
    k = np.minimum(np.asarray(payments_made, dtype=float), term)
    payment = monthly_payment(principal, apr, term_months)
    safe_rate = np.where(rate == 0, 1.0, rate)
    growth = (1 + safe_rate) ** k
    with_interest = principal * growth - payment * (growth - 1) / safe_rate
    balance = np.where(rate == 0, principal - payment * k, with_interest)
    return np.maximum(balance, 0.0)


def used_car_prices():
    """Used-car prices by month, where 1 is the average for 2024.

    This is the price index of the Bureau of Labor Statistics. Prices peaked in the middle
    of 2022 and then fell for two years.
    """
    table = pd.read_csv(config.EXTERNAL_DIR / "used_car_prices.csv")
    prices = pd.Series(table["index"].to_numpy(), pd.PeriodIndex(table["month"], freq="M"))
    return prices / prices["2024"].mean()


def retention(vehicle_class, age_years):
    """Share of its sticker price a car keeps at a given age, adjusted for inflation."""
    classes = np.asarray(vehicle_class)
    age = np.asarray(age_years, dtype=float)
    loss = np.vectorize(lambda c: config.DEPRECIATION[c]["yearly_loss"])(classes)
    first_year = np.minimum(age, 1)
    old_years = np.maximum(age - config.OLD_CAR_AGE, 0)
    return ((1 - config.FIRST_YEAR_FACTOR * loss) ** first_year
            * (1 - loss) ** (age - first_year - old_years)
            * (1 - config.OLD_CAR_FACTOR * loss) ** old_years)


def projected_value(value_now, vehicle_class, age_now, months_ahead):
    """Expected market value in dollars, `months_ahead` months after origination."""
    years = np.asarray(months_ahead) / 12
    age_now = np.asarray(age_now, dtype=float)
    return (np.asarray(value_now, dtype=float)
            * retention(vehicle_class, age_now + years)
            / retention(vehicle_class, age_now)
            * (1 + config.INFLATION) ** years)
