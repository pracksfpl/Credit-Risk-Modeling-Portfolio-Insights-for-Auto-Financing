"""Small loan-math helpers shared by the generator, features and analysis."""

import numpy as np

from src import config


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


def retention(vehicle_class, age_years):
    """Share of original MSRP a vehicle keeps at a given age."""
    classes = np.asarray(vehicle_class)
    age = np.asarray(age_years, dtype=float)
    first = np.vectorize(lambda c: config.DEPRECIATION[c]["first_year"])(classes)
    later = np.vectorize(lambda c: config.DEPRECIATION[c]["later_years"])(classes)
    return ((1 - first) ** np.minimum(age, 1.0)
            * (1 - later) ** np.maximum(age - 1.0, 0.0))


def projected_value(value_now, vehicle_class, age_now, months_ahead):
    """Expected market value `months_ahead` months after origination."""
    age_later = np.asarray(age_now, dtype=float) + np.asarray(months_ahead) / 12
    return (np.asarray(value_now, dtype=float)
            * retention(vehicle_class, age_later)
            / retention(vehicle_class, age_now))
