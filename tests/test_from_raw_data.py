"""Recompute the headline results from the raw files, without the pipeline's code.

The raw data is not committed, so on a fresh clone these tests are skipped until
the pipeline has run once.
"""

import pandas as pd
import pytest

from src import config
from src.results import load_results

pytestmark = pytest.mark.skipif(not (config.RAW_DIR / "payments.csv").exists(),
                                reason="run the pipeline first")

ANNUAL_COST = 0.035 + 0.0075    # funding and servicing, per dollar of balance
BOOKING_COST = 350


@pytest.fixture(scope="module")
def loans():
    loans = pd.read_csv(config.RAW_DIR / "loans.csv").set_index("loan_id")
    recoveries = pd.read_csv(config.RAW_DIR / "recoveries.csv").set_index("loan_id")
    payments = pd.read_csv(config.RAW_DIR / "payments.csv").join(
        loans["loan_amount"], on="loan_id")
    history = payments.groupby("loan_id")
    payments["start"] = history["balance"].shift(1).fillna(payments["loan_amount"])

    loans["defaulted"] = history["days_past_due"].max() == 90
    loans["years"] = history["start"].sum() / 12
    interest = (history["amount_paid"].sum() + history["balance"].last()
                - loans["loan_amount"])
    subsidy = (loans["lender_apr"] - loans["apr"]) * loans["years"]
    loss = (recoveries["balance_at_default"] + recoveries["collection_costs"]
            - recoveries["auction_proceeds"]).clip(lower=0)
    loans["loss"] = loss.reindex(loans.index).fillna(0)
    loans["profit"] = (interest + subsidy - loans["loss"]
                       - loans["years"] * ANNUAL_COST - BOOKING_COST)
    return loans


def test_defaults_losses_and_profit(loans):
    saved = load_results().portfolio
    assert loans["defaulted"].mean() == pytest.approx(saved["default_rate"])
    assert loans["loss"].sum() == pytest.approx(saved["net_loss"])
    assert loans["profit"].sum() == pytest.approx(saved["profit"])
    assert (loans["profit"].sum() / loans["years"].sum()
            == pytest.approx(saved["annual_return"]))


def test_auc_by_comparing_pairs(loans):
    """AUC is how often a loan that defaulted got a higher score than one that
    did not."""
    saved = load_results().champion
    scores = pd.read_csv(config.PROCESSED_DIR / "loan_portfolio.csv",
                         index_col="loan_id")["pd"]
    new = loans[loans["origination_date"].str.startswith("2024")]
    ranks = scores[new.index].rank()
    bad = new["defaulted"]
    wins = ranks[bad].sum() - bad.sum() * (bad.sum() + 1) / 2
    assert (wins / (bad.sum() * (~bad).sum())
            == pytest.approx(saved["auc"], abs=1e-4))
