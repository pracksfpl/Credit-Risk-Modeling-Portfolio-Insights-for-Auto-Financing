"""Project paths and modeling assumptions.

Everything that is an *assumption* (not learned from data) lives here so it can
be changed in one place.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURE_DIR = ROOT / "outputs" / "figures"
TABLE_DIR = ROOT / "outputs" / "tables"
METRICS_FILE = ROOT / "outputs" / "metrics.json"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
SLIDES_DIR = ROOT / "presentation"
DASHBOARD_DIR = ROOT / "dashboard"

# Printed on the report and the title slide. Leave AUTHOR blank to omit a name.
TITLE = "Credit Risk Modeling and Portfolio Insights for Auto Financing"
AUTHOR = ""

RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Portfolio simulation
# ---------------------------------------------------------------------------
N_LOANS = 15_000
FIRST_ORIGINATION = "2022-01-01"
LAST_ORIGINATION = "2024-11-01"   # every loan has 24 observed months by late 2026
PERFORMANCE_MONTHS = 24           # default is measured over the first 24 months
DEFAULT_DPD = 90                  # 90+ days past due = default

# Train on the older vintages, test on the newest one (out-of-time validation).
TEST_VINTAGE = 2024

# Months of payment history used by the early-warning (behavioral) model.
EARLY_WINDOW = 6

# ---------------------------------------------------------------------------
# Vehicle depreciation (a simple "residual value guide")
# first_year = value lost in year 1, later_years = value lost each year after
# ---------------------------------------------------------------------------
DEPRECIATION = {
    "Compact":  {"msrp": 26_000, "first_year": 0.16, "later_years": 0.11},
    "Sedan":    {"msrp": 31_000, "first_year": 0.18, "later_years": 0.12},
    "SUV":      {"msrp": 39_000, "first_year": 0.16, "later_years": 0.11},
    "Pickup":   {"msrp": 48_000, "first_year": 0.12, "later_years": 0.08},
    "Luxury":   {"msrp": 58_000, "first_year": 0.22, "later_years": 0.14},
    "Electric": {"msrp": 46_000, "first_year": 0.28, "later_years": 0.17},
}

# ---------------------------------------------------------------------------
# Finance assumptions for loss and profitability analysis
# ---------------------------------------------------------------------------
# US banks paid 2.61% for funding in 2024 and consumer lenders 3.84% (FDIC).
COST_OF_FUNDS = 0.035        # annual rate the lender pays for deposits and debt
SERVICING_COST = 0.0075      # annual cost to service a loan, as % of balance
ORIGINATION_COST = 350       # one-time cost to book a loan ($)
REPO_COSTS = 900             # repossession + auction fees per default ($)

# Stress scenario, sized on two real shocks (section 8 of the report has the sources)
STRESS_ODDS_MULTIPLIER = 1.35    # rise in auto delinquency, end of 2006 to early 2009
STRESS_PRICE_SHOCK = 0.15        # drop in wholesale used-car prices during 2022

CREDIT_TIERS = ["Deep Subprime", "Subprime", "Near Prime", "Prime",
                "Super Prime", "No Score"]


def ensure_dirs():
    """Create every output folder the pipeline writes to."""
    for folder in (RAW_DIR, PROCESSED_DIR, FIGURE_DIR, TABLE_DIR, MODEL_DIR,
                   REPORT_DIR, SLIDES_DIR, DASHBOARD_DIR):
        folder.mkdir(parents=True, exist_ok=True)
