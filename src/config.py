"""Project paths and modeling assumptions.

Everything that is an *assumption* (not learned from data) lives here so it can
be changed in one place.
"""

from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL_DIR = ROOT / "data" / "external"      # published data, kept in the repository
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURE_DIR = ROOT / "outputs" / "figures"
TABLE_DIR = ROOT / "outputs" / "tables"
METRICS_FILE = ROOT / "outputs" / "metrics.json"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
SLIDES_DIR = ROOT / "presentation"
DASHBOARD_DIR = ROOT / "dashboard"
SCREENSHOT_DIR = DASHBOARD_DIR / "screenshots"   # taken by hand in Power BI Desktop

# Printed on the report and the title slide. Leave AUTHOR blank to omit a name.
TITLE = "Credit Risk Modeling and Portfolio Insights for Auto Financing"
AUTHOR = ""

RANDOM_SEED = 42

# Models are fitted in parallel. More than one job per physical core is slower, because
# the jobs then wait for each other's memory.
WORKERS = joblib.cpu_count(only_physical_cores=True)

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
# yearly_loss = share of its value a car loses in each of years 2 to 7. Appendix A of
# the report has the published figures behind these numbers.
# ---------------------------------------------------------------------------
DEPRECIATION = {
    "Compact":  {"msrp": 26_000, "yearly_loss": 0.075},
    "Sedan":    {"msrp": 32_000, "yearly_loss": 0.090},
    "SUV":      {"msrp": 40_000, "yearly_loss": 0.104},
    "Pickup":   {"msrp": 50_000, "yearly_loss": 0.081},
    "Luxury":   {"msrp": 58_000, "yearly_loss": 0.115},
    "Electric": {"msrp": 48_000, "yearly_loss": 0.134},
}
FIRST_YEAR_FACTOR = 2.0      # a new car loses value twice as fast in its first year
OLD_CAR_FACTOR = 0.6         # and 40% more slowly once it is OLD_CAR_AGE years old
OLD_CAR_AGE = 7
# The guide is adjusted for inflation but loans are in dollars, so projected values rise
# with prices: US consumer prices grew 3.0% a year from 2014 to 2024.
INFLATION = 0.03

# ---------------------------------------------------------------------------
# Finance assumptions for loss and profitability analysis
# ---------------------------------------------------------------------------
# The lender's limits: the new payment and total debt as shares of monthly income, and the
# highest rate it charges anyone
MAX_PTI = 0.20
MAX_DTI = 0.55
MAX_APR = 0.249

# US banks paid 2.61% for funding in 2024 and consumer lenders 3.84% (FDIC).
COST_OF_FUNDS = 0.035        # annual rate the lender pays for deposits and debt
SERVICING_COST = 0.0075      # annual cost to service a loan, as % of balance
ORIGINATION_COST = 350       # one-time cost to book a loan ($)
REPO_COSTS = 900             # repossession + auction fees per default ($)

# Reprice a loan when its APR is more than this far below break-even (1 point).
REPRICE_GAP = 0.01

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
