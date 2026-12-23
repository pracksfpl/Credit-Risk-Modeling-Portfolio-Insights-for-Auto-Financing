"""The data model behind the Power BI dashboard: tables, columns and DAX measures.

The data is embedded (compressed) inside the Power Query step of each table, so the
dashboard opens and refreshes on any computer without editing file paths.
"""

import base64
import uuid
import zlib

import pandas as pd

from src import config
from src.portfolio import LTV_BINS, LTV_LABELS, PTI_BINS, PTI_LABELS
from src.results import MIN_LOANS
from src.utils import load_metrics, load_processed, load_table
from src.visualize import BLUE, ORANGE

GREY = "#b8c2cf"
TOP_PREDICTORS = 8

# Column types: (name in the model, name in Power Query)
TEXT = ("string", "type text")
WHOLE = ("int64", "Int64.Type")
DECIMAL = ("double", "type number")

TABLES = {
    "Loans": {
        "Loan ID": TEXT, "Vintage": WHOLE, "Borrower Segment": TEXT,
        "Credit Tier": TEXT, "Tier Order": WHOLE, "Vehicle Class": TEXT,
        "Condition": TEXT, "Term Months": WHOLE, "Loan Amount": DECIMAL,
        "APR": DECIMAL, "Lender APR": DECIMAL, "Break Even APR": DECIMAL,
        "LTV": DECIMAL, "LTV Band": TEXT, "LTV Band Order": WHOLE, "PTI": DECIMAL,
        "PTI Band": TEXT, "PTI Band Order": WHOLE, "Risk Band": TEXT, "PD": DECIMAL,
        "Expected Loss Amount": DECIMAL, "Net Loss Amount": DECIMAL,
        "Profit Amount": DECIMAL, "Balance Years": DECIMAL, "Defaulted": WHOLE,
        "Default Month": WHOLE, "Reprice": WHOLE},
    # These two are not connected to the loans. Months is the time axis of the
    # default curves; Predictors holds the model's feature importance.
    "Months": {"Month": WHOLE},
    "Predictors": {"Predictor": TEXT, "AUC Drop": DECIMAL},
}
SORT_BY = {"Credit Tier": "Tier Order", "PTI Band": "PTI Band Order",
           "LTV Band": "LTV Band Order"}
PERCENT_COLUMNS = {"APR", "Lender APR", "Break Even APR", "LTV", "PTI", "PD"}
# Only used by the measures or for sorting, so report authors do not need to see them
HIDDEN = {"Tier Order", "PTI Band Order", "LTV Band Order", "Expected Loss Amount",
          "Net Loss Amount", "Profit Amount", "Balance Years", "Defaulted",
          "Default Month", "Reprice", "Month", "AUC Drop"}

DOLLARS, MILLIONS = "\\$#,0", "\\$#,0,,.0\\M"               # $32,574 and $11.7M
FEW_LOANS = f"[Loan Count] < {MIN_LOANS}"

# measure -> (DAX, format, folder, description)
MEASURES = {
    "Loan Count": (
        "COUNTROWS ( Loans )", "#,0", "Volume", "Number of loans."),
    "Dollars Lent": (
        "SUM ( Loans[Loan Amount] )", MILLIONS, "Volume", "Total amount lent."),
    "Average Loan": (
        "AVERAGE ( Loans[Loan Amount] )", DOLLARS, "Volume", "Average loan size."),

    "Defaults": (
        "SUM ( Loans[Defaulted] )", "#,0", "Default risk",
        f"Loans {config.DEFAULT_DPD} or more days late within "
        f"{config.PERFORMANCE_MONTHS} months."),
    "Default Rate": (
        "DIVIDE ( [Defaults], [Loan Count] )", "0.0%", "Default risk",
        f"Share of loans {config.DEFAULT_DPD} or more days late within "
        f"{config.PERFORMANCE_MONTHS} months."),
    "Predicted Default Rate": (
        "AVERAGE ( Loans[PD] )", "0.0%", "Default risk",
        "Average default probability from the model."),
    f"Default Rate ({MIN_LOANS}+ loans)": (
        f"IF ( {FEW_LOANS}, BLANK (), [Default Rate] )", "0.0%", "Default risk",
        f"Default rate, blank below {MIN_LOANS} loans because it is mostly luck."),
    "Cumulative Default Rate": (
        "VAR LastMonth = MAX ( Months[Month] ) RETURN DIVIDE ( CALCULATE ( "
        "[Defaults], Loans[Default Month] <= LastMonth ), [Loan Count] )", "0.0%",
        "Default risk", "Share of loans that defaulted by a given month."),
    "Drop in AUC": (
        "SUM ( Predictors[AUC Drop] )", "0.000", "Default risk",
        "How much worse the model ranks loans when one variable is shuffled."),

    "Expected Loss": (
        "SUM ( Loans[Expected Loss Amount] )", MILLIONS, "Loss",
        "Chance of default x loss if it defaults x balance at default."),
    "Expected Loss Rate": (
        "DIVIDE ( [Expected Loss], [Dollars Lent] )", "0.00%", "Loss",
        "Expected loss as a share of dollars lent."),
    "Actual Net Loss": (
        "SUM ( Loans[Net Loss Amount] )", MILLIONS, "Loss",
        "Loss on defaulted loans after selling the cars."),
    "Actual Net Loss Rate": (
        "DIVIDE ( [Actual Net Loss], [Dollars Lent] )", "0.00%", "Loss",
        "Actual net loss as a share of dollars lent."),
    "Share of Dollars Lent": (
        "DIVIDE ( [Dollars Lent], CALCULATE ( [Dollars Lent], ALLSELECTED () ) )",
        "0%", "Loss", "Part of the dollars lent in the loans shown."),
    "Share of Expected Loss": (
        "DIVIDE ( [Expected Loss], CALCULATE ( [Expected Loss], ALLSELECTED () ) )",
        "0%", "Loss", "Part of the expected loss in the loans shown."),

    "Average APR": (
        "AVERAGE ( Loans[APR] )", "0.0%", "Pricing", "Average rate charged."),
    "Average Lender APR": (
        "AVERAGE ( Loans[Lender APR] )", "0.0%", "Pricing",
        "Average rate the lender earns: the APR plus carmaker subsidies on 0% loans."),
    "Break-Even APR": (
        "AVERAGE ( Loans[Break Even APR] )", "0.0%", "Pricing",
        "Average rate that covers funding, servicing, booking and expected loss."),
    "Return per Year": (
        "DIVIDE ( SUM ( Loans[Profit Amount] ), SUM ( Loans[Balance Years] ) )",
        "0.0%", "Pricing", "Profit after losses, per dollar owed and year."),
    f"Return per Year ({MIN_LOANS}+ loans)": (
        f"IF ( {FEW_LOANS}, BLANK (), [Return per Year] )", "0.0%", "Pricing",
        f"Return per year, blank below {MIN_LOANS} loans because it is mostly luck."),
    "Priced Too Low": (
        "SUM ( Loans[Reprice] )", "#,0", "Pricing",
        "Loans with a lender APR more than a point below break-even."),
    "Share Priced Too Low": (
        "DIVIDE ( [Priced Too Low], [Loan Count] )", "0.0%", "Pricing",
        "Share of loans with a lender APR more than a point below break-even."),
    "Profit on Those Loans": (
        "CALCULATE ( SUM ( Loans[Profit Amount] ), Loans[Reprice] = 1 )", DOLLARS,
        "Pricing", "Profit on the loans that were priced too low."),

    "All Loans Default Rate": (
        "CALCULATE ( [Default Rate], ALL ( Loans ) )", "0.0%", "Comparison",
        "Default rate of the whole portfolio, whatever the filters are."),
    "All Loans Return": (
        "CALCULATE ( [Return per Year], ALL ( Loans ) )", "0.0%", "Comparison",
        "Return of the whole portfolio, whatever the filters are."),
    "Average Default Rate": (
        "CALCULATE ( [Default Rate], ALLSELECTED () )", "0.0%", "Comparison",
        "Default rate of all loans that pass the filters. Drawn as a dashed line."),
    "Risk Color": (
        f'SWITCH ( TRUE (), {FEW_LOANS}, "{GREY}", '
        f'[Default Rate] > [Average Default Rate], "{ORANGE}", "{BLUE}" )', None,
        "Comparison", "Orange above the average, blue below it, grey for groups of "
        f"fewer than {MIN_LOANS} loans."),
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def loan_table():
    df = load_processed("loan_portfolio")
    pti = pd.cut(df["pti_ratio"], PTI_BINS, labels=PTI_LABELS)
    ltv = pd.cut(df["ltv"], LTV_BINS, labels=LTV_LABELS)
    return pd.DataFrame({
        "Loan ID": df["loan_id"],
        "Vintage": df["vintage"],
        "Borrower Segment": df["borrower_segment"],
        "Credit Tier": df["credit_tier"],
        "Tier Order": df["credit_tier"].map(
            {t: i for i, t in enumerate(config.CREDIT_TIERS, 1)}),
        "Vehicle Class": df["vehicle_class"],
        "Condition": df["condition"],
        "Term Months": df["term_months"],
        "Loan Amount": df["loan_amount"].round(0),
        "APR": df["apr"].round(4),
        "Lender APR": df["lender_apr"].round(4),
        "Break Even APR": df["break_even_apr"].round(4),
        "LTV": df["ltv"].round(4),
        "LTV Band": ltv.astype(str),
        "LTV Band Order": ltv.cat.codes + 1,
        "PTI": df["pti_ratio"].round(4),
        "PTI Band": pti.astype(str),
        "PTI Band Order": pti.cat.codes + 1,
        "Risk Band": df["risk_band"],
        "PD": df["pd"].round(5),
        "Expected Loss Amount": df["expected_loss"].round(2),
        "Net Loss Amount": df["net_loss"].round(2),
        "Profit Amount": df["profit"].round(2),
        "Balance Years": df["avg_balance_years"].round(2),
        "Defaulted": df["default_24m"],
        "Default Month": df["default_month"].astype("Int64"),
        "Reprice": df["reprice"].astype(int),
    })


def predictor_table():
    """The variables the champion model relies on most."""
    champion = load_metrics()["training"]["champion"]
    top = load_table(f"importance_{champion}").head(TOP_PREDICTORS)
    return pd.DataFrame({"Predictor": top["label"],
                         "AUC Drop": top["importance"].round(5)})


def data_tables():
    return {
        "Loans": loan_table(),
        "Months": pd.DataFrame({"Month": range(1, config.PERFORMANCE_MONTHS + 1)}),
        "Predictors": predictor_table(),
    }


# ---------------------------------------------------------------------------
# Text of the model files (TMDL)
# ---------------------------------------------------------------------------
def stable_uuid(*parts):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "/".join(("AutoLoanRisk", *parts))))


def power_query(data, columns):
    """The Power Query step that unpacks a table's embedded data."""
    csv = data[list(columns)].to_csv(index=False, lineterminator="\n").encode("utf-8")
    compressor = zlib.compressobj(9, zlib.DEFLATED, -15)   # raw deflate
    packed = base64.b64encode(compressor.compress(csv) + compressor.flush()).decode()
    types = ", ".join(f'{{"{name}", {kind[1]}}}' for name, kind in columns.items())
    return [
        "let",
        f'    Packed = Binary.FromText("{packed}", BinaryEncoding.Base64),',
        "    Csv = Csv.Document(Binary.Decompress(Packed, Compression.Deflate), "
        '[Delimiter=",", Encoding=65001, QuoteStyle=QuoteStyle.Csv]),',
        "    Headers = Table.PromoteHeaders(Csv, [PromoteAllScalars=true]),",
        f'    Typed = Table.TransformColumnTypes(Headers, {{{types}}}, "en-US")',
        "in",
        "    Typed",
    ]


def measure_tmdl(name, dax, number_format, folder, description):
    lines = [f"\t/// {description}", f"\tmeasure '{name}' = {dax}"]
    if number_format:
        lines.append(f"\t\tformatString: {number_format}")
    return lines + [f"\t\tdisplayFolder: {folder}",
                    f"\t\tlineageTag: {stable_uuid('measure', name)}", ""]


def column_tmdl(table, name, kind):
    lines = [f"\tcolumn '{name}'", f"\t\tdataType: {kind[0]}"]
    if name in HIDDEN:
        lines.append("\t\tisHidden")
    if name in PERCENT_COLUMNS:
        lines.append("\t\tformatString: 0.0%")
    lines += [f"\t\tlineageTag: {stable_uuid(table, name)}", "\t\tsummarizeBy: none",
              f"\t\tsourceColumn: {name}"]
    if name in SORT_BY:
        lines.append(f"\t\tsortByColumn: '{SORT_BY[name]}'")
    return lines + [""]


def table_tmdl(table, data):
    columns = TABLES[table]
    lines = [f"table {table}", f"\tlineageTag: {stable_uuid('table', table)}", ""]
    if table == "Loans":
        for name, details in MEASURES.items():
            lines += measure_tmdl(name, *details)
    for name, kind in columns.items():
        lines += column_tmdl(table, name, kind)
    lines += [f"\tpartition {table} = m", "\t\tmode: import", "\t\tsource ="]
    lines += ["\t\t\t\t" + row for row in power_query(data, columns)]
    return "\n".join([*lines, ""])


def model_tmdl():
    return "\n".join([
        "model Model",
        "\tculture: en-US",
        "\tdefaultPowerBIDataSourceVersion: powerBI_V3",
        "\tdiscourageImplicitMeasures",
        "\tsourceQueryCulture: en-US",
        "",
        "annotation __PBI_TimeIntelligenceEnabled = 0",
        "",
        *(f"ref table {table}" for table in TABLES),
        "",
    ])
