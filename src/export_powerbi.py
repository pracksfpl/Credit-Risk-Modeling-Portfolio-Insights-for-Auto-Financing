"""Build the Power BI project (dashboard/AutoLoanRisk.pbip).

A .pbip project stores the dashboard as text files, so it can be version
controlled and rebuilt whenever the model changes. The loan-level data is
embedded (compressed) inside the Power Query step, so the dashboard opens and
refreshes on any computer without editing file paths.

This script only writes files; it never opens Power BI Desktop. To view the
dashboard, open dashboard/AutoLoanRisk.pbip yourself and click "Refresh".
"""

import base64
import hashlib
import json
import shutil
import uuid
import zlib

import pandas as pd

from src import config
from src.portfolio import LTV_BINS, LTV_LABELS, PTI_BINS, PTI_LABELS
from src.results import MIN_LOANS
from src.utils import load_processed
from src.validate_dashboard import validate

NAME = "AutoLoanRisk"
TABLE = "Loans"
SCHEMA = "https://developer.microsoft.com/json-schemas/fabric/"
THEME = "CY24SU10"
# Cell shading: color -> value it stands for (None = lowest or highest in the table)
BLUES = {"#f2f8fe": None, "#84b9f3": None}
RED_TO_BLUE = {"#ec8f8f": -0.05, "#ffffff": 0, "#84b9f3": 0.10}

# column name -> (TMDL type, Power Query type)
COLUMNS = {
    "Loan ID": ("string", "type text"),
    "Vintage": ("int64", "Int64.Type"),
    "Borrower Segment": ("string", "type text"),
    "Credit Tier": ("string", "type text"),
    "Tier Order": ("int64", "Int64.Type"),
    "Vehicle Class": ("string", "type text"),
    "Condition": ("string", "type text"),
    "Term Months": ("int64", "Int64.Type"),
    "Loan Amount": ("double", "type number"),
    "APR": ("double", "type number"),
    "LTV": ("double", "type number"),
    "PTI": ("double", "type number"),
    "PTI Band": ("string", "type text"),
    "PTI Band Order": ("int64", "Int64.Type"),
    "LTV Band": ("string", "type text"),
    "LTV Band Order": ("int64", "Int64.Type"),
    "Risk Band": ("string", "type text"),
    "PD": ("double", "type number"),
    "Break Even APR": ("double", "type number"),
    "Expected Loss Amount": ("double", "type number"),
    "Net Loss Amount": ("double", "type number"),
    "Profit Amount": ("double", "type number"),
    "Balance Years": ("double", "type number"),
    "Defaulted": ("int64", "Int64.Type"),
    "Underpriced": ("int64", "Int64.Type"),
    "Reprice": ("int64", "Int64.Type"),
}
SORT_BY = {"Credit Tier": "Tier Order", "PTI Band": "PTI Band Order",
           "LTV Band": "LTV Band Order"}
HIDDEN = {"Tier Order", "PTI Band Order", "LTV Band Order"}
PERCENT_COLUMNS = {"APR", "LTV", "PTI", "PD", "Break Even APR"}

# measure name -> (DAX, format)
MEASURES = {
    "Loan Count": ("COUNTROWS ( Loans )", "#,0"),
    "Originations": ("SUM ( Loans[Loan Amount] )", "\\$#,0"),
    "Default Rate": ("AVERAGE ( Loans[Defaulted] )", "0.0%"),
    "Average PD": ("AVERAGE ( Loans[PD] )", "0.0%"),
    "Expected Loss": ("SUM ( Loans[Expected Loss Amount] )", "\\$#,0"),
    "EL Rate": ("DIVIDE ( [Expected Loss], [Originations] )", "0.00%"),
    "Net Loss": ("SUM ( Loans[Net Loss Amount] )", "\\$#,0"),
    "Annual Return": (
        "DIVIDE ( SUM ( Loans[Profit Amount] ), SUM ( Loans[Balance Years] ) )",
        "0.00%"),
    # Rates based on a few loans are mostly luck, so the matrices leave them blank.
    f"Default Rate ({MIN_LOANS}+ loans)": (
        f"IF ( [Loan Count] >= {MIN_LOANS}, [Default Rate] )", "0.0%"),
    f"Annual Return ({MIN_LOANS}+ loans)": (
        f"IF ( [Loan Count] >= {MIN_LOANS}, [Annual Return] )", "0.0%"),
    # 2024 is the only year outside the training period, so the model check uses it.
    f"Predicted Default Rate {config.TEST_VINTAGE}": (
        f"CALCULATE ( [Average PD], Loans[Vintage] = {config.TEST_VINTAGE} )", "0.0%"),
    f"Actual Default Rate {config.TEST_VINTAGE}": (
        f"CALCULATE ( [Default Rate], Loans[Vintage] = {config.TEST_VINTAGE} )", "0.0%"),
    "Average APR": ("AVERAGE ( Loans[APR] )", "0.00%"),
    "Underpriced Share": ("AVERAGE ( Loans[Underpriced] )", "0.0%"),
    "Reprice Share": ("AVERAGE ( Loans[Reprice] )", "0.0%"),
    "Reprice Profit": (
        "CALCULATE ( SUM ( Loans[Profit Amount] ), Loans[Reprice] = 1 )", "\\$#,0"),
    "Share of Originations": (
        "DIVIDE ( [Originations], CALCULATE ( [Originations], ALLSELECTED () ) )",
        "0%"),
    "Share of Expected Loss": (
        "DIVIDE ( [Expected Loss], CALCULATE ( [Expected Loss], ALLSELECTED () ) )",
        "0%"),
}


def stable_uuid(*parts):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "/".join((NAME, *parts))))


def short_id(*parts):
    return hashlib.sha1("/".join(parts).encode()).hexdigest()[:20]


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def write_json(path, content):
    write_text(path, json.dumps(content, indent=2) + "\n")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def dashboard_data():
    df = load_processed("loan_portfolio")
    pti = pd.cut(df["pti_ratio"], PTI_BINS, labels=PTI_LABELS)
    ltv = pd.cut(df["ltv"], LTV_BINS, labels=LTV_LABELS)
    out = pd.DataFrame({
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
        "LTV": df["ltv"].round(4),
        "PTI": df["pti_ratio"].round(4),
        "PTI Band": pti.astype(str),
        "PTI Band Order": pti.cat.codes + 1,
        "LTV Band": ltv.astype(str),
        "LTV Band Order": ltv.cat.codes + 1,
        "Risk Band": df["risk_band"],
        "PD": df["pd"].round(5),
        "Break Even APR": df["break_even_apr"].round(4),
        "Expected Loss Amount": df["expected_loss"].round(2),
        "Net Loss Amount": df["net_loss"].round(2),
        "Profit Amount": df["profit"].round(2),
        "Balance Years": df["avg_balance_years"].round(2),
        "Defaulted": df["default_24m"],
        "Underpriced": df["underpriced"].astype(int),
        "Reprice": df["reprice"].astype(int),
    })
    return out[list(COLUMNS)]


def m_query(data):
    """Power Query that unpacks the embedded CSV."""
    csv = data.to_csv(index=False, lineterminator="\n").encode("utf-8")
    compressor = zlib.compressobj(9, zlib.DEFLATED, -15)   # raw deflate
    packed = base64.b64encode(compressor.compress(csv) + compressor.flush()).decode()
    types = ", ".join(f'{{"{c}", {t[1]}}}' for c, t in COLUMNS.items())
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


# ---------------------------------------------------------------------------
# Semantic model (TMDL)
# ---------------------------------------------------------------------------
def table_tmdl(data):
    lines = [f"table {TABLE}", f"\tlineageTag: {stable_uuid('table')}", ""]
    for name, (dax, fmt) in MEASURES.items():
        lines += [f"\tmeasure '{name}' = {dax}",
                  f"\t\tformatString: {fmt}",
                  f"\t\tlineageTag: {stable_uuid('measure', name)}", ""]
    for name, (kind, _) in COLUMNS.items():
        lines += [f"\tcolumn '{name}'", f"\t\tdataType: {kind}"]
        if name in HIDDEN:
            lines.append("\t\tisHidden")
        if name in PERCENT_COLUMNS:
            lines.append("\t\tformatString: 0.0%")
        lines += [f"\t\tlineageTag: {stable_uuid('column', name)}",
                  "\t\tsummarizeBy: none",
                  f"\t\tsourceColumn: {name}"]
        if name in SORT_BY:
            lines.append(f"\t\tsortByColumn: '{SORT_BY[name]}'")
        lines.append("")
    lines += [f"\tpartition {TABLE} = m", "\t\tmode: import", "\t\tsource ="]
    lines += ["\t\t\t\t" + row for row in m_query(data)]
    lines.append("")
    return "\n".join(lines)


def write_platform(folder, kind):
    write_json(folder / ".platform", {
        "$schema": SCHEMA + "gitIntegration/platformProperties/2.0.0/schema.json",
        "metadata": {"type": kind, "displayName": NAME},
        "config": {"version": "2.0", "logicalId": stable_uuid("platform", kind)},
    })


def write_semantic_model(folder, data):
    write_platform(folder, "SemanticModel")
    write_json(folder / "definition.pbism", {
        "$schema": SCHEMA + "item/semanticModel/definitionProperties/1.0.0/schema.json",
        "version": "4.0",
        "settings": {},
    })
    write_text(folder / "definition" / "database.tmdl",
               "database\n\tcompatibilityLevel: 1567\n")
    write_text(folder / "definition" / "model.tmdl", "\n".join([
        "model Model",
        "\tculture: en-US",
        "\tdefaultPowerBIDataSourceVersion: powerBI_V3",
        "\tdiscourageImplicitMeasures",
        "\tsourceQueryCulture: en-US",
        "",
        "annotation __PBI_TimeIntelligenceEnabled = 0",
        "",
        f"ref table {TABLE}",
        "",
    ]))
    write_text(folder / "definition" / "tables" / f"{TABLE}.tmdl", table_tmdl(data))


# ---------------------------------------------------------------------------
# Report pages (PBIR)
# ---------------------------------------------------------------------------
def options(selector=None, **settings):
    """One group of formatting options, in the form Power BI expects."""
    entry = {"properties": {
        name: {"expr": {"Literal": {"Value": value}}} if isinstance(value, str)
        else value for name, value in settings.items()}}
    if selector:
        entry["selector"] = selector
    return [entry]


def field(name):
    """Point at a measure or column of the Loans table."""
    kind = "Measure" if name in MEASURES else "Column"
    return {kind: {"Expression": {"SourceRef": {"Entity": TABLE}}, "Property": name}}


def visual(kind, box, title=None, objects=None, sort=None, colors=None, **roles):
    """Describe one visual: type, position (x, y, width, height) and fields."""
    return {"kind": kind, "box": box, "title": title, "objects": objects or {},
            "sort": sort, "colors": colors, "roles": roles}


def cards(box, measures):
    every_card = {"id": "default"}
    return visual("cardVisual", box, objects={
        "value": options(every_card, fontSize="28D"),
        "label": options(every_card, fontSize="12D")}, Data=measures)


def column_chart(box, title, category, values):
    """Vertical bars, in the category's own order (credit tiers, risk bands)."""
    return visual("clusteredColumnChart", box, title, {"labels": options(show="true")},
                  sort=(category, "Ascending"), Category=[category], Y=values)


def bar_chart(box, title, category, value):
    """Horizontal bars, highest value first."""
    return visual("clusteredBarChart", box, title, {"labels": options(show="true")},
                  sort=(value, "Descending"), Category=[category], Y=[value])


def table(box, title, group, values, sort):
    """One row per group and one column per measure."""
    return visual("pivotTable", box, title, sort=sort, Rows=[group], Values=values)


def matrix(box, title, rows, columns, value, colors):
    """One value for every pair of groups, with shaded cells."""
    return visual("pivotTable", box, title, colors=colors, Rows=[rows],
                  Columns=[columns], Values=[value])


def color_scale(measure, colors):
    """Shade each cell of a matrix by its value, blending two or three colors."""
    rule = {"nullColoringStrategy": {"strategy": {"Literal": {"Value": "'noColor'"}}}}
    stops = ["min", "max"] if len(colors) == 2 else ["min", "mid", "max"]
    for stop, (color, value) in zip(stops, colors.items()):
        rule[stop] = {"color": {"Literal": {"Value": f"'{color}'"}}}
        if value is not None:
            rule[stop]["value"] = {"Literal": {"Value": f"{value}D"}}
    name = f"{TABLE}.{measure}"
    cells = {"data": [{"dataViewWildcard": {"matchingOption": 1}}], "metadata": name}
    return options(cells, backColor={"solid": {"color": {"expr": {"FillRule": {
        "Input": {"SelectRef": {"ExpressionName": name}},
        "FillRule": {f"linearGradient{len(stops)}": rule}}}}}})


def slicer(box, column):
    return visual("slicer", box, objects={"data": options(mode="'Dropdown'")},
                  Values=[column])


def textbox(box, heading, note):
    paragraphs = [
        {"textRuns": [{"value": heading,
                       "textStyle": {"fontSize": "20pt", "fontWeight": "bold"}}]},
        {"textRuns": [{"value": note, "textStyle": {"fontSize": "10pt"}}]},
    ]
    return visual("textbox", box, objects={"general": options(paragraphs=paragraphs)})


def header(heading, note):
    """Title and the three slicers shared by every page."""
    return [
        textbox((16, 6, 700, 76), heading, note),
        slicer((740, 6, 168, 80), "Vintage"),
        slicer((918, 6, 168, 80), "Condition"),
        slicer((1096, 6, 168, 80), "Vehicle Class"),
    ]


def report_pages():
    safe_default_rate = f"Default Rate ({MIN_LOANS}+ loans)"
    safe_return = f"Annual Return ({MIN_LOANS}+ loans)"

    overview = header(
        "Auto-loan portfolio overview",
        "Synthetic data: 2022-2024 originations, 24-month performance window")
    overview += [
        cards((16, 94, 1248, 100), ["Loan Count", "Originations", "Default Rate",
                                    "EL Rate", "Annual Return"]),
        column_chart((16, 202, 620, 250), "Default rate by credit tier",
                     "Credit Tier", ["Default Rate"]),
        bar_chart((644, 202, 620, 250), "Default rate by borrower segment",
                  "Borrower Segment", "Default Rate"),
        bar_chart((16, 460, 620, 252), "Default rate by vehicle class",
                  "Vehicle Class", "Default Rate"),
        table((644, 460, 620, 252), "Segment summary", "Borrower Segment",
              ["Loan Count", "Originations", "Default Rate", "EL Rate"],
              sort=("Default Rate", "Descending")),
    ]

    drivers = header("Risk drivers",
                     "How affordability and collateral change default risk. Blank "
                     f"cells have fewer than {MIN_LOANS} loans.")
    drivers += [
        matrix((16, 94, 620, 300), "Default rate: credit tier x payment-to-income",
               "Credit Tier", "PTI Band", safe_default_rate, BLUES),
        matrix((644, 94, 620, 300), "Default rate: credit tier x loan-to-value",
               "Credit Tier", "LTV Band", safe_default_rate, BLUES),
        column_chart((16, 402, 1248, 310),
                     f"Model check: predicted vs actual on the {config.TEST_VINTAGE} "
                     "test loans", "Risk Band",
                     [f"Predicted Default Rate {config.TEST_VINTAGE}",
                      f"Actual Default Rate {config.TEST_VINTAGE}"]),
    ]

    loss = header("Expected loss and pricing",
                  "Underpriced: the lender earns less than the break-even APR. Reprice: "
                  "more than a point less.")
    loss += [
        matrix((16, 94, 620, 290), "Return per year: credit tier x risk band "
               f"(blank: under {MIN_LOANS} loans)",
               "Credit Tier", "Risk Band", safe_return, RED_TO_BLUE),
        column_chart((644, 94, 620, 290),
                     "Share of dollars lent vs expected loss (PD x LGD x EAD)",
                     "Credit Tier", ["Share of Originations",
                                     "Share of Expected Loss"]),
        table((16, 392, 1248, 320), "Pricing by credit tier (choose vintage "
              f"{config.TEST_VINTAGE} to match the report)", "Credit Tier",
              ["Loan Count", "Average APR", "Default Rate", "Expected Loss",
               "Net Loss", "Annual Return", "Underpriced Share", "Reprice Share",
               "Reprice Profit"], sort=("Credit Tier", "Ascending")),
    ]
    return [("overview", "Portfolio Overview", overview),
            ("drivers", "Risk Drivers", drivers),
            ("loss", "Loss and Pricing", loss)]


def visual_json(spec, name, order):
    x, y, width, height = spec["box"]
    body = {"visualType": spec["kind"], "drillFilterOtherVisuals": True,
            "objects": dict(spec["objects"])}
    if spec["roles"]:
        body["query"] = {"queryState": {
            role: {"projections": [{"field": field(shown),
                                    "queryRef": f"{TABLE}.{shown}",
                                    "nativeQueryRef": shown} for shown in fields]}
            for role, fields in spec["roles"].items()}}
    if spec["sort"]:
        sort_by, direction = spec["sort"]
        body["query"]["sortDefinition"] = {
            "sort": [{"field": field(sort_by), "direction": direction}],
            "isDefaultSort": False}
    if spec["kind"] == "pivotTable":
        body["objects"]["columnHeaders"] = options(
            autoSizeColumnWidth="true", columnAdjustment="'growToFit'")
    if spec["colors"]:
        body["objects"]["values"] = color_scale(spec["roles"]["Values"][0],
                                                spec["colors"])
    if spec["kind"] != "textbox":
        body["visualContainerObjects"] = {
            "padding": options(top="8D", bottom="8D", left="8D", right="8D"),
            "border": options(show="true", radius="6D", color={"solid": {"color": {
                "expr": {"Literal": {"Value": "'#d9d9d9'"}}}}})}
    if spec["title"]:
        body["visualContainerObjects"]["title"] = options(
            show="true", text=f"'{spec['title']}'")
    return {
        "$schema": SCHEMA + "item/report/definition/visualContainer/1.4.0/schema.json",
        "name": name,
        "position": {"x": x, "y": y, "z": order, "width": width,
                     "height": height, "tabOrder": order},
        "visual": body,
    }


def write_report(folder):
    definition = folder / "definition"
    write_platform(folder, "Report")
    write_json(folder / "definition.pbir", {
        "$schema": SCHEMA + "item/report/definitionProperties/2.0.0/schema.json",
        "version": "4.0",
        "datasetReference": {"byPath": {"path": f"../{NAME}.SemanticModel"}},
    })
    write_json(definition / "version.json", {
        "$schema": SCHEMA + "item/report/definition/versionMetadata/1.0.0/schema.json",
        "version": "2.0.0",
    })
    write_json(definition / "report.json", {
        "$schema": SCHEMA + "item/report/definition/report/1.2.0/schema.json",
        "themeCollection": {"baseTheme": {
            "name": THEME, "reportVersionAtImport": "5.61",
            "type": "SharedResources"}},
        "layoutOptimization": "None",   # required by this schema version
    })

    pages = report_pages()
    write_json(definition / "pages" / "pages.json", {
        "$schema": SCHEMA + "item/report/definition/pagesMetadata/1.0.0/schema.json",
        "pageOrder": [p[0] for p in pages],
        "activePageName": pages[0][0],
    })
    for page_name, title, visuals in pages:
        page_dir = definition / "pages" / page_name
        write_json(page_dir / "page.json", {
            "$schema": SCHEMA + "item/report/definition/page/1.2.0/schema.json",
            "name": page_name, "displayName": title,
            "displayOption": "FitToPage", "height": 720, "width": 1280,
        })
        for order, spec in enumerate(visuals):
            name = short_id(page_name, str(order))
            write_json(page_dir / "visuals" / name / "visual.json",
                       visual_json(spec, name, order * 100))


def main():
    config.ensure_dirs()
    data = dashboard_data()
    model_dir = config.DASHBOARD_DIR / f"{NAME}.SemanticModel"
    report_dir = config.DASHBOARD_DIR / f"{NAME}.Report"
    # Rebuild from scratch so removed visuals do not linger. The .pbi folder
    # holds Power BI Desktop's local cache and is left alone.
    for folder in (model_dir / "definition", report_dir / "definition"):
        if folder.exists():
            shutil.rmtree(folder)

    write_semantic_model(model_dir, data)
    write_report(report_dir)
    write_json(config.DASHBOARD_DIR / f"{NAME}.pbip", {
        "$schema": SCHEMA + "pbip/pbipProperties/1.0.0/schema.json",
        "version": "1.0",
        "artifacts": [{"report": {"path": f"{NAME}.Report"}}],
        "settings": {"enableAutoRecovery": True},
    })
    # Check the files here rather than by opening Power BI Desktop.
    problems = validate(config.DASHBOARD_DIR, NAME)
    if problems:
        raise ValueError("Power BI project is invalid: " + "; ".join(problems))
    print(f"  Power BI project written and checked ({len(data):,} loans, "
          f"{len(report_pages())} pages)")


if __name__ == "__main__":
    main()
