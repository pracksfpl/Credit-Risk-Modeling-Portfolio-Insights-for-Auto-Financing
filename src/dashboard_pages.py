"""The three pages of the Power BI dashboard: what each visual shows and where it sits.

Every function that builds a visual returns it in Power BI's own JSON format. Fonts,
borders and other settings that all visuals share are in dashboard_theme.json.
Positions are (x, y, width, height) on a page of 1280 x 720.
"""

from src import config
from src.dashboard_model import MEASURES, TABLES
from src.results import MIN_LOANS
from src.visualize import BLUE, ORANGE

NAVY, WHITE = "#0e2a4f", "#ffffff"
LIGHT_BLUE = "#7ab0f0"
YEAR_COLORS = {2022: LIGHT_BLUE, 2023: BLUE, 2024: NAVY}  # lighter = older
# Cell shading: color -> value it stands for (None = lowest or highest in the table)
BLUES = {"#f2f8fe": None, "#84b9f3": None}
RED_TO_BLUE = {"#ec8f8f": -0.05, "#ffffff": 0, "#84b9f3": 0.10}

SLICERS = {"Vintage": "Loan year (vintage)", "Condition": "New or used",
           "Credit Tier": "Credit tier", "Borrower Segment": "Borrower segment",
           "Vehicle Class": "Vehicle class"}


# ---------------------------------------------------------------------------
# Building blocks of the JSON format
# ---------------------------------------------------------------------------
def literal(value):
    """Power BI writes text as 'text', numbers as 5D and true or false as true."""
    if isinstance(value, bool):
        text = str(value).lower()
    elif isinstance(value, str):
        text = "'" + value.replace("'", "''") + "'"
    else:
        text = f"{value}D"
    return {"expr": {"Literal": {"Value": text}}}


def options(selector=None, **settings):
    """A group of formatting settings, for the whole visual or a selected part."""
    entry = {"properties": {
        name: value if isinstance(value, (dict, list)) else literal(value)
        for name, value in settings.items()}}
    if selector:
        entry["selector"] = selector
    return entry


def table_of(name):
    if name in MEASURES:
        return "Loans"
    return next(table for table, columns in TABLES.items() if name in columns)


def field(name):
    """Point at a measure or column of the data model."""
    kind = "Measure" if name in MEASURES else "Column"
    return {kind: {"Expression": {"SourceRef": {"Entity": table_of(name)}},
                   "Property": name}}


def full_name(name):
    return f"{table_of(name)}.{name}"


def fill(color):
    """A fixed color, or the name of the measure that picks the color."""
    source = {"expr": field(color)} if color in MEASURES else literal(color)
    return {"solid": {"color": source}}


def only_test_loans():
    """A filter on one visual: loans made in the test year."""
    vintage = {"Column": {"Expression": {"SourceRef": {"Source": "l"}},
                          "Property": "Vintage"}}
    year = {"Literal": {"Value": f"{config.TEST_VINTAGE}L"}}
    return {"filters": [{
        "name": "only-test-loans", "field": field("Vintage"), "type": "Categorical",
        "filter": {"Version": 2,
                   "From": [{"Name": "l", "Entity": "Loans", "Type": 0}],
                   "Where": [{"Condition": {"In": {"Expressions": [vintage],
                                                   "Values": [[year]]}}}]},
        "howCreated": "User"}]}


def visual(kind, box, title=None, note=None, objects=None, frame=None, sort=None,
           test_loans=False, alt=None, labels=None, **roles):
    """One visual: its type, place, text, formatting and the fields it shows.

    labels renames a field inside this visual only.
    """
    x, y, width, height = box
    body = {"visualType": kind}
    if roles:
        body["query"] = {"queryState": {
            role: {"projections": [
                {"field": field(name), "queryRef": full_name(name),
                 "nativeQueryRef": name, "displayName": (labels or {}).get(name, name)}
                for name in names]}
            for role, names in roles.items()}}
    if sort:
        name, direction = sort
        body["query"]["sortDefinition"] = {
            "sort": [{"field": field(name), "direction": direction}],
            "isDefaultSort": False}
    frame = dict(frame or {})
    if title:
        frame["title"] = [options(text=title)]
    if note:
        frame["subTitle"] = [options(show=True, text=note)]
    if alt or title:                                    # read aloud by screen readers
        frame["general"] = [options(altText=alt or f"{title}. {note}")]
    body |= {"objects": objects or {}, "visualContainerObjects": frame,
             "drillFilterOtherVisuals": True}
    spec = {"position": {"x": x, "y": y, "width": width, "height": height},
            "visual": body}
    if test_loans:
        spec["filterConfig"] = only_test_loans()
    return spec


# ---------------------------------------------------------------------------
# The kinds of visuals
# ---------------------------------------------------------------------------
def title_bar(heading, note):
    white = {"color": WHITE}
    paragraphs = [
        {"textRuns": [{"value": heading, "textStyle": {
            "fontSize": "18pt", "fontWeight": "bold", **white}}]},
        {"textRuns": [{"value": note, "textStyle": {"fontSize": "10pt", **white}}]}]
    return visual(
        "textbox", (0, 0, 1280, 56), alt=f"{heading}. {note}",
        objects={"general": [options(paragraphs=paragraphs)]},
        frame={"background": [options(show=True, color=fill(NAVY), transparency=0)],
               "padding": [options(top=4, left=16, right=16, bottom=0)]})


def slicer(box, column, label):
    """A dropdown filter. The sync group applies the choice on every page."""
    spec = visual("slicer", box, alt=f"Filter by {label.lower()}", Values=[column],
                  objects={"data": [options(mode="Dropdown")],
                           "header": [options(show=True, text=label)]})
    spec["visual"]["syncGroup"] = {"groupName": column, "fieldChanges": True,
                                   "filterChanges": True}
    return spec


def clear_button(box):
    default = {"id": "default"}
    return visual(
        "actionButton", box, alt="Clear all filters",
        objects={"icon": [options(default, shapeType="clearAllSlicers"),
                          options(show=False)],
                 "text": [options(show=True), options(default, text="Clear filters")]},
        frame={"visualLink": [options(show=True, type="ClearAllSlicers",
                                      tooltip="Clear all filters on this page")]})


def header(heading, note):
    """The title, page links and filters at the top of every page."""
    parts = {"title-bar": title_bar(heading, note),
             "page-links": visual("pageNavigator", (828, 12, 436, 32),
                                  alt="Links to the other pages")}
    for i, (column, label) in enumerate(SLICERS.items()):
        parts["slicer-" + column.lower().replace(" ", "-")] = slicer(
            (16 + 218 * i, 62, 210, 60), column, label)
    return parts | {"clear-filters": clear_button((1106, 77, 158, 32))}


def cards(box, items):
    """Headline numbers, each with a smaller second number below it."""
    numbers, names = [], []
    for i, (measure, (name, second)) in enumerate(items.items()):
        card = {"metadata": full_name(measure), "id": f"second-{i}"}
        every = {"data": [{"dataViewWildcard": {"matchingOption": 0}}]}
        numbers.append(options(card | every, value={"expr": field(second)}))
        names.append(options(card, titleContentType="custom", titleText=name))
    return visual("cardVisual", box, alt="Headline numbers", Data=list(items),
                  objects={"referenceLabel": numbers, "referenceLabelTitle": names})


def default_rate_chart(kind, box, title, category, sort):
    """Default rate per group, colored by risk, with a line at the average."""
    every_bar = {"data": [{"dataViewWildcard": {"matchingOption": 1}}]}
    return visual(
        kind, box, title,
        objects={
            "dataPoint": [options(every_bar, fill=fill("Risk Color"))],
            # The white background keeps labels readable where they cross the line.
            "labels": [options(enableBackground=True, backgroundColor=fill(WHITE),
                               backgroundTransparency=0)],
            "y1AxisReferenceLine": [options(
                {"id": "average"}, show=True, displayName="Average", style="dashed",
                value={"expr": field("Average Default Rate")}, position="back",
                width=1, lineColor=fill("#5b6472"), transparency=0)]},
        sort=sort, Category=[category], Y=["Default Rate"],
        Tooltips=["Loan Count", "Dollars Lent", "Expected Loss Rate"])


def paired_columns(box, title, note, category, colors, **settings):
    """Two measures side by side for every group."""
    return visual(
        "clusteredColumnChart", box, title, note, sort=(category, "Ascending"),
        objects={"dataPoint": [options({"metadata": full_name(name)}, fill=fill(color))
                               for name, color in colors.items()]},
        Category=[category], Y=list(colors), Tooltips=["Loan Count"], **settings)


def default_curves(box, title, note):
    """One line per loan year: the share of loans in default after each month."""
    def year(value):
        return {"data": [{"scopeId": {"Comparison": {
            "ComparisonKind": 0, "Left": field("Vintage"),
            "Right": {"Literal": {"Value": f"{value}L"}}}}}]}
    return visual(
        "lineChart", box, title, note,
        objects={"dataPoint": [options(year(value), fill=fill(color))
                               for value, color in YEAR_COLORS.items()],
                 "categoryAxis": [options(axisType="Scalar")]},
        Category=["Month"], Series=["Vintage"], Y=["Cumulative Default Rate"])


def color_scale(measure, colors):
    """Shade each cell by its value, blending two or three colors."""
    rule = {"nullColoringStrategy": {"strategy": {"Literal": {"Value": "'noColor'"}}}}
    stops = ["min", "max"] if len(colors) == 2 else ["min", "mid", "max"]
    for stop, (color, value) in zip(stops, colors.items()):
        rule[stop] = {"color": literal(color)["expr"]}
        if value is not None:
            rule[stop]["value"] = literal(value)["expr"]
    name = full_name(measure)
    cells = {"data": [{"dataViewWildcard": {"matchingOption": 1}}], "metadata": name}
    return options(cells, backColor={"solid": {"color": {"expr": {"FillRule": {
        "Input": {"SelectRef": {"ExpressionName": name}},
        "FillRule": {f"linearGradient{len(stops)}": rule}}}}}})


def table(box, title, note, rows, values, columns=(), row_padding=1, objects=None,
          **settings):
    """A table that fills the width of its box."""
    objects = {"grid": [options(rowPadding=row_padding)],
               "columnHeaders": [options(autoSizeColumnWidth=True,
                                         columnAdjustment="growToFit")],
               **(objects or {})}
    columns = {"Columns": list(columns)} if columns else {}
    return visual("pivotTable", box, title, note, objects, Rows=[rows], Values=values,
                  **columns, **settings)


def heatmap(box, title, note, rows, columns, measure, colors, row_padding=1):
    """One value for every pair of groups, with shaded cells."""
    return table(box, title, note, rows, [measure], [columns], row_padding,
                 {"values": [color_scale(measure, colors)]})


# ---------------------------------------------------------------------------
# The pages
# ---------------------------------------------------------------------------
def overview_page():
    bars = "clusteredBarChart"
    highest_first = ("Default Rate", "Descending")
    return header(
        "Auto-loan portfolio overview",
        "Synthetic loans, 2022-2024. Default: 90+ days late within 24 months. Orange: "
        f"above average (dashed line). Grey: under {MIN_LOANS} loans."
    ) | {
        "headline-numbers": cards((16, 128, 1248, 80), {
            "Loan Count": ("Defaults", "Defaults"),
            "Dollars Lent": ("Average loan", "Average Loan"),
            "Default Rate": ("All loans", "All Loans Default Rate"),
            "Expected Loss Rate": ("Expected loss", "Expected Loss"),
            "Return per Year": ("All loans", "All Loans Return")}),
        "default-by-credit-tier": default_rate_chart(
            "clusteredColumnChart", (16, 216, 620, 240), "Default rate by credit tier",
            "Credit Tier", ("Credit Tier", "Ascending")),
        "default-by-borrower-segment": default_rate_chart(
            bars, (644, 216, 620, 240), "Default rate by borrower segment",
            "Borrower Segment", highest_first),
        "default-by-vehicle-class": default_rate_chart(
            bars, (16, 464, 620, 240), "Default rate by vehicle class",
            "Vehicle Class", highest_first),
        "default-curves": default_curves(
            (644, 464, 620, 240), "How fast defaults build up",
            "Share of loans in default, by months since the loan was made"),
    }


def drivers_page():
    default_rate = f"Default Rate ({MIN_LOANS}+ loans)"
    blank = f"Blank: fewer than {MIN_LOANS} loans."
    return header(
        "Risk drivers",
        "What predicts default, how payment size and loan-to-value change it, and "
        "whether the model is right"
    ) | {
        "key-predictors": visual(
            "clusteredBarChart", (16, 128, 620, 284), "Key predictors of default",
            "Drop in AUC (ranking accuracy) on unseen loans when a variable is "
            "shuffled. Not filtered.",
            sort=("Drop in AUC", "Descending"),
            Category=["Predictor"], Y=["Drop in AUC"]),
        "tier-by-payment-to-income": heatmap(
            (644, 128, 620, 284), "Default rate by credit tier and payment-to-income",
            f"Monthly payment as a share of monthly income. {blank}",
            "Credit Tier", "PTI Band", default_rate, BLUES, row_padding=3),
        "model-check": paired_columns(
            (16, 420, 620, 284), "Model check: predicted and actual default rate",
            f"{config.TEST_VINTAGE} loans, which the model never saw, by predicted risk",
            "Risk Band", {"Predicted Default Rate": LIGHT_BLUE, "Default Rate": BLUE},
            test_loans=True, labels={"Default Rate": "Actual Default Rate"}),
        "tier-by-loan-to-value": heatmap(
            (644, 420, 620, 284), "Default rate by credit tier and loan-to-value",
            f"Loan as a share of the car's value. {blank}",
            "Credit Tier", "LTV Band", default_rate, BLUES, row_padding=3),
    }


def loss_page():
    return header(
        "Loss and pricing",
        "Where the losses come from, and whether the interest rate covers them"
    ) | {
        "headline-numbers": cards((16, 128, 1248, 80), {
            "Expected Loss": ("Share of dollars lent", "Expected Loss Rate"),
            "Actual Net Loss": ("Share of dollars lent", "Actual Net Loss Rate"),
            "Average APR": ("Break-even", "Break-Even APR"),
            "Return per Year": ("All loans", "All Loans Return")}),
        "lent-and-lost": paired_columns(
            (16, 216, 620, 240), "Who gets the money and who causes the losses",
            "Share of dollars lent and of expected loss, by credit tier",
            "Credit Tier", {"Share of Dollars Lent": BLUE,
                            "Share of Expected Loss": ORANGE}),
        "return-by-tier-and-risk": heatmap(
            (644, 216, 620, 240), "Return per year by credit tier and predicted risk",
            f"After all costs and losses. Blank: fewer than {MIN_LOANS} loans.",
            "Credit Tier", "Risk Band", f"Return per Year ({MIN_LOANS}+ loans)",
            RED_TO_BLUE),
        "pricing-check": table(
            (16, 464, 1248, 240), f"Pricing check on the {config.TEST_VINTAGE} loans",
            "Priced too low: the lender's APR (with carmaker subsidies on 0% loans) is "
            "more than a point below break-even, the rate that covers all costs and "
            "expected loss",
            "Credit Tier", ["Loan Count", "Average Lender APR", "Break-Even APR",
                            "Priced Too Low", "Share Priced Too Low",
                            "Profit on Those Loans"], test_loans=True),
    }


PAGES = {"overview": ("Portfolio Overview", overview_page),
         "drivers": ("Risk Drivers", drivers_page),
         "loss": ("Loss and Pricing", loss_page)}


def report_pages():
    """{page: (title, {visual name: visual})}, with the layer order filled in."""
    pages = {}
    for name, (title, build) in PAGES.items():
        visuals = build()
        for order, spec in enumerate(visuals.values()):
            spec["position"] |= {"z": order * 100, "tabOrder": order * 100}
        pages[name] = (title, visuals)
    return pages
