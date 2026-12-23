"""Build the presentation (presentation/auto_loan_credit_risk.pptx).

Charts are native PowerPoint charts, so they can be edited in PowerPoint. All
numbers come from the same result files as the report.
"""

import datetime

import pandas as pd
from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import (XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION,
                             XL_TICK_LABEL_POSITION)
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from sklearn.metrics import roc_curve

from src import config, finance
from src.features import NUMERIC_FEATURES, TARGET
from src.office import make_reproducible
from src.results import (MIN_LOANS, benchmark_rows, count, in_redraws, join_words,
                         load_results, money, pct, performance_rows, redraw_rows,
                         signed_pct)
from src.robustness import REDRAWS
from src.utils import load_processed

OUTPUT_NAME = "auto_loan_credit_risk.pptx"

NAVY = RGBColor(0x0E, 0x2A, 0x4F)
BLUE = RGBColor(0x25, 0x7D, 0xE0)
ORANGE = RGBColor(0xF4, 0x72, 0x30)
DARK_ORANGE = RGBColor(0xC2, 0x41, 0x0C)   # for text, which needs more contrast
AQUA = RGBColor(0x00, 0xB8, 0x94)
INK = RGBColor(0x19, 0x19, 0x19)
MUTED = RGBColor(0x66, 0x66, 0x66)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PALE = RGBColor(0xF1, 0xF5, 0xFB)
GRID = RGBColor(0xE7, 0xE7, 0xE7)
FONT = "Calibri"
BULLET_INDENT = Inches(0.22)


# ---------------------------------------------------------------------------
# Building blocks. Boxes are (left, top, width, height) in inches.
# ---------------------------------------------------------------------------
def inches(box):
    return [Inches(v) for v in box]


def write(frame, lines, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT,
          space_after=8):
    """Fill a text frame. A line is a string or (string, {overrides})."""
    frame.word_wrap = True
    for i, line in enumerate(lines):
        text, style = line if isinstance(line, tuple) else (line, {})
        paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        paragraph.alignment = style.get("align", align)
        paragraph.space_after = Pt(style.get("space_after", space_after))
        run = paragraph.add_run()
        run.text = text
        run.font.name = FONT
        run.font.size = Pt(style.get("size", size))
        run.font.bold = style.get("bold", bold)
        run.font.color.rgb = style.get("color", color)


def add_text(slide, box, lines, anchor=MSO_ANCHOR.TOP, **style):
    frame = slide.shapes.add_textbox(*inches(box)).text_frame
    frame.vertical_anchor = anchor
    write(frame, lines, **style)
    return frame


def add_bullets(slide, box, items, size=18):
    frame = add_text(slide, box, items, size=size, space_after=12)
    for paragraph in frame.paragraphs:
        # A real bullet, so wrapped lines line up under the text.
        properties = paragraph._p.get_or_add_pPr()
        properties.set("marL", str(BULLET_INDENT))
        properties.set("indent", str(-BULLET_INDENT))
        bullet = properties.makeelement(qn("a:buChar"), {"char": "\u2022"})
        properties.append(bullet)


def add_panel(slide, box):
    """A pale rectangle that sits behind text."""
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, *inches(box))
    shape.fill.solid()
    shape.fill.fore_color.rgb = PALE
    shape.line.fill.background()
    shape.shadow.inherit = False


def add_stat(slide, box, value, caption, color=BLUE):
    """A large headline number with a short explanation."""
    left, top, width, height = box
    add_panel(slide, box)
    add_text(slide, (left + 0.15, top + 0.2, width - 0.3, 1.0), [value], size=48,
             bold=True, color=color, align=PP_ALIGN.CENTER)
    add_text(slide, (left + 0.25, top + 1.35, width - 0.5, height - 1.5),
             [caption], size=16, color=INK, align=PP_ALIGN.CENTER)


def blank_slide(deck, title, notes, box=(0.6, 0.35, 12.1, 0.95), size=28,
                color=NAVY):
    """A slide with nothing but a title and speaker notes."""
    slide = deck.slides.add_slide(deck.slide_layouts[5])   # "Title Only"
    heading = slide.shapes.title
    heading.left, heading.top, heading.width, heading.height = inches(box)
    heading.text_frame.vertical_anchor = MSO_ANCHOR.BOTTOM
    write(heading.text_frame, [title], size=size, bold=True, color=color)
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def new_slide(deck, title, notes):
    """The standard slide: title and page number."""
    slide = blank_slide(deck, title, notes)
    add_text(slide, (12.0, 6.98, 0.9, 0.35), [str(len(deck.slides))], size=11,
             color=MUTED, align=PP_ALIGN.RIGHT)
    return slide


def add_footnote(slide, text):
    add_text(slide, (0.6, 6.98, 11.0, 0.35), [text], size=11, color=MUTED)


def add_table(slide, box, rows, widths, size=14, fills=None, header_fill=NAVY):
    """rows[0] is the header. `fills` maps (row, col) to a (fill, text) color."""
    left, top, width, height = box
    shape = slide.shapes.add_table(len(rows), len(rows[0]), *inches(box))
    table = shape.table
    for j, share in enumerate(widths):
        table.columns[j].width = Inches(width * share / sum(widths))
    for i, row in enumerate(rows):
        table.rows[i].height = Inches(height / len(rows))
        for j, value in enumerate(row):
            cell = table.cell(i, j)
            fill, ink = (header_fill, WHITE) if i == 0 else (
                PALE if i % 2 == 0 else WHITE, INK)
            if fills and (i, j) in fills:
                fill, ink = fills[(i, j)]
            cell.fill.solid()
            cell.fill.fore_color.rgb = fill
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.text = ""
            write(cell.text_frame, [str(value)], size=size, color=ink,
                  bold=i == 0, space_after=0,
                  align=PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER)


def style_axes(chart, number_format, size=13):
    chart.font.name = FONT
    chart.font.size = Pt(size)
    chart.font.color.rgb = INK
    value_axis = chart.value_axis
    value_axis.tick_labels.number_format = number_format
    value_axis.tick_labels.number_format_is_linked = False
    value_axis.major_gridlines.format.line.color.rgb = GRID
    value_axis.format.line.fill.background()


def add_chart(slide, kind, box, data, alt_text):
    """`alt_text` is what a screen reader says in place of the chart."""
    frame = slide.shapes.add_chart(kind, *inches(box), data)
    frame._element.nvGraphicFramePr.cNvPr.set("descr", alt_text)
    return frame.chart


def add_bar_chart(slide, box, categories, series, colors=(BLUE, ORANGE),
                  number_format="0%", label_format="0.0%", horizontal=False,
                  labels=True):
    data = CategoryChartData()
    data.categories = categories
    for name, values in series.items():
        data.add_series(name, [float(v) for v in values])
    kind = (XL_CHART_TYPE.BAR_CLUSTERED if horizontal
            else XL_CHART_TYPE.COLUMN_CLUSTERED)
    show = "{:.1%}".format if "%" in label_format else "{:.3f}".format
    values_in_words = [
        f"{name} - " + ", ".join(f"{c}: {show(v)}" for c, v in zip(categories, values))
        for name, values in series.items()]
    chart = add_chart(slide, kind, box, data, ". ".join(["Bar chart", *values_in_words]))
    style_axes(chart, number_format)
    chart.has_title = False
    chart.has_legend = len(series) > 1
    if chart.has_legend:
        chart.legend.position = XL_LEGEND_POSITION.TOP
        chart.legend.include_in_layout = False
    plot = chart.plots[0]
    plot.gap_width = 60
    plot.overlap = -5 if len(series) > 1 else 0
    for item, color in zip(plot.series, colors):
        item.format.fill.solid()
        item.format.fill.fore_color.rgb = color
        item.invert_if_negative = False
    if labels:
        plot.has_data_labels = True
        plot.data_labels.number_format = label_format
        plot.data_labels.number_format_is_linked = False
        plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
        plot.data_labels.font.size = Pt(12)
        chart.value_axis.visible = False
        chart.value_axis.has_major_gridlines = False
    if min(min(values) for values in series.values()) >= 0:
        chart.value_axis.minimum_scale = 0      # bars must start at zero
    # Keep category names below the bars even when some bars point down.
    chart.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    return chart


def style_line(series, color, width=2.25):
    series.smooth = False
    series.format.line.color.rgb = color
    series.format.line.width = Pt(width)


def add_price_chart(slide, box):
    prices = 100 * finance.used_car_prices()
    data = XyChartData()
    line = data.add_series("Used-car prices")
    for month, price in prices.items():
        line.add_data_point(month.year + (month.month - 0.5) / 12, round(price, 1))
    chart = add_chart(
        slide, XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, box, data,
        f"Line chart of used-car prices, where the average for 2024 is 100. They peak at "
        f"{prices.max():.0f} in {prices.idxmax().year} and end at {prices.iloc[-1]:.0f} in "
        f"{prices.index[-1].year}")
    style_axes(chart, "0")
    chart.has_title = chart.has_legend = False
    chart.value_axis.minimum_scale, chart.value_axis.maximum_scale = 90, 125
    years = chart.category_axis
    years.minimum_scale, years.maximum_scale, years.major_unit = 2022, 2027, 1
    years.has_major_gridlines = False
    years.tick_labels.number_format = "0"
    years.tick_labels.number_format_is_linked = False
    style_line(chart.plots[0].series[0], BLUE)


def add_roc_chart(slide, box, predictions, names, results):
    data = XyChartData()
    for name in names:
        false_pos, true_pos, _ = roc_curve(predictions[TARGET], predictions[name])
        step = max(len(false_pos) // 90, 1)
        points = list(zip(false_pos[::step], true_pos[::step])) + [(1.0, 1.0)]
        series = data.add_series(
            f"{name} ({results.test['models'][name]['auc']:.3f})")
        for x, y in points:
            series.add_data_point(round(float(x), 4), round(float(y), 4))
    chance = data.add_series("Random guess")
    chance.add_data_point(0, 0)
    chance.add_data_point(1, 1)

    chart = add_chart(
        slide, XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, box, data,
        "ROC curves on 2024 loans, with the AUC in brackets: "
        + ", ".join(s.name for s in list(data)[:-1]))
    style_axes(chart, "0%", size=12)
    chart.has_title = False
    chart.has_legend = True
    chart.legend.position = XL_LEGEND_POSITION.BOTTOM
    chart.legend.include_in_layout = False
    for axis, title in [(chart.category_axis, "False positive rate"),
                        (chart.value_axis, "True positive rate")]:
        axis.minimum_scale, axis.maximum_scale = 0, 1
        axis.has_title = True
        axis.axis_title.text_frame.text = title
        axis.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(12)
    chart.category_axis.tick_labels.number_format = "0%"
    chart.category_axis.tick_labels.number_format_is_linked = False
    *models, chance = chart.plots[0].series
    for series, color in zip(models, [BLUE, ORANGE, AQUA]):
        style_line(series, color)
    style_line(chance, MUTED, width=1)


# ---------------------------------------------------------------------------
# Slides
# ---------------------------------------------------------------------------
def title_slide(deck, r):
    slide = blank_slide(
        deck, config.TITLE,
        "Introduce the project: a default model for auto loans and what it says "
        "about the portfolio. Say up front that the data is simulated.",
        box=(0.85, 1.5, 11.5, 2.5), size=40, color=WHITE)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = NAVY
    lines = [f"Predicting 24-month default on a simulated portfolio of "
             f"{count(r.portfolio['loans'])} auto loans"]
    if r.author:
        lines.append(r.author)
    add_text(slide, (0.85, 4.1, 11.5, 1.4), lines, size=20, color=WHITE)


def summary_slide(deck, r):
    slide = new_slide(
        deck, "The model finds risk that a credit score alone misses",
        "Three takeaways. The rest of the talk backs up each one. The new portfolios are "
        "the same simulation run again with different random numbers.")
    lead, loss = (r.redraws.loc[name, "average"]
                  for name in ("lead_over_score", "reprice_return"))
    add_stat(slide, (0.6, 1.9, 3.85, 3.3), f"{r.champion['auc']:.3f}",
             f"Test AUC on 2024 loans, against {r.benchmark['auc']:.3f} using "
             f"the credit score alone (average lead in {REDRAWS} new portfolios: "
             f"{lead:.3f})")
    add_stat(slide, (4.74, 1.9, 3.85, 3.3),
             pct(r.test["top_two_decile_capture"], 0),
             "of all defaults sit in the riskiest 20% of loans")
    add_stat(slide, (8.88, 1.9, 3.85, 3.3), signed_pct(r.pricing["reprice_return"]),
             f"annual return on the {pct(r.pricing['reprice_share'], 0)} of loans "
             "priced more than a point below the model's break-even APR "
             f"({signed_pct(loss)} on average in {REDRAWS} new portfolios)",
             color=DARK_ORANGE)
    add_text(slide, (0.6, 5.6, 12.1, 1.0), [
        "Recommendation: reprice loans that are more than a point below the model's "
        "break-even APR, charge more as loan-to-value rises, and act on the first late "
        "payment."],
        size=18)


def approach_slide(deck, r):
    p, t = r.portfolio, r.training
    slide = new_slide(
        deck, "Data and approach",
        "Walk left to right. Stress the out-of-time split: train on older loans, "
        "test on the newest, like a real lender would.")
    steps = [
        ("1. Data", f"{count(p['loans'])} loans, monthly payment histories, "
                    "repossession results (simulated)"),
        ("2. Features", "Payment-to-income, debt-to-income, loan-to-value, "
                        "depreciation and months underwater"),
        ("3. Models", "Logistic regression and random forest, tuned with "
                      "5-fold cross-validation"),
        ("4. Decisions", "Expected loss, break-even APR, stress test, Power BI "
                         "dashboard"),
    ]
    for i, (name, text) in enumerate(steps):
        left = 0.6 + i * 3.08
        add_panel(slide, (left, 1.9, 2.86, 2.5))
        add_text(slide, (left + 0.15, 2.05, 2.56, 0.5), [name], size=20, bold=True,
                 color=BLUE)
        add_text(slide, (left + 0.15, 2.7, 2.56, 1.6), [text], size=16)
    add_bullets(slide, (0.6, 4.85, 12.1, 1.8), [
        f"Target: 90+ days past due within 24 months "
        f"({pct(p['default_rate'])} of loans)",
        f"Train on 2022-23 originations ({count(t['train_loans'])}), test on "
        f"2024 ({count(t['test_loans'])})",
        "Left out on purpose: age and features tied to it (fair lending), and APR "
        "(circular)",
    ], size=17)
    add_footnote(slide, "All data is synthetic. Results illustrate the method, "
                        "not a real lender.")


def tier_slide(deck, r):
    tiers = r.tiers
    slide = new_slide(
        deck, "Default risk rises steeply as credit tier falls",
        "The bureau score does a lot of the work. Next slide shows what it "
        "misses.")
    add_bar_chart(slide, (0.5, 1.7, 8.9, 5.1), list(tiers.index),
                  {"24-month default rate": tiers["default_rate"]})
    subprime = r.portfolio["subprime_share_of_originations"]
    add_panel(slide, (9.7, 1.95, 3.0, 4.6))
    add_text(slide, (9.9, 2.15, 2.6, 4.3), [
        (pct(tiers.loc["Super Prime", "default_rate"]),
         {"size": 32, "bold": True, "color": BLUE, "space_after": 0}),
        ("super prime default rate", {"size": 15, "space_after": 18}),
        (pct(tiers.loc["Deep Subprime", "default_rate"], 0),
         {"size": 32, "bold": True, "color": DARK_ORANGE, "space_after": 0}),
        ("deep subprime default rate", {"size": 15, "space_after": 18}),
        (f"Subprime tiers are {pct(subprime)} of dollars lent.", {"size": 15}),
    ])
    add_footnote(slide, f"All {count(r.portfolio['loans'])} loans; 'No Score' = "
                        "thin credit file.")


def shade(value, top=0.4):
    """Blue ramp for heat tables, with readable text. Blank cells stay white."""
    if pd.isna(value):
        return WHITE, MUTED
    share = min(max(value / top, 0), 1)
    low, high = (0xF2, 0xF8, 0xFE), (0x0E, 0x3D, 0x7E)
    fill = RGBColor(*[int(a + (b - a) * share) for a, b in zip(low, high)])
    return fill, WHITE if share > 0.65 else INK


def within_tier_slide(deck, r):
    slide = new_slide(
        deck, "Within a tier, payment size and loan-to-value still matter",
        "Read across a row: same credit tier, very different default rates.")
    for left, grid, caption in [
            (0.6, r.heat_pti, "Default rate by payment-to-income"),
            (6.85, r.heat_ltv, "Default rate by loan-to-value")]:
        add_text(slide, (left, 1.75, 5.9, 0.45), [caption], size=18, bold=True)
        rows = [["Tier", *grid.columns]]
        fills = {}
        for i, (tier, values) in enumerate(grid.iterrows(), start=1):
            rows.append([tier, *["\u2013" if pd.isna(v) else pct(v, 0)
                                 for v in values]])
            for j, v in enumerate(values, start=1):
                fills[(i, j)] = shade(v)
        add_table(slide, (left, 2.3, 5.9, 3.3), rows, [1.7, 1, 1, 1, 1],
                  size=14, fills=fills)
    pti, ltv = r.heat_pti, r.heat_ltv
    add_text(slide, (0.6, 5.9, 12.1, 0.9), [
        f"Prime borrowers: {pct(pti.loc['Prime', 'under 8%'])} default with a "
        f"payment under 8% of income, {pct(pti.loc['Prime', '16%+'])} at 16% or "
        f"more. Subprime at 120%+ loan-to-value: "
        f"{pct(ltv.loc['Subprime', '120%+'], 0)}."], size=18)
    add_footnote(slide, f"\u2013 = fewer than {MIN_LOANS} loans.")


def vehicle_slide(deck, r):
    vehicles = r.vehicles.sort_values("default_rate", ascending=False)
    electric, pickup = vehicles.loc["Electric"], vehicles.loc["Pickup"]
    slide = new_slide(
        deck, "Vehicle class mostly shows who buys the car",
        "Compacts and sedans default about twice as often as SUVs. That looks like a "
        "vehicle effect, but their buyers have weaker credit. The orange bars give every "
        "loan the average default rate of its credit tier, and they come close to the "
        "actual rates. The car matters after a default: electric cars lose value "
        "fastest, so the lender gets less back.")
    add_text(slide, (0.6, 1.7, 8.4, 0.45), ["24-month default rate by vehicle class"],
             size=18, bold=True)
    add_bar_chart(slide, (0.5, 2.15, 8.9, 4.6), list(vehicles.index),
                  {"Actual": vehicles["default_rate"],
                   "Expected from credit tier alone": vehicles["rate_from_tier"]})
    add_panel(slide, (9.7, 1.95, 3.0, 4.6))
    big = {"size": 32, "bold": True, "space_after": 0}
    add_text(slide, (9.9, 2.15, 2.6, 4.3), [
        (f"{vehicles.loc['Compact', 'avg_score']:.0f}", {**big, "color": BLUE}),
        (f"average credit score of compact-car buyers, against "
         f"{electric['avg_score']:.0f} for electric cars",
         {"size": 15, "space_after": 18}),
        (pct(electric["lgd"], 0), {**big, "color": DARK_ORANGE}),
        (f"of the balance is the expected loss if a typical electric-car loan "
         f"defaults, against {pct(pickup['lgd'], 0)} for a pickup, because electric "
         "cars lose value fastest", {"size": 15}),
    ])
    add_footnote(slide, f"All {count(r.portfolio['loans'])} loans.")


def model_slide(deck, r):
    lead = r.redraws.loc["lead_over_score"]
    slide = new_slide(
        deck, "The model ranks loans better than the credit score alone",
        "AUC: chance the model ranks a random defaulter above a random payer. The "
        f"model beat the credit score in {in_redraws(r, 'lead_over_score > 0')} new "
        "random portfolios too, by "
        f"{lead['average']:.3f} on average, against {lead['here']:.3f} here. The two "
        "models are close. If asked why the forest is not better: I simulated risk "
        "mostly as a sum of separate effects, which suits a logistic regression.")
    predictions = load_processed("test_predictions")
    add_roc_chart(slide, (0.5, 1.65, 6.6, 5.2), predictions,
                  list(r.test["models"]), r)
    rows = [["Model", "AUC", "KS", "Brier"]]
    short = {"Logistic Regression": "Logistic regression",
             "Random Forest": "Random forest",
             "Credit score only": "Credit score only"}
    for name, m in r.test["models"].items():
        rows.append([short[name], f"{m['auc']:.3f}", f"{m['ks']:.3f}",
                     f"{m['brier']:.4f}"])
    add_table(slide, (7.4, 1.95, 5.3, 1.9), rows, [2.4, 1, 1, 1], size=14)
    add_bullets(slide, (7.4, 4.2, 5.3, 2.6), [
        "Tested on 2024 loans the models never saw",
        "The two models are close. I chose by cross-validation log loss, not by test "
        "results",
        f"Predicts {pct(r.champion['mean_predicted'])} default, but "
        f"{pct(r.champion['actual_rate'])} happened: it learned while used-car prices fell",
        f"My engineered features beat raw dollar amounts in "
        f"{in_redraws(r, 'auc > auc_dollar_amounts')} random portfolios, by a small "
        "margin",
    ], size=16)


def driver_slide(deck, r):
    first, *others = r.importance["label"].head(3)
    slide = new_slide(
        deck, f"{first} matters most, then {join_words(others).lower()}",
        "Permutation importance: how much AUC we lose if we scramble a feature, "
        "measured on loans the model had not seen. Vehicle depreciation is not here: it "
        "changes how much is lost on a default, not how often borrowers default.")
    top = r.importance.head(8).iloc[::-1]
    add_text(slide, (0.6, 1.7, 7.0, 0.45),
             ["Drop in AUC when a feature is shuffled"], size=18, bold=True)
    add_bar_chart(slide, (0.5, 2.2, 7.4, 4.7), list(top["label"]),
                  {"Importance": top["importance"]}, horizontal=True,
                  number_format="0.00", label_format="0.000")
    # Numeric effects first, then the two largest differences between groups.
    # Effects that the redraws did not confirm are left out.
    odds = r.odds[r.odds["typical"]]
    numeric = odds[odds["term"].isin(NUMERIC_FEATURES)]
    groups = odds[odds["label"].str.contains("vs.", regex=False)].head(2)
    lines = [f"{row.label} +1 SD: {row.odds_ratio:.2f}x"
             for row in numeric.head(4).itertuples()]
    lines += [f"{row.label}: {row.odds_ratio:.2f}x" for row in groups.itertuples()]
    add_panel(slide, (8.3, 1.9, 4.4, 4.8))
    add_text(slide, (8.5, 2.05, 4.0, 4.5), [
        ("Change in the odds of default", {"bold": True, "size": 18}), *lines,
        ("Above 1x raises risk; below 1x lowers it. SD = standard deviation. "
         "All significant at p < 0.05 and within the range of new random portfolios.",
         {"size": 13, "color": MUTED}),
    ], size=16)


def decile_slide(deck, r):
    deciles = r.tables["deciles"]
    slide = new_slide(
        deck, "Appendix: defaults are concentrated in the riskiest loans",
        "Backup slide. This is what makes the score useful: a small review queue catches "
        "a large share of problems.")
    add_bar_chart(slide, (0.5, 1.7, 8.9, 5.1),
                  [str(d) for d in deciles["decile"]],
                  {"Default rate": deciles["default_rate"]})
    add_panel(slide, (9.7, 1.95, 3.0, 4.6))
    lines = []
    for key, share in [("top_decile_capture", "10%"),
                       ("top_two_decile_capture", "20%"),
                       ("top_three_decile_capture", "30%")]:
        lines.append((pct(r.test[key], 0),
                      {"size": 32, "bold": True, "color": BLUE, "space_after": 0}))
        lines.append((f"of defaults are in the riskiest {share}",
                      {"size": 15, "space_after": 22}))
    add_text(slide, (9.9, 2.15, 2.6, 4.3), lines)
    add_footnote(slide, "2024 test loans grouped into ten equal groups by "
                        "predicted risk (1 = riskiest).")


def loss_slide(deck, r):
    p, tiers = r.portfolio, r.tiers
    lean = r.redraws.loc["loss_ratio", "average"] - 1
    slide = new_slide(
        deck, "Subprime is a small slice of lending but a large slice of loss",
        "Expected loss = probability of default x loss given default x balance "
        "at default.")
    add_bar_chart(slide, (0.5, 1.7, 8.9, 5.1), list(tiers.index),
                  {"Share of dollars lent": tiers["share_of_originations"],
                   "Share of expected loss": tiers["share_of_expected_loss"]},
                  label_format="0%")
    add_panel(slide, (9.7, 1.95, 3.0, 4.6))
    add_text(slide, (9.9, 2.15, 2.6, 4.3), [
        (money(p["expected_loss"]),
         {"size": 32, "bold": True, "color": BLUE, "space_after": 0}),
        (f"expected loss, {pct(p['el_rate'], 2)} of dollars lent",
         {"size": 15, "space_after": 18}),
        (f"Back-test on 2024: predicted {money(p['test_predicted_loss'])}, "
         f"actual {money(p['test_actual_loss'])}. In {REDRAWS} new random portfolios "
         f"the method ran {pct(lean, 0)} high on average.",
         {"size": 15, "space_after": 18}),
        (f"Loans that defaulted lost {pct(p['avg_lgd'], 0)} of the balance on "
         "average.", {"size": 15}),
    ])


def example_slide(deck, r):
    low, high = (row for _, row in r.tables["example_pair"].iterrows())
    slide = new_slide(
        deck, "Similar credit scores, same rate, very different risk",
        "I picked the two prime new-car loans that look most alike to the lender but not "
        "to the model. Walk through the arithmetic: PD x LGD x EAD gives the expected "
        "loss, and the expected loss sets the break-even APR. The warnings about Loan B "
        "are its payment, which takes a large part of the borrower's income, and its "
        "loan-to-value.")
    rows = [["2024 new-car loans", "Loan A", "Loan B"],
            ["Credit score", *[f"{x['credit_score']:.0f}" for x in (low, high)]],
            ["Loan", *[f"{money(x['loan_amount'])}, {x['term_months']} months"
                       for x in (low, high)]],
            ["Loan-to-value", *[pct(x["ltv"], 0) for x in (low, high)]],
            ["Payment-to-income", *[pct(x["pti_ratio"], 0) for x in (low, high)]],
            ["Debt-to-income", *[pct(x["dti_ratio"], 0) for x in (low, high)]],
            ["APR charged", *[pct(x["apr"]) for x in (low, high)]],
            ["Probability of default (PD)", *[pct(x["pd"]) for x in (low, high)]],
            ["Loss given default (LGD)", *[pct(x["lgd"], 0) for x in (low, high)]],
            ["Balance at default (EAD)", *[money(x["ead"]) for x in (low, high)]],
            ["Expected loss", *[money(x["expected_loss"]) for x in (low, high)]],
            ["Break-even APR", *[pct(x["break_even_apr"]) for x in (low, high)]]]
    add_table(slide, (0.6, 1.8, 8.4, 4.9), rows, [1.6, 1.2, 1.2], size=16)
    add_panel(slide, (9.4, 1.8, 3.3, 4.9))
    margins = [x["apr"] - x["break_even_apr"] for x in (low, high)]
    add_text(slide, (9.6, 2.1, 2.9, 4.4), [
        (signed_pct(margins[0]), {"size": 36, "bold": True, "color": BLUE,
                                  "space_after": 0}),
        ("Loan A: APR minus break-even. Room for profit.",
         {"size": 16, "space_after": 30}),
        (signed_pct(margins[1]), {"size": 36, "bold": True, "color": DARK_ORANGE,
                                  "space_after": 0}),
        ("Loan B: APR minus break-even. Expected to lose money.", {"size": 16}),
    ])


def pricing_slide(deck, r):
    pr, a = r.pricing, r.actions
    low, high = pr["reprice_return_interval"]
    redraws = r.redraws.loc["reprice_return"]
    known = r.redraws.loc["known_reprice_return", "here"]
    far_below = r.tables["pricing_test"].iloc[-1]
    slide = new_slide(
        deck, "Loans priced more than a point below break-even lose money",
        "Break-even APR = funding + servicing + (expected loss + origination "
        "cost) / expected balance. Each pair of bars is a group of 2024 loans, "
        "sorted by how far the APR is above or below break-even. Realized returns "
        "follow the expected ones, except that the lowest group did better than expected "
        f"here. Only {count(pr['reprice_loans'] * far_below['default_rate'])} of its loans "
        "defaulted, so luck matters: that is why the panel also shows the new portfolios. "
        "Loans up to a point short came out about even, so the larger gaps come first. If "
        "asked whether "
        "a higher rate would backfire: at break-even the average payment on these loans "
        f"goes from {money(a['payment_now'])} to {money(a['payment_at_break_even'])}, the "
        f"average PD from {pct(a['pd_now'])} to {pct(a['pd_at_break_even'])}, and "
        f"{a['over_limit']} of them would break the lender's limits on payments, debt or "
        "rates. Those need "
        "more money down, or a no. If asked about look-ahead: with only what was known in "
        f"January 2024, these loans still returned {signed_pct(known)} a year. If asked "
        f"about the {pct(config.COST_OF_FUNDS)} "
        "funding cost: US banks averaged 2.6% in 2024 and consumer lenders 3.8% (FDIC).")
    table = r.tables["return_by_margin"]
    add_text(slide, (0.6, 1.7, 8.4, 0.45),
             ["Annual return by APR minus break-even APR (points)"], size=18, bold=True)
    add_bar_chart(slide, (0.5, 2.15, 8.6, 4.6), list(table["margin_band"]),
                  {"Expected by the model": table["expected_return"],
                   "Realized": table["annual_return"]},
                  colors=(ORANGE, BLUE), label_format="+0.0%;-0.0%")
    add_panel(slide, (9.4, 1.8, 3.3, 4.9))
    big = {"size": 32, "bold": True, "space_after": 0}
    add_text(slide, (9.6, 1.9, 2.9, 4.7), [
        (pct(pr["reprice_share"], 0), {**big, "color": BLUE}),
        ("of 2024 loans are more than a point below break-even",
         {"size": 15, "space_after": 12}),
        (signed_pct(pr["reprice_return"]), {**big, "color": DARK_ORANGE}),
        (f"annual return on them (95% interval {signed_pct(low)} to "
         f"{signed_pct(high)}). In {REDRAWS} new portfolios: "
         f"{signed_pct(redraws['average'])} on average, below zero in "
         f"{in_redraws(r, 'reprice_return < 0')}", {"size": 15, "space_after": 12}),
        (money(-a["reprice_profit"]), {**big, "color": DARK_ORANGE}),
        ("lost on them. The other underpriced loans lost less, although there are more of "
         "them", {"size": 15}),
    ])
    other = r.tables["funding_sensitivity"].iloc[2]
    add_footnote(slide, f"Below break-even at all: {pct(pr['underpriced_share'], 0)} of "
                        f"loans with my {pct(config.COST_OF_FUNDS)} funding cost, "
                        f"{pct(other['underpriced_share'], 0)} at "
                        f"{pct(other['cost_of_funds'])}. "
                        f"{pct(pr['new_share_of_underpriced'], 0)} of them are for new "
                        "cars.")


def ltv_slide(deck, r):
    pr, table = r.pricing, r.tables["return_by_tier_ltv"]
    slide = new_slide(
        deck, "The APR ignores loan-to-value, but the risk does not",
        "A bigger loan against the same car defaults more often and loses more when "
        "it does. The simulated lender does not price for that. I built it this way; "
        "the point is that the method finds the gap. If asked why the APR still rises a "
        "little: more of the loans with a high loan-to-value are for used cars.")
    for left, tier in [(0.5, "Prime"), (6.9, "Subprime")]:
        rows = table[table["credit_tier"] == tier]
        add_text(slide, (left + 0.1, 1.7, 5.8, 0.45), [f"{tier} loans"], size=18,
                 bold=True)
        add_bar_chart(slide, (left, 2.15, 5.9, 3.55), list(rows["ltv_band"]),
                      {"APR charged": rows["avg_apr"],
                       "Break-even APR": rows["avg_break_even_apr"]})
    add_text(slide, (0.6, 5.8, 12.1, 0.95), [
        f"Loans above 120% loan-to-value returned {signed_pct(pr['high_ltv_return'])} "
        f"a year, against {signed_pct(pr['other_ltv_return'])} for all others. In "
        f"{pct(pr['high_ltv_old_debt_share'], 0)} of them the buyer had added debt from "
        "an old car. Raise the APR with loan-to-value, or require more money down."],
        size=18)
    add_footnote(slide, "Average rates by loan-to-value band, all three vintages.")


def stress_slide(deck, r):
    p = r.portfolio
    slide = new_slide(
        deck, f"Appendix: a recession scenario raises expected loss "
              f"{pct(p['stress_increase'], 0)}",
        "Backup slide. Two real shocks together: auto delinquency rose this much from "
        "the end of "
        "2006 to early 2009, and used-car prices fell this much in 2022. Banks must "
        "reserve for the whole loan term, so a real reserve would be higher than "
        "this 24-month figure.")
    table = r.tables["stress_test"]
    add_bar_chart(slide, (0.5, 1.7, 8.9, 5.1), list(table["credit_tier"]),
                  {"Base case": table["base_el_rate"],
                   "Stress case": table["stressed_el_rate"]})
    add_panel(slide, (9.7, 1.95, 3.0, 4.6))
    add_text(slide, (9.9, 2.15, 2.6, 4.3), [
        ("Stress case", {"bold": True, "size": 18}),
        (f"Default odds +{pct(config.STRESS_ODDS_MULTIPLIER - 1, 0)}, auction "
         f"prices -{pct(config.STRESS_PRICE_SHOCK, 0)}", {"size": 15}),
        (f"{money(p['stress_base_el'])} \u2192 {money(p['stress_el'])}",
         {"size": 24, "bold": True, "color": DARK_ORANGE}),
        (f"Reserves cover the {money(p['stress_base_el'])} expected over 24 months. "
         f"The extra {money(p['stress_el'] - p['stress_base_el'])} has to come from "
         "capital.",
         {"size": 15}),
    ])
    add_footnote(slide, "Expected loss as a share of dollars lent. Shocks sized on "
                        "2006-09 auto delinquency (Federal Reserve) and 2022 used-car "
                        "prices (Cox Automotive).")


def early_slide(deck, r):
    e, a = r.early, r.actions
    typical = r.redraws.loc["late_payer_default_rate", "average"]
    saved = a["late_payer_loss"] / 10 / a["late_payers"]
    slide = new_slide(
        deck, "A late payment in the first six months is a strong warning",
        "This model is used after booking, for collections - not for approval. The one in "
        "ten is an example, not a result: nothing in the data shows how well calls work.")
    add_stat(slide, (0.6, 1.9, 3.85, 3.3), pct(e["flagged_default_rate"], 0),
             f"default rate for loans with a late payment in months 1-6 "
             f"({pct(typical, 0)} on average in {REDRAWS} new portfolios)",
             color=DARK_ORANGE)
    add_stat(slide, (4.74, 1.9, 3.85, 3.3), pct(e["clean_default_rate"]),
             "default rate for loans with no late payment")
    add_stat(slide, (8.88, 1.9, 3.85, 3.3),
             f"{e['early']['auc']:.3f}",
             f"AUC with payment history, up from {e['origination']['auc']:.3f} "
             "at origination")
    add_text(slide, (0.6, 5.6, 12.1, 1.1), [
        f"Only {pct(e['flagged_share'])} of open loans are flagged, but they account for "
        f"{pct(e['flagged_capture'], 0)} of later defaults and cost "
        f"{money(a['late_payer_loss'])}. If calls prevented one in ten of those defaults, "
        f"they would save about ${saved:,.0f} per borrower called."], size=18)
    add_footnote(slide, "Predicts default in months 7-24 for loans still open "
                        "after month 6 (2024 test loans).")


def robustness_slide(deck, r):
    slide = new_slide(
        deck, "Appendix: the main results repeat in new random portfolios",
        "Backup slide for the question 'how much of this is luck?' I simulated "
        f"{REDRAWS} more portfolios and repeated the analysis. The conclusions hold. The "
        "loss on badly priced loans is larger on average, and the model usually predicts "
        "too much loss. The next slide shows why.")
    rows = redraw_rows(r)
    shown = ["auc", "lead_over_score", "lead_over_forest", "reprice_return",
             "known_reprice_return", "priced_return", "high_ltv_return",
             "other_ltv_return", "late_payer_default_rate", "loss_ratio"]
    add_table(slide, (0.6, 1.8, 12.1, 4.3),
              [["Result", "This project", f"Average of {REDRAWS}", "Lowest to highest"],
               *[rows[name] for name in shown]], [2.4, 1, 1, 1.3], size=16)
    _, here, average, _ = rows["reprice_return"]
    add_text(slide, (0.6, 6.2, 12.1, 0.8), [
        f"The {here} return on badly priced loans was partly good luck: {average} is a "
        "better estimate. Predicted loss usually runs high (next slide)."], size=16)
    add_footnote(slide, "New seeds, same settings. Returns are per year.")


def price_slide(deck, r):
    change, average, steady = r.price_change, r.redraws["average"], r.steady
    slide = new_slide(
        deck, "Appendix: falling used-car prices explain the forecast error",
        "Backup slide for the question 'why does the model predict too much?' It learned "
        "from 2022-23 loans. People who bought a used car at the high prices of 2022 more "
        "often ended up owing more than it was worth, and more of them defaulted. To test "
        f"that reason, I reran the same {REDRAWS} portfolios with prices that only rise "
        "with inflation. The three years then default equally often, and the error almost "
        "disappears.")
    add_text(slide, (0.6, 1.7, 6.6, 0.45), ["Used-car prices (average for 2024 = 100)"],
             size=18, bold=True)
    add_price_chart(slide, (0.5, 2.15, 6.8, 4.6))
    rows = [[f"Average of {REDRAWS}", "Real prices", "Steady prices"]]
    for year in range(2022, config.TEST_VINTAGE + 1):
        rows.append([f"Default rate, {year} loans",
                     *[pct(x[f"default_{year}"]) for x in (average, steady)]])
    rows.append(["Predicted / actual loss, 2024",
                 *[pct(x["loss_ratio"], 0) for x in (average, steady)]])
    add_table(slide, (7.6, 1.95, 5.1, 3.0), rows, [2, 1.1, 1.1], size=14)
    add_text(slide, (7.6, 5.25, 5.1, 1.4), [
        f"Prices fell {pct(-change[2022], 0)} in the two years after the average 2022 loan "
        f"and {pct(-change[2023], 0)} after a 2023 loan. After a 2024 loan they did not "
        "change."], size=16)
    add_footnote(slide, "Prices: U.S. Bureau of Labor Statistics, series CUUR0000SETA02. "
                        "Steady prices only rise with inflation. Averages cover the new "
                        "random portfolios.")


def dashboard_slide(deck, r):
    slide = new_slide(
        deck, "A Power BI dashboard lets managers slice the portfolio",
        "If possible, switch to Power BI and demo it live: pick a credit tier, follow a "
        "page link (hold Ctrl) and show that the filter carries over. Clicking a bar also "
        "filters the rest of the page.")
    picture = slide.shapes.add_picture(
        str(config.SCREENSHOT_DIR / "overview.png"), Inches(0.62), Inches(1.72),
        width=Inches(8.7))
    picture.line.color.rgb = GRID
    picture._element.nvPicPr.cNvPr.set(
        "descr", "The Portfolio Overview page: five headline numbers, the default rate by "
        "credit tier, borrower segment and vehicle class, and default curves by loan year")
    page = {"bold": True, "color": BLUE, "size": 18, "space_after": 2}
    add_text(slide, (9.6, 1.65, 3.2, 5.0), [
        ("Portfolio Overview", page),
        "Default rate by credit tier, borrower segment and vehicle class",
        ("Risk Drivers", page),
        "Key predictors, payment size and loan-to-value; predicted vs actual on 2024 "
        "loans",
        ("Loss and Pricing", page),
        "Who causes the losses, return by risk band, and 2024 loans priced too low",
        ("Filters on every page", page),
        "Loan year, new or used, credit tier, borrower segment, vehicle class"], size=15,
        space_after=14)
    add_footnote(slide, "Orange: above the average default rate (dashed line). "
                 "File: dashboard/AutoLoanRisk.pbip")


def recommendation_slide(deck, r):
    pr, a, p = r.pricing, r.actions, r.portfolio
    slide = new_slide(
        deck, "Recommendations: fix the pricing first",
        "Tie each recommendation back to the slide that supports it. If asked why not just "
        "decline risky loans: the best cutoff on 2022-23 loans would have cost "
        f"{money(-r.cutoff['test_gain'])} in 2024, because the high interest on those "
        "loans more than covers their losses.")
    rows = [["Action", "Why"],
            ["Reprice loans over a point below break-even",
             f"They lost {money(-a['reprice_profit'])} in 2024, and lost money in "
             f"{in_redraws(r, 'reprice_return < 0')} new portfolios"],
            ["Raise the APR with loan-to-value",
             f"Loans above 120%: {signed_pct(pr['high_ltv_return'])} a year, "
             f"others {signed_pct(pr['other_ltv_return'])}"],
            ["Manually review payments of 16%+ of income",
             f"Prime defaults: {pct(r.heat_pti.loc['Prime', '16%+'])}, against "
             f"{pct(r.heat_pti.loc['Prime', 'under 8%'])} in the lowest band"],
            ["Call borrowers at the first late payment",
             f"{pct(r.early['flagged_default_rate'], 0)} of them later default, which cost "
             f"{money(a['late_payer_loss'])} on 2024 loans"],
            ["Hold capital for a downturn",
             f"Stress case adds {pct(p['stress_increase'], 0)} "
             f"({money(p['stress_el'] - p['stress_base_el'])}) to expected loss"],
            ["Re-check the model on every new vintage",
             f"In {REDRAWS} new portfolios it overestimated loss by "
             f"{pct(r.redraws.loc['loss_ratio', 'average'] - 1, 0)} on average"]]
    add_table(slide, (0.6, 1.8, 12.1, 4.9), rows, [1, 1], size=17)
    add_footnote(slide, "Declining more loans is not on the list: the best cutoff on "
                        "2022-23 loans would have lowered the profit on 2024 loans by "
                        f"{money(-r.cutoff['test_gain'])}.")


def limits_slide(deck, r):
    slide = new_slide(
        deck, "Limitations and next steps",
        "Be direct about the simulated data; expect questions on it.")
    add_text(slide, (0.6, 1.75, 5.9, 0.45), ["Limitations"], size=20, bold=True,
             color=DARK_ORANGE)
    add_bullets(slide, (0.6, 2.35, 5.8, 4.4), [
        "Synthetic data: relationships come from my assumptions",
        "Every loan was approved, so declined applicants are unknown (reject "
        "inference)",
        "24-month window misses later defaults on long loans",
        "The model learned from defaults not yet known in January 2024 (the pricing "
        "result also holds without them)",
        "Returns ignore the extra capital that risky loans require",
    ], size=17)
    add_text(slide, (6.9, 1.75, 5.8, 0.45), ["Next steps"], size=20, bold=True,
             color=BLUE)
    add_bullets(slide, (6.9, 2.35, 5.8, 4.4), [
        "Test on the loan-level files lenders publish through the SEC",
        "Compare with gradient boosting",
        "Survival model for when default happens",
        "Fair-lending tests beyond age (race and sex are not in the data)",
    ], size=17)


def benchmark_slide(deck, r):
    slide = new_slide(
        deck, "Appendix: the simulated loans look like real 2024 loans",
        "Backup slide for the question 'how realistic is your data?' I tuned the "
        "simulation until these averages came close.")
    rows = [["2024 loans", "New, simulated", "New, published", "Used, simulated",
             "Used, published"], *benchmark_rows(r)]
    add_table(slide, (0.6, 1.7, 12.1, 4.9), rows, [2, 1, 1, 1, 1], size=16)
    add_footnote(slide, "Published: Experian, State of the Automotive Finance Market, "
                        "Q4 2024 (loans only, no leases). Down payments: Edmunds, Q4 2024.")


def performance_slide(deck, r):
    slide = new_slide(
        deck, "Appendix: late payments, payoffs and recoveries are close too",
        "Backup slide for the question 'how realistic is your data?' The definitions "
        "differ a little from source to source, so these are rough comparisons. I did "
        "not tune to the row 'Ever 60+ days late', so it is an independent check.")
    source = {"experian": "Experian", "new york fed": "New York Fed", "cfpb": "CFPB",
              "prepayments": "Federal Reserve", "kbra": "KBRA", "repossessions": "CFPB"}
    rows = [["After booking", "Simulated", "Published", "Source"],
            *[[*row, source[key]] for *row, key in performance_rows(r)]]
    add_table(slide, (0.6, 1.6, 12.1, 5.1), rows, [2.6, 1, 1, 1], size=15)
    add_footnote(slide, "The report's appendix explains the differences and lists the "
                        "sources.")


def fairness_slide(deck, r):
    ages = r.tables["fair_lending_age"]
    low = ages.loc[ages["not_reviewed_ratio"] < 0.80, "age_band"]
    slide = new_slide(
        deck, "Appendix: accurate at every age, but the review flag lands unevenly",
        "Backup slide for fair-lending questions. Impact ratio = a group's share "
        "with the better outcome (not reviewed, not repriced) divided by the best "
        "group's share. Below 0.80 deserves a closer look.")
    rows = [["Age", "Loans", "Predicted default", "Actual default",
             "Sent to review", "Impact ratio", "Repriced", "Impact ratio"]]
    for row in ages.itertuples():
        rows.append([row.age_band, count(row.loans), pct(row.predicted_default),
                     pct(row.actual_default), pct(1 - row.not_reviewed, 0),
                     f"{row.not_reviewed_ratio:.2f}", pct(1 - row.not_repriced, 0),
                     f"{row.not_repriced_ratio:.2f}"])
    add_table(slide, (0.6, 1.8, 12.1, 2.7), rows,
              [1.1, 0.9, 1.5, 1.3, 1.3, 1.1, 1, 1.1], size=16)
    add_bullets(slide, (0.6, 4.8, 12.1, 2.0), [
        "Predicted rates are within the margin of error of actual rates in every band",
        f"Review rule: the impact ratio of the {join_words(low)} bands is below the 0.80 "
        "warning line",
        "Repricing loans over a point below break-even: reaches "
        f"{pct(1 - ages['not_repriced'].max(), 0)} to "
        f"{pct(1 - ages['not_repriced'].min(), 0)} of every band",
    ], size=17)


def build_deck(results):
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)
    for make in [title_slide, summary_slide, approach_slide, tier_slide,
                 within_tier_slide, vehicle_slide, model_slide, driver_slide,
                 loss_slide, example_slide, pricing_slide, ltv_slide, early_slide,
                 dashboard_slide, recommendation_slide, limits_slide,
                 decile_slide, stress_slide, robustness_slide, price_slide,
                 benchmark_slide, performance_slide, fairness_slide]:
        make(deck, results)
    properties = deck.core_properties
    properties.title = config.TITLE
    properties.author = results.author
    properties.last_modified_by = results.author
    fixed = datetime.datetime(2026, 1, 1)
    properties.created = properties.modified = fixed
    return deck


def main():
    config.ensure_dirs()
    deck = build_deck(load_results())
    path = config.SLIDES_DIR / OUTPUT_NAME
    deck.save(path)
    make_reproducible(path)
    print(f"  presentation written ({len(deck.slides)} slides)")


if __name__ == "__main__":
    main()
