"""Draw the dashboard pages with matplotlib, to see them without Power BI.

The layout comes from export_powerbi.py and the numbers are recomputed from the
dashboard's own data. These are previews, not screenshots: Power BI has its own
fonts, spacing and number formats.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src import config
from src.export_powerbi import MEASURES, SORT_BY, dashboard_data, report_pages
from src.results import MIN_LOANS
from src.visualize import AXIS, GRID, MUTED, set_style

WIDTH, HEIGHT = 1280, 720            # dashboard page in pixels
STRIP = 24                           # room for the note below the page
COLORS = ["#118dff", "#12239e"]      # first two colors of Power BI's theme


def measure(name, loans, everything):
    """The dashboard's DAX measures, written in pandas."""
    if name.endswith(f"({MIN_LOANS}+ loans)"):
        if len(loans) < MIN_LOANS:
            return np.nan
        name = name.split(" (")[0]
    if name.endswith(str(config.TEST_VINTAGE)):
        loans = loans[loans["Vintage"] == config.TEST_VINTAGE]
        name = "Average PD" if name.startswith("Predicted") else "Default Rate"
    lent, expected = loans["Loan Amount"].sum(), loans["Expected Loss Amount"].sum()
    reprice = loans[loans["Reprice"] == 1]
    return {
        "Loan Count": len(loans),
        "Originations": lent,
        "Default Rate": loans["Defaulted"].mean(),
        "Average PD": loans["PD"].mean(),
        "Expected Loss": expected,
        "EL Rate": expected / lent,
        "Net Loss": loans["Net Loss Amount"].sum(),
        "Annual Return": loans["Profit Amount"].sum() / loans["Balance Years"].sum(),
        "Average APR": loans["APR"].mean(),
        "Underpriced Share": loans["Underpriced"].mean(),
        "Reprice Share": loans["Reprice"].mean(),
        "Reprice Profit": reprice["Profit Amount"].sum(min_count=1),   # blank if none
        "Share of Originations": lent / everything["Loan Amount"].sum(),
        "Share of Expected Loss": expected / everything["Expected Loss Amount"].sum(),
    }[name]


def show(name, value):
    """Write a number the way the measure's format string does."""
    style = MEASURES[name][1]
    if pd.isna(value):
        return ""
    if style.endswith("%"):
        return f"{value:.{style.count('0') - 1}%}"
    return ("-" if value < 0 else "") + ("$" if "$" in style else "") + (
        f"{abs(value):,.0f}")


def show_short(name, value):
    """Cards shorten large numbers: 15K, $485M."""
    for size, letter in [(1e6, "M"), (1e3, "K")]:
        if value >= size:
            return show(name, value / size) + letter
    return show(name, value)


def split(loans, column):
    """The groups of a column, in the order the dashboard shows them."""
    return [(group[column].iloc[0], group)
            for _, group in loans.groupby(SORT_BY.get(column, column))]


# ---------------------------------------------------------------------------
# One function per kind of visual. Positions inside a visual are in pixels.
# ---------------------------------------------------------------------------
def draw_textbox(ax, spec, loans):
    heading, note = spec["objects"]["general"][0]["properties"]["paragraphs"]
    ax.text(8, 26, heading["textRuns"][0]["value"], fontsize=18, fontweight="bold",
            va="center")
    ax.text(8, 56, note["textRuns"][0]["value"], fontsize=9, color=MUTED, va="center")


def draw_slicer(ax, spec, loans):
    width = spec["box"][2]
    ax.text(10, 20, spec["roles"]["Values"][0], fontsize=9, va="center")
    ax.add_patch(plt.Rectangle((10, 36), width - 20, 30, fill=False, edgecolor=AXIS))
    ax.text(18, 51, "All", fontsize=9, va="center")
    ax.plot([width - 32, width - 26, width - 20], [48, 54, 48], color=MUTED)


def draw_cards(ax, spec, loans):
    names = spec["roles"]["Data"]
    width, height = spec["box"][2:]
    for i, name in enumerate(names):
        middle = (i + 0.5) * width / len(names)
        ax.text(middle, height * 0.42, show_short(name, measure(name, loans, loans)),
                fontsize=24, ha="center", va="center")
        ax.text(middle, height * 0.80, name, fontsize=10, color=MUTED, ha="center",
                va="center")


def draw_bars(ax, spec, loans):
    category, names = spec["roles"]["Category"][0], spec["roles"]["Y"]
    table = pd.DataFrame({name: {label: measure(name, group, loans)
                                 for label, group in split(loans, category)}
                          for name in names})
    if spec["kind"] == "clusteredBarChart":
        plot = ax.inset_axes((0.25, 0.04, 0.68, 0.80))
        table.sort_values(names[0]).plot.barh(ax=plot, color=COLORS, width=0.7,
                                              legend=False)
        plot.set_xticks([])
    else:
        plot = ax.inset_axes((0.02, 0.12, 0.96, 0.66))
        table.plot.bar(ax=plot, color=COLORS, width=0.7, rot=0, legend=False)
        plot.set_yticks([])
    plot.grid(False)
    plot.margins(0.02, 0.08)
    plot.tick_params(length=0, labelsize=9)
    plot.spines[:].set_visible(False)
    for name, bars in zip(names, plot.containers):
        plot.bar_label(bars, [show(name, value) for value in bars.datavalues],
                       padding=3, fontsize=9)
    if len(names) > 1:
        plot.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=len(names),
                    fontsize=9)


def draw_table(ax, spec, loans):
    roles = spec["roles"]
    rows = split(loans, roles["Rows"][0])
    if spec["sort"] and spec["sort"][1] == "Descending":
        rows.sort(key=lambda row: measure(spec["sort"][0], row[1], loans), reverse=True)
    rows.append(("Total", loans))

    if "Columns" in roles:
        name, column = roles["Values"][0], roles["Columns"][0]
        labels = [label for label, _ in split(loans, column)]
        values = [[measure(name, group[group[column] == label], loans)
                   for label in labels] + [measure(name, group, loans)]
                  for _, group in rows]
        names, header = [name] * (len(labels) + 1), [*labels, "Total"]
    else:
        names = header = roles["Values"]
        values = [[measure(name, group, loans) for name in names] for _, group in rows]

    header = [roles["Rows"][0], *header]
    text = [[label, *map(show, names, row)] for (label, _), row in zip(rows, values)]
    longest = [max(map(len, column)) for column in zip(header, *text)]
    height = min(30 * (len(rows) + 1), spec["box"][3] - 44)
    grid = ax.table(text, colLabels=header, cellLoc="right", colLoc="right",
                    colWidths=[length + 3 for length in longest],
                    bbox=(0.01, 1 - (36 + height) / spec["box"][3],
                          0.98, height / spec["box"][3]))
    grid.auto_set_font_size(False)
    for (row, column), cell in grid.get_celld().items():
        cell.set(edgecolor=GRID, fontsize=9)
        if row in (0, len(rows)):
            cell.set_text_props(fontweight="bold")
        if column == 0:
            cell.set_text_props(ha="left")
    if spec["colors"]:
        inside = np.array(values, dtype=float)[:-1, :-1]
        for (row, column), color in shades(inside, spec["colors"]).items():
            grid[row + 1, column + 1].set_facecolor(color)


def shades(values, colors):
    """The color of each filled cell, blended the way the dashboard does it."""
    stops = list(colors.values())
    if stops[0] is None:
        stops = [np.nanmin(values), np.nanmax(values)]
    low, high = stops[0], stops[-1]
    positions = [(stop - low) / (high - low) for stop in stops]
    blend = LinearSegmentedColormap.from_list("cells", list(zip(positions, colors)))
    return {place: blend((value - low) / (high - low))
            for place, value in np.ndenumerate(values) if not np.isnan(value)}


DRAW = {"textbox": draw_textbox, "slicer": draw_slicer, "cardVisual": draw_cards,
        "clusteredBarChart": draw_bars, "clusteredColumnChart": draw_bars,
        "pivotTable": draw_table}


def draw_page(visuals, loans):
    total = HEIGHT + STRIP
    fig = plt.figure(figsize=(WIDTH / 100, total / 100))
    for spec in visuals:
        x, y, width, height = spec["box"]
        ax = fig.add_axes((x / WIDTH, 1 - (y + height) / total, width / WIDTH,
                           height / total))
        ax.set(xlim=(0, width), ylim=(height, 0), xticks=[], yticks=[])
        ax.spines[:].set(visible=spec["kind"] != "textbox", color=AXIS)
        if spec["title"]:
            ax.text(12, 20, spec["title"], fontsize=11, fontweight="bold", va="center")
        DRAW[spec["kind"]](ax, spec, loans)
    fig.text(0.985, 0.012, "Layout preview drawn in Python, not a Power BI screenshot",
             ha="right", fontsize=8, color=MUTED)
    return fig


def main():
    set_style()
    loans = dashboard_data()
    for name, _, visuals in report_pages():
        fig = draw_page(visuals, loans)
        fig.savefig(config.FIGURE_DIR / f"dashboard_{name}.png",
                    metadata={"Software": None})
        plt.close(fig)
    print("  dashboard previews saved")


if __name__ == "__main__":
    main()
