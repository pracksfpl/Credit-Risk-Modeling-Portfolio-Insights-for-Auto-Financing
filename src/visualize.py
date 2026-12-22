"""Charts for the report (saved to outputs/figures/)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter
from sklearn.metrics import precision_recall_curve, roc_curve

from src import config, finance
from src.features import TARGET
from src.results import MIN_LOANS, heatmap, pct, signed_pct
from src.utils import load_metrics, load_processed, load_table

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blues", ["#f2f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list(
    "red_blue", ["#c73b3c", "#ec8f8f", "#efefef", "#84b9f3", "#1b64be"])
MODEL_COLORS = {"Logistic Regression": BLUE, "Random Forest": ORANGE,
                "Credit score only": AQUA}


def set_style():
    plt.rcParams.update({
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": AXIS,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "figure.dpi": 100,
        "savefig.dpi": 160,
    })


def percent_axis(*axes):
    """Whole-percent ticks. Steps of 2.5% would be rounded to wrong labels."""
    for axis in axes:
        axis.set_major_locator(MaxNLocator("auto", steps=[1, 2, 5, 10]))
        axis.set_major_formatter(PercentFormatter(1.0, decimals=0))


def save(fig, name, note=None):
    """Save the figure, with an optional small note below the charts."""
    space = 0.18 / fig.get_figheight() if note else 0
    fig.tight_layout(rect=(0, space, 1, 1))
    if note:
        fig.text(0.99, 0.01, note, ha="right", fontsize=8, color=MUTED)
    fig.savefig(config.FIGURE_DIR / f"{name}.png", metadata={"Software": None})
    plt.close(fig)


def label_bars(ax, bars, values, fmt="{:.1%}"):
    ax.margins(y=0.12)     # room for the numbers above the tallest bar
    for bar, value in zip(bars, values):
        ax.annotate(fmt.format(value),
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center",
                    fontsize=9)


def legend_above(ax):
    """Two series side by side above the plot, where no bar can reach them."""
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, borderaxespad=0.2)


# ---------------------------------------------------------------------------
# Exploratory charts
# ---------------------------------------------------------------------------
def default_by_tier():
    table = load_table("segment_credit_tier")
    fig, ax = plt.subplots(figsize=(8, 3.4))
    labels = [f"{t}\nn={n:,}" for t, n in zip(table["credit_tier"], table["loans"])]
    bars = ax.bar(labels, table["default_rate"], color=BLUE, width=0.62)
    label_bars(ax, bars, table["default_rate"])
    percent_axis(ax.yaxis)
    ax.grid(axis="x", visible=False)
    ax.set_title("24-month default rate by credit tier")
    save(fig, "default_by_tier")


def draw_heatmap(ax, name, title, xlabel):
    values = heatmap({key: load_table(key) for key in
                      (f"heatmap_{name}", f"heatmap_{name}_counts")}, name)
    ax.imshow(values.to_numpy(), cmap=SEQUENTIAL, vmin=0, vmax=0.4, aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values.iat[i, j]
            if pd.notna(value):
                ax.text(j, i, f"{value:.0%}", ha="center", va="center", fontsize=9,
                        color="white" if value > 0.27 else INK)
    ax.set_xticks(range(values.shape[1]), values.columns)
    ax.set_yticks(range(values.shape[0]), values.index)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(False)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def risk_heatmaps():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    draw_heatmap(axes[0], "pti", "Default rate: tier x payment-to-income",
                 "Payment-to-income")
    draw_heatmap(axes[1], "ltv", "Default rate: tier x loan-to-value",
                 "Loan-to-value at origination")
    save(fig, "risk_heatmaps", f"Blank cells have fewer than {MIN_LOANS} loans")


def segment_defaults():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    panels = [("segment_borrower_segment", "borrower_segment", "By borrower segment"),
              ("segment_vehicle_class", "vehicle_class", "By vehicle class")]
    overall = load_metrics()["portfolio"]["default_rate"]
    for ax, (name, column, title) in zip(axes, panels):
        table = load_table(name).sort_values("default_rate")
        ax.barh(table[column], table["default_rate"], color=BLUE, height=0.62)
        ax.axvline(overall, color=MUTED, linewidth=1)
        for y, rate in enumerate(table["default_rate"]):
            # The average line would cut through the label of a bar that ends just
            # short of it, so that label goes to the right of the line.
            start = overall if 0.75 * overall < rate < overall else rate
            ax.annotate(pct(rate), (start, y), xytext=(4, 0), va="center",
                        textcoords="offset points", fontsize=9)
        percent_axis(ax.xaxis)
        ax.set_xlim(0, table["default_rate"].max() * 1.2)
        ax.grid(axis="y", visible=False)
        ax.set_title(title)
    save(fig, "segment_defaults", "Vertical line = portfolio average")


def negative_equity():
    """A typical $32k, 72-month loan against three vehicle depreciation paths."""
    months = np.arange(0, 73)
    price, down = 32_000, 0.05
    amount = price * (1.08 - down)
    balance = finance.remaining_balance(amount, 0.09, 72, months)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(months, balance, color=INK, linewidth=2, label="Loan balance")
    for vclass, color in [("Pickup", BLUE), ("SUV", AQUA), ("Electric", ORANGE)]:
        value = finance.projected_value(
            np.full(len(months), price), np.full(len(months), vclass),
            np.zeros(len(months)), months)
        under = int((balance[1:] > value[1:]).sum())
        ax.plot(months, value, color=color, linewidth=2,
                label=f"{vclass} value ({under} months underwater)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v / 1000:,.0f}K"))
    ax.set_xlabel("Months since purchase")
    ax.set_xlim(0, 72)
    ax.set_ylim(0, None)
    ax.legend()
    ax.set_title("Negative equity: 72-month loan at 9% APR, 5% down, new vehicle")
    save(fig, "negative_equity")


def vintage_curves():
    table = load_table("vintage_curves")
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for (vintage, group), color in zip(table.groupby("vintage"), [BLUE, ORANGE, AQUA]):
        ax.plot(group["month_on_book"], group["cum_default_rate"], color=color,
                linewidth=2, label=f"{vintage} originations")
    percent_axis(ax.yaxis)
    ax.set_xlabel("Months on book")
    ax.set_xlim(1, config.PERFORMANCE_MONTHS)
    ax.set_ylim(0, None)
    ax.legend()
    ax.set_title("Cumulative default rate by origination year")
    save(fig, "vintage_curves")


# ---------------------------------------------------------------------------
# Model charts
# ---------------------------------------------------------------------------
def roc_and_precision_recall():
    predictions = load_processed("test_predictions")
    y = predictions[TARGET]
    metrics = load_metrics()["test"]["models"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for name, color in MODEL_COLORS.items():
        false_pos, true_pos, _ = roc_curve(y, predictions[name])
        axes[0].plot(false_pos, true_pos, color=color, linewidth=2,
                     label=f"{name} (AUC {metrics[name]['auc']:.3f})")
        precision, recall, _ = precision_recall_curve(y, predictions[name])
        # Skip the noisy left edge where only a handful of loans are flagged.
        keep = recall >= 0.02
        axes[1].plot(recall[keep], precision[keep], color=color, linewidth=2,
                     label=f"{name} (PR-AUC {metrics[name]['pr_auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], color=AXIS, linewidth=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate",
                title="ROC curve (2024 test loans)")
    axes[1].axhline(y.mean(), color=AXIS, linewidth=1)
    axes[1].set(xlabel="Recall (share of defaults caught)", ylabel="Precision",
                title="Precision-recall")
    axes[1].set_ylim(0, None)
    for ax in axes:
        percent_axis(ax.xaxis, ax.yaxis)
        ax.legend(fontsize=8)
    save(fig, "roc_pr_curves")


def calibration_and_capture():
    predictions = load_processed("test_predictions")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    top = 0
    for name in ["Logistic Regression", "Random Forest"]:
        bins = pd.qcut(predictions[name], 10, labels=False, duplicates="drop")
        grouped = predictions.groupby(bins)[[name, TARGET]].mean()
        axes[0].plot(grouped[name], grouped[TARGET], marker="o", markersize=6,
                     linewidth=2, color=MODEL_COLORS[name], label=name)
        top = max(top, grouped.to_numpy().max())
    top *= 1.1
    axes[0].plot([0, top], [0, top], color=AXIS, linewidth=1,
                 label="Perfect calibration")
    axes[0].set(xlim=(0, top), ylim=(0, top), xlabel="Average predicted PD",
                ylabel="Actual default rate",
                title="Default rate in ten groups of predicted risk")
    axes[0].legend()

    share = np.arange(0, 11) / 10
    captured = np.concatenate([[0], load_table("deciles")["cum_defaults_captured"]])
    axes[1].plot(share, captured, color=BLUE, linewidth=2, marker="o", markersize=5)
    axes[1].plot([0, 1], [0, 1], color=AXIS, linewidth=1)
    axes[1].set(title="Share of defaults captured",
                xlabel="Share of loans reviewed, riskiest first")
    for ax in axes:
        percent_axis(ax.xaxis, ax.yaxis)
    save(fig, "calibration")


def feature_importance():
    champion = load_metrics()["training"]["champion"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    names = {"logistic": "Logistic Regression", "forest": "Random Forest"}
    order = [champion] + [k for k in names if k != champion]
    for ax, key in zip(axes, order):
        table = load_table(f"importance_{key}").head(10).iloc[::-1]
        ax.barh(table["label"], table["importance"], color=MODEL_COLORS[names[key]],
                height=0.62)
        ax.hlines(table["label"], table["lowest"], table["highest"], color=INK,
                  linewidth=1)
        ax.set_title(names[key])
        ax.set_xlabel("Drop in AUC when shuffled")
        ax.grid(axis="y", visible=False)
    save(fig, "feature_importance",
         "Bar = average over six groups of unseen loans; line = lowest to highest")


# ---------------------------------------------------------------------------
# Portfolio charts
# ---------------------------------------------------------------------------
def loss_concentration():
    table = load_table("segment_credit_tier")
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(8, 3.4))
    first = ax.bar(x - 0.2, table["share_of_originations"], 0.38, color=BLUE,
                   label="Share of dollars lent")
    second = ax.bar(x + 0.2, table["share_of_expected_loss"], 0.38, color=ORANGE,
                    label="Share of expected loss")
    label_bars(ax, first, table["share_of_originations"], "{:.0%}")
    label_bars(ax, second, table["share_of_expected_loss"], "{:.0%}")
    ax.set_xticks(x, table["credit_tier"])
    percent_axis(ax.yaxis)
    ax.grid(axis="x", visible=False)
    legend_above(ax)
    ax.set_title("Where the expected loss sits")
    save(fig, "loss_concentration")


def return_by_tier_and_band():
    table = load_table("tier_by_risk_band")
    table = table[table["loans"] >= MIN_LOANS]
    tiers = [t for t in config.CREDIT_TIERS if t in set(table["credit_tier"])
             and t != "No Score"]
    bands = sorted(table["risk_band"].unique())
    returns = table.pivot(index="credit_tier", columns="risk_band",
                          values="annual_return").reindex(index=tiers, columns=bands)
    counts = table.pivot(index="credit_tier", columns="risk_band",
                         values="loans").reindex(index=tiers, columns=bands)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.imshow(np.ma.masked_invalid(returns.to_numpy(dtype=float)), cmap=DIVERGING,
              norm=TwoSlopeNorm(vcenter=0, vmin=-0.08, vmax=0.12), aspect="auto")
    for i, tier in enumerate(tiers):
        for j, band in enumerate(bands):
            value = returns.loc[tier, band]
            if pd.isna(value):
                continue
            ax.text(j, i, f"{value:+.1%}\nn={int(counts.loc[tier, band]):,}",
                    ha="center", va="center", fontsize=8.5,
                    color="white" if value > 0.10 or value < -0.07 else INK)
    ax.set_xticks(range(len(bands)), bands)
    ax.set_yticks(range(len(tiers)), tiers)
    ax.set_xlabel("Model risk band (24-month PD)")
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Annual risk-adjusted return: credit tier x model risk band")
    save(fig, "return_by_tier_band",
         f"Blank cells have fewer than {MIN_LOANS} loans")


def return_by_margin():
    """Did loans earn what their APR minus break-even APR promised?"""
    table = load_table("return_by_margin")
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.vlines(x, table["return_low"], table["return_high"], color=BLUE, linewidth=2)
    ax.scatter(x, table["annual_return"], s=70, color=BLUE, zorder=3,
               label="Realized (line = 95% interval)")
    ax.scatter(x, table["expected_return"], s=420, color=ORANGE, marker="_",
               linewidth=2.5, zorder=4, label="Expected by the model")
    for i, value in zip(x, table["annual_return"]):
        ax.annotate(signed_pct(value), (i, value), xytext=(14, 0),
                    textcoords="offset points", va="center", fontsize=9,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set_xticks(x, [f"{band}\nn={loans:,}" for band, loans
                      in zip(table["margin_band"], table["loans"])])
    ax.set_xlabel("APR minus break-even APR (percentage points)")
    ax.set_title("Annual return on 2024 loans by pricing margin")
    ax.grid(axis="x", visible=False)
    ax.margins(x=0.09)
    ax.legend(loc="upper left")
    percent_axis(ax.yaxis)
    save(fig, "return_by_margin")


def ltv_pricing():
    """The APR stays flat as loan-to-value rises, but the break-even APR does not."""
    table = load_table("return_by_tier_ltv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, tier in zip(axes, ["Prime", "Subprime"]):
        rows = table[table["credit_tier"] == tier]
        for column, label, color, offset in [
                ("avg_apr", "APR charged", BLUE, 9),
                ("avg_break_even_apr", "Break-even APR", ORANGE, -15)]:
            ax.plot(rows["ltv_band"], rows[column], color=color, linewidth=2,
                    marker="o", markersize=6, label=label)
            for band, value in zip(rows["ltv_band"], rows[column]):
                ax.annotate(pct(value), (band, value), xytext=(0, offset),
                            textcoords="offset points", ha="center", fontsize=9)
        ax.set_title(f"{tier} loans")
        ax.set_xlabel("Loan-to-value")
        ax.set_ylim(0, 0.21)
        ax.margins(x=0.1)
    axes[0].legend(loc="upper left")
    percent_axis(axes[0].yaxis)
    save(fig, "ltv_pricing")


def cutoff_tradeoff():
    curve = load_table("cutoff_test")
    chosen = load_metrics()["cutoff"]["best_cutoff"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3))
    panels = [("approval_rate", "Approval rate"),
              ("bad_rate", "Default rate of approved"),
              ("profit", "24-month profit")]
    for ax, (column, title) in zip(axes, panels):
        ax.plot(curve["cutoff"], curve[column], color=BLUE, linewidth=2)
        ax.axvline(chosen, color=MUTED, linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("Max PD approved")
        percent_axis(ax.xaxis)
    percent_axis(axes[0].yaxis)
    percent_axis(axes[1].yaxis)
    axes[2].yaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"${v / 1e6:,.1f}M"))
    save(fig, "cutoff_tradeoff", "Vertical line = cutoff chosen on 2022-23 loans")


def stress_chart():
    table = load_table("stress_test")
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(8, 3.4))
    first = ax.bar(x - 0.2, table["base_el_rate"], 0.38, color=BLUE, label="Base case")
    second = ax.bar(x + 0.2, table["stressed_el_rate"], 0.38, color=ORANGE,
                    label="Stress case")
    label_bars(ax, first, table["base_el_rate"])
    label_bars(ax, second, table["stressed_el_rate"])
    ax.set_xticks(x, table["credit_tier"])
    percent_axis(ax.yaxis)
    ax.grid(axis="x", visible=False)
    legend_above(ax)
    ax.set_title("Expected loss rate under stress")
    save(fig, "stress_test")


def redraw_returns():
    """Do the pricing results hold in other simulated portfolios?"""
    draws = load_table("robustness_draws")
    here, redraws = draws.iloc[0], draws.iloc[1:]
    groups = {"priced_return": "Priced above break-even",
              "underpriced_return": "Priced below break-even",
              "other_ltv_return": "Loan-to-value up to 120%",
              "high_ltv_return": "Loan-to-value above 120%"}
    names, rows = list(groups), np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(8, 2.7))
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.scatter(redraws[names].to_numpy(), np.tile(rows, (len(redraws), 1)), s=75,
               color=BLUE, alpha=0.4, edgecolor="white", label="20 new portfolios")
    ax.scatter(here[names], rows, s=70, color=ORANGE, marker="D", edgecolor="white",
               zorder=3, label="This report")
    ax.set_yticks(rows, groups.values())
    ax.set_ylim(len(groups) - 0.4, -0.6)
    ax.set_title("Annual return in this portfolio and in 20 new ones")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2)
    percent_axis(ax.xaxis)
    save(fig, "redraw_returns")


CHARTS = [default_by_tier, risk_heatmaps, segment_defaults, negative_equity,
          vintage_curves, roc_and_precision_recall, calibration_and_capture,
          feature_importance, loss_concentration,
          return_by_tier_and_band, return_by_margin, ltv_pricing,
          cutoff_tradeoff, stress_chart, redraw_returns]


def main():
    config.ensure_dirs()
    set_style()
    for chart in CHARTS:
        chart()
    print(f"  {len(CHARTS)} figures written to outputs/figures/")


if __name__ == "__main__":
    main()
