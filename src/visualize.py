"""Charts for the report (saved to outputs/figures/)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FuncFormatter, PercentFormatter
from sklearn.metrics import precision_recall_curve, roc_curve

from src import config, finance
from src.utils import load_metrics, load_processed, load_table

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blues", ["#f2f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list(
    "red_blue", ["#c73b3c", "#ec8f8f", "#efefef", "#84b9f3", "#1b64be"])
MODEL_COLORS = {"Logistic Regression": BLUE, "Random Forest": ORANGE,
                "Credit score only": AQUA}

PERCENT = PercentFormatter(1.0, decimals=0)


def set_style():
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"],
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


def save(fig, name):
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / f"{name}.png", metadata={"Software": None})
    plt.close(fig)


def label_bars(ax, bars, values, fmt="{:.1%}", horizontal=False):
    for bar, value in zip(bars, values):
        if horizontal:
            ax.annotate(fmt.format(value),
                        (bar.get_width(), bar.get_y() + bar.get_height() / 2),
                        xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=9)
        else:
            ax.annotate(fmt.format(value),
                        (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center",
                        fontsize=9)


# ---------------------------------------------------------------------------
# Exploratory charts
# ---------------------------------------------------------------------------
def default_by_tier():
    table = load_table("segment_credit_tier")
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = [f"{t}\nn={n:,}" for t, n in zip(table["credit_tier"], table["loans"])]
    bars = ax.bar(labels, table["default_rate"], color=BLUE, width=0.62)
    label_bars(ax, bars, table["default_rate"])
    ax.yaxis.set_major_formatter(PERCENT)
    ax.grid(axis="x", visible=False)
    ax.set_title("24-month default rate by credit tier")
    save(fig, "default_by_tier")


def draw_heatmap(ax, grid, counts, title, xlabel):
    values = grid.set_index("credit_tier")
    sizes = counts.set_index("credit_tier")
    ax.imshow(values.to_numpy(), cmap=SEQUENTIAL, vmin=0, vmax=0.6, aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value, n = values.iat[i, j], sizes.iat[i, j]
            text = f"{value:.0%}" if n >= 30 else f"{value:.0%}*"
            ax.text(j, i, text, ha="center", va="center", fontsize=9,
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
    draw_heatmap(axes[0], load_table("heatmap_pti"), load_table("heatmap_pti_counts"),
                 "Default rate: tier x payment-to-income", "Payment-to-income")
    draw_heatmap(axes[1], load_table("heatmap_ltv"), load_table("heatmap_ltv_counts"),
                 "Default rate: tier x loan-to-value", "Loan-to-value at origination")
    fig.text(0.99, 0.01, "* fewer than 30 loans", ha="right", fontsize=8,
             color=MUTED)
    save(fig, "risk_heatmaps")


def segment_defaults():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    panels = [("segment_borrower_segment", "borrower_segment", "By borrower segment"),
              ("segment_vehicle_class", "vehicle_class", "By vehicle class")]
    overall = load_metrics()["portfolio"]["default_rate"]
    for ax, (name, column, title) in zip(axes, panels):
        table = load_table(name).sort_values("default_rate")
        bars = ax.barh(table[column], table["default_rate"], color=BLUE, height=0.62)
        label_bars(ax, bars, table["default_rate"], horizontal=True)
        ax.axvline(overall, color=MUTED, linewidth=1)
        ax.xaxis.set_major_formatter(PERCENT)
        ax.set_xlim(0, table["default_rate"].max() * 1.2)
        ax.grid(axis="y", visible=False)
        ax.set_title(title)
    fig.text(0.99, 0.01, "Vertical line = portfolio average", ha="right",
             fontsize=8, color=MUTED)
    save(fig, "segment_defaults")


def negative_equity():
    """A typical $32k, 72-month loan against three vehicle depreciation paths."""
    months = np.arange(0, 73)
    price, down = 32_000, 0.05
    amount = price * (1.08 - down)
    balance = finance.remaining_balance(amount, 0.09, 72, months)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(months, balance, color=INK, linewidth=2, label="Loan balance")
    for vclass, color in [("Pickup", BLUE), ("SUV", AQUA), ("Electric", ORANGE)]:
        value = finance.projected_value(
            np.full(len(months), price), np.full(len(months), vclass),
            np.zeros(len(months)), months)
        under = int((balance[1:] > value[1:]).sum())
        ax.plot(months, value, color=color, linewidth=2,
                label=f"{vclass} value ({under} months underwater)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
    ax.set_xlabel("Months since purchase")
    ax.set_xlim(0, 72)
    ax.set_ylim(0, None)
    ax.legend()
    ax.set_title("Negative equity: 72-month loan, 5% down, new vehicle")
    save(fig, "negative_equity")


def vintage_curves():
    table = load_table("vintage_curves")
    fig, ax = plt.subplots(figsize=(8, 4))
    for (vintage, group), color in zip(table.groupby("vintage"), [BLUE, ORANGE, AQUA]):
        ax.plot(group["month_on_book"], group["cum_default_rate"], color=color,
                linewidth=2, label=f"{vintage} originations")
    ax.yaxis.set_major_formatter(PERCENT)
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
    y = predictions["default"]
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
        ax.xaxis.set_major_formatter(PERCENT)
        ax.yaxis.set_major_formatter(PERCENT)
        ax.legend(fontsize=8)
    save(fig, "roc_pr_curves")


def calibration():
    predictions = load_processed("test_predictions")
    fig, ax = plt.subplots(figsize=(6, 4.6))
    top = 0
    for name in ["Logistic Regression", "Random Forest"]:
        bins = pd.qcut(predictions[name], 10, labels=False, duplicates="drop")
        grouped = predictions.groupby(bins)[[name, "default"]].mean()
        ax.plot(grouped[name], grouped["default"], marker="o", markersize=6,
                linewidth=2, color=MODEL_COLORS[name], label=name)
        top = max(top, grouped.to_numpy().max())
    top *= 1.1
    ax.plot([0, top], [0, top], color=AXIS, linewidth=1, label="Perfect calibration")
    ax.set(xlim=(0, top), ylim=(0, top), xlabel="Average predicted PD",
           ylabel="Actual default rate", title="Calibration by decile (test)")
    ax.xaxis.set_major_formatter(PERCENT)
    ax.yaxis.set_major_formatter(PERCENT)
    ax.legend()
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
        ax.set_title(names[key])
        ax.set_xlabel("Drop in test AUC when shuffled")
        ax.grid(axis="y", visible=False)
    save(fig, "feature_importance")


def odds_ratio_plot():
    table = load_table("odds_ratios")
    table = table[table["p_value"] < 0.10].sort_values("odds_ratio")
    labels = (table["term"]
              .str.replace("employment_type_", "Employment: ", regex=False)
              .str.replace("home_ownership_", "Home: ", regex=False)
              .str.replace("vehicle_class_", "Vehicle: ", regex=False))
    pretty = {"pti_ratio": "Payment-to-income", "dti_ratio": "Debt-to-income",
              "log_income": "Income (log)", "credit_score": "Credit score",
              "months_underwater": "Months underwater", "ltv": "Loan-to-value",
              "employment_length_years": "Years at job",
              "num_delinquencies_2y": "Recent delinquencies",
              "recent_inquiries": "Recent inquiries"}
    labels = labels.replace(pretty)
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(table) + 1.4))
    positions = np.arange(len(table))
    ax.hlines(positions, table["ci_low"], table["ci_high"], color=BLUE, linewidth=2)
    ax.plot(table["odds_ratio"], positions, "o", color=BLUE, markersize=7)
    ax.axvline(1, color=INK, linewidth=1)
    ax.set_xscale("log")
    ticks = [0.5, 0.75, 1, 1.5, 2, 2.5]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_yticks(positions, labels)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Odds ratio (95% CI), log scale.  Right of 1 = higher default odds")
    ax.set_title("Logistic regression effects (p < 0.10)")
    save(fig, "odds_ratios")


def decile_chart():
    table = load_table("deciles")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    deciles = table["decile"].astype(str)
    bars = axes[0].bar(deciles, table["default_rate"], color=BLUE, width=0.7)
    label_bars(axes[0], bars[:3], table["default_rate"][:3])
    axes[0].set(title="Default rate by risk decile", xlabel="Decile (1 = riskiest)")
    axes[0].grid(axis="x", visible=False)
    share = np.arange(0, 11) / 10
    captured = np.concatenate([[0], table["cum_defaults_captured"]])
    axes[1].plot(share, captured, color=BLUE, linewidth=2, marker="o", markersize=5)
    axes[1].plot([0, 1], [0, 1], color=AXIS, linewidth=1)
    axes[1].set(title="Share of defaults captured",
                xlabel="Share of loans reviewed, riskiest first")
    axes[1].xaxis.set_major_formatter(PERCENT)
    for ax in axes:
        ax.yaxis.set_major_formatter(PERCENT)
    save(fig, "deciles")


# ---------------------------------------------------------------------------
# Portfolio charts
# ---------------------------------------------------------------------------
def loss_concentration():
    table = load_table("segment_credit_tier")
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(8, 4))
    first = ax.bar(x - 0.2, table["share_of_originations"], 0.38, color=BLUE,
                   label="Share of dollars lent")
    second = ax.bar(x + 0.2, table["share_of_expected_loss"], 0.38, color=ORANGE,
                    label="Share of expected loss")
    label_bars(ax, first, table["share_of_originations"], "{:.0%}")
    label_bars(ax, second, table["share_of_expected_loss"], "{:.0%}")
    ax.set_xticks(x, table["credit_tier"])
    ax.yaxis.set_major_formatter(PERCENT)
    ax.grid(axis="x", visible=False)
    ax.legend()
    ax.set_title("Where the expected loss sits")
    save(fig, "loss_concentration")


def return_by_tier_and_band():
    table = load_table("tier_by_risk_band")
    table = table[table["loans"] >= 30]
    tiers = [t for t in config.CREDIT_TIERS if t in set(table["credit_tier"])
             and t != "No Score"]
    bands = sorted(table["risk_band"].unique())
    returns = table.pivot(index="credit_tier", columns="risk_band",
                          values="annual_return").reindex(index=tiers, columns=bands)
    counts = table.pivot(index="credit_tier", columns="risk_band",
                         values="loans").reindex(index=tiers, columns=bands)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.imshow(np.ma.masked_invalid(returns.to_numpy(dtype=float)), cmap=DIVERGING,
              norm=TwoSlopeNorm(vcenter=0, vmin=-0.08, vmax=0.12), aspect="auto")
    for i, tier in enumerate(tiers):
        for j, band in enumerate(bands):
            value = returns.loc[tier, band]
            if pd.isna(value):
                continue
            ax.text(j, i, f"{value:+.1%}\nn={int(counts.loc[tier, band]):,}",
                    ha="center", va="center", fontsize=8.5,
                    color="white" if value > 0.07 or value < -0.05 else INK)
    ax.set_xticks(range(len(bands)), bands)
    ax.set_yticks(range(len(tiers)), tiers)
    ax.set_xlabel("Model risk band (24-month PD)")
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Annual risk-adjusted return: credit tier x model risk band")
    fig.text(0.99, 0.01, "Cells with fewer than 30 loans are blank", ha="right",
             fontsize=8, color=MUTED)
    save(fig, "return_by_tier_band")


def cutoff_tradeoff():
    curve = load_table("cutoff_test")
    chosen = load_metrics()["cutoff"]["best_cutoff"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3))
    panels = [("approval_rate", "Approval rate"), ("bad_rate", "Default rate of approved"),
              ("profit", "24-month profit")]
    for ax, (column, title) in zip(axes, panels):
        ax.plot(curve["cutoff"], curve[column], color=BLUE, linewidth=2)
        ax.axvline(chosen, color=MUTED, linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("Max PD approved")
        ax.xaxis.set_major_formatter(PERCENT)
    axes[0].yaxis.set_major_formatter(PERCENT)
    axes[1].yaxis.set_major_formatter(PERCENT)
    axes[2].yaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"${v / 1e6:,.1f}M"))
    fig.text(0.99, 0.01, "Vertical line = cutoff chosen on 2022-23 loans",
             ha="right", fontsize=8, color=MUTED)
    save(fig, "cutoff_tradeoff")


def stress_chart():
    table = load_table("stress_test")
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(8, 4))
    first = ax.bar(x - 0.2, table["base_el_rate"], 0.38, color=BLUE, label="Base case")
    second = ax.bar(x + 0.2, table["stressed_el_rate"], 0.38, color=ORANGE,
                    label="Stress case")
    label_bars(ax, first, table["base_el_rate"])
    label_bars(ax, second, table["stressed_el_rate"])
    ax.set_xticks(x, table["credit_tier"])
    ax.yaxis.set_major_formatter(PERCENT)
    ax.grid(axis="x", visible=False)
    ax.legend()
    ax.set_title("Expected loss rate under stress")
    save(fig, "stress_test")


CHARTS = [default_by_tier, risk_heatmaps, segment_defaults, negative_equity,
          vintage_curves, roc_and_precision_recall, calibration,
          feature_importance, odds_ratio_plot, decile_chart, loss_concentration,
          return_by_tier_and_band, cutoff_tradeoff, stress_chart]


def main():
    config.ensure_dirs()
    set_style()
    for chart in CHARTS:
        chart()
    print(f"  {len(CHARTS)} figures written to outputs/figures/")


if __name__ == "__main__":
    main()
