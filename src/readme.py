"""Keep the results table in README.md in step with the pipeline."""

import re

from src import config
from src.results import in_redraws, join_words, load_results, money, pct, signed_pct
from src.robustness import REDRAWS
from src.utils import write_text

START, END = "<!-- results:start -->", "<!-- results:end -->"


def results_block(r):
    rows = ["| Model (tested on 2024 loans) | AUC | KS | Brier |", "|---|---|---|---|"]
    for name, m in r.test["models"].items():
        label = f"**{name}**" if name == r.champion_name else name
        rows.append(f"| {label} | {m['auc']:.3f} | {m['ks']:.3f} | {m['brier']:.4f} |")
    p, pr = r.portfolio, r.pricing
    default, loss = r.vehicles["default_rate"], r.vehicles["lgd"]
    average = r.redraws["average"]
    drivers = join_words(x.lower() for x in r.importance["label"].head(3))
    low, high = pr["reprice_return_interval"]
    bullets = [
        f"- **Strongest predictors:** {drivers}. The riskiest 20% of loans hold "
        f"{pct(r.test['top_two_decile_capture'], 0)} of defaults.",
        f"- **Vehicle class:** compacts and sedans default at {pct(default['Compact'])} "
        f"and {pct(default['Sedan'])}, SUVs at {pct(default['SUV'])}, mostly because "
        f"buyers with weaker credit choose them. The car matters after a default: the "
        f"lender expects to lose {pct(loss['Electric'], 0)} of the balance on a typical "
        f"electric car and {pct(loss['Pickup'], 0)} on a typical pickup.",
        f"- **Pricing:** {pct(pr['reprice_share'], 0)} of 2024 loans carried an APR more "
        f"than a point below the model's break-even rate (with a "
        f"{pct(config.COST_OF_FUNDS)} funding cost). They returned "
        f"{signed_pct(pr['reprice_return'])} a year (95% interval {signed_pct(low)} to "
        f"{signed_pct(high)}), against {signed_pct(pr['priced_return'])} for loans above "
        f"break-even.",
        f"- **Loan-to-value:** the lender does not charge for it, although the risk rises "
        f"with it. Loans above 120% returned {signed_pct(pr['high_ltv_return'])} a year, "
        f"against {signed_pct(pr['other_ltv_return'])} for all others.",
        f"- **Losses:** subprime tiers are "
        f"{pct(p['subprime_share_of_originations'], 0)} of dollars lent and "
        f"{pct(p['subprime_share_of_expected_loss'], 0)} of expected loss. A repeat of "
        f"the 2006-09 rise in auto delinquency and the 2022 drop in used-car prices "
        f"would lift expected loss from {money(p['stress_base_el'])} to "
        f"{money(p['stress_el'])}.",
        f"- **Early warning:** {pct(r.early['flagged_default_rate'], 0)} of borrowers "
        f"who paid late in the first six months went on to default, against "
        f"{pct(r.early['clean_default_rate'], 0)} of the others.",
        f"- **Used-car prices:** they fell {pct(-r.price_change[2022], 0)} in the two "
        f"years after the average 2022 loan (Bureau of Labor Statistics). So a model "
        f"trained on 2022-2023 loans predicts {pct(average['loss_ratio'] - 1, 0)} too much "
        f"loss on 2024 loans on average. With steady prices the error is "
        f"{pct(abs(r.steady['loss_ratio'] - 1), 0)}.",
        f"- **Is it luck?** I repeated the analysis on {REDRAWS} new random portfolios. "
        f"The model beat the credit score in {in_redraws(r, 'lead_over_score > 0')}, and "
        f"the badly priced loans lost money in {in_redraws(r, 'reprice_return < 0')} "
        f"({signed_pct(average['reprice_return'])} a year on average).",
    ]
    return "\n".join([START, "", *rows, "", *bullets, "", END])


def main():
    path = config.ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(re.escape(START) + ".*?" + re.escape(END), re.S)
    if not pattern.search(text):
        raise ValueError("README.md is missing the results markers")
    block = results_block(load_results())
    write_text(path, pattern.sub(lambda _: block, text))
    print("  README results updated")


if __name__ == "__main__":
    main()
