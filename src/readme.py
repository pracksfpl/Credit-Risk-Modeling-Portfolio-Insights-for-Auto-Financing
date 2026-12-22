"""Keep the results table in README.md in step with the pipeline."""

import re

from src import config
from src.results import in_redraws, join_words, load_results, money, pct, signed_pct
from src.robustness import REDRAWS

START, END = "<!-- results:start -->", "<!-- results:end -->"


def results_block(r):
    rows = ["| Model (tested on 2024 loans) | AUC | KS | Brier |", "|---|---|---|---|"]
    for name, m in r.test["models"].items():
        label = f"**{name}**" if name == r.champion_name else name
        rows.append(f"| {label} | {m['auc']:.3f} | {m['ks']:.3f} | {m['brier']:.4f} |")
    p, pr, a = r.portfolio, r.pricing, r.actions
    drivers = join_words(x.lower() for x in r.importance["label"].head(3))
    low, high = pr["reprice_return_interval"]
    default, loss = r.vehicles["default_rate"], r.vehicles["lgd"]
    bullets = [
        f"- **Strongest predictors:** {drivers}.",
        f"- **Ranking power:** the riskiest 20% of loans hold "
        f"{pct(r.test['top_two_decile_capture'], 0)} of defaults.",
        f"- **Vehicle class:** sedans default at {pct(default['Sedan'])} and SUVs at "
        f"{pct(default['SUV'])}, but the credit tiers of their buyers explain most of "
        f"that gap. The car matters after a default: the lender expects to lose "
        f"{pct(loss['Electric'], 0)} of the balance on a typical electric car and "
        f"{pct(loss['Pickup'], 0)} on a typical pickup.",
        f"- **Pricing:** {pct(pr['reprice_share'], 0)} of 2024 loans carried an APR "
        f"more than a point below the model's break-even rate (with a "
        f"{pct(config.COST_OF_FUNDS)} funding cost). They returned "
        f"{signed_pct(pr['reprice_return'])} a year (95% interval {signed_pct(low)} to "
        f"{signed_pct(high)}), against {signed_pct(pr['priced_return'])} for loans above "
        f"break-even, and lost {money(-a['reprice_profit'])}. That equals "
        f"{pct(-a['reprice_profit'] / a['total_profit'], 0)} of the profit on all 2024 "
        f"loans.",
        f"- **Loan-to-value:** the lender does not charge for it, although the risk rises "
        f"with it. Loans above 120% returned {signed_pct(pr['high_ltv_return'])} a year, "
        f"against {signed_pct(pr['other_ltv_return'])} for all others. In "
        f"{pct(pr['high_ltv_old_debt_share'], 0)} of them the buyer had added debt from an "
        f"old car.",
        f"- **Losses:** subprime tiers are "
        f"{pct(p['subprime_share_of_originations'], 0)} of dollars lent and "
        f"{pct(p['subprime_share_of_expected_loss'], 0)} of expected loss. A repeat of "
        f"the 2006-09 rise in auto delinquency and the 2022 drop in used-car prices "
        f"would lift expected loss from {money(p['stress_base_el'])} to "
        f"{money(p['stress_el'])}.",
        f"- **Early warning:** {pct(r.early['flagged_default_rate'], 0)} of borrowers "
        f"who paid late in the first six months went on to default, against "
        f"{pct(r.early['clean_default_rate'], 0)} of the others. On the 2024 loans "
        f"those defaults cost {money(a['late_payer_loss'])}.",
        f"- **Checks:** in {REDRAWS} new random portfolios the model beat the credit "
        f"score in {in_redraws(r, 'lead_over_score > 0')}, and the badly priced loans "
        f"lost money in {in_redraws(r, 'reprice_return < 0')} "
        f"({signed_pct(r.redraws.loc['reprice_return', 'average'])} a year on average). "
        f"With only what a lender knew in January 2024, those loans still returned "
        f"{signed_pct(r.redraws.loc['known_reprice_return', 'here'])}.",
    ]
    return "\n".join([START, "", *rows, "", *bullets, "", END])


def main():
    path = config.ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(re.escape(START) + ".*?" + re.escape(END), re.S)
    if not pattern.search(text):
        raise ValueError("README.md is missing the results markers")
    block = results_block(load_results())
    path.write_text(pattern.sub(lambda _: block, text), encoding="utf-8",
                    newline="\n")
    print("  README results updated")


if __name__ == "__main__":
    main()
