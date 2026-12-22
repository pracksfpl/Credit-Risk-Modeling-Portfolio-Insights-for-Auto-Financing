"""Keep the results table in README.md in step with the pipeline."""

import re

from src import config
from src.results import (join_words, load_results, losses_in_redraws, money, pct,
                         signed_pct)
from src.robustness import REDRAWS

START, END = "<!-- results:start -->", "<!-- results:end -->"


def results_block(r):
    rows = ["| Model (tested on 2024 loans) | AUC | KS | Brier |", "|---|---|---|---|"]
    for name, m in r.test["models"].items():
        label = f"**{name}**" if name == r.champion_name else name
        rows.append(f"| {label} | {m['auc']:.3f} | {m['ks']:.3f} | {m['brier']:.4f} |")
    p, pr = r.portfolio, r.pricing
    drivers = join_words(x.lower() for x in r.importance["label"].head(3))
    low, high = pr["underpriced_return_interval"]
    lead = r.redraws.loc["lead_over_score"]
    default, loss = r.vehicles["default_rate"], r.vehicles["lgd"]
    bullets = [
        f"- **Strongest predictors:** {drivers}.",
        f"- **Ranking power:** the riskiest 20% of loans hold "
        f"{pct(r.test['top_two_decile_capture'], 0)} of defaults.",
        f"- **Vehicle class:** sedans default at {pct(default['Sedan'])} and SUVs at "
        f"{pct(default['SUV'])}, but the credit tiers of their buyers explain almost all "
        f"of that gap. The car matters after a default: the lender expects to lose "
        f"{pct(loss['Electric'], 0)} of the balance on a typical electric car and "
        f"{pct(loss['Pickup'], 0)} on a typical pickup.",
        f"- **Pricing:** assuming a {pct(config.COST_OF_FUNDS)} funding cost, "
        f"{pct(pr['underpriced_share'], 0)} of 2024 loans were priced below the "
        f"model's break-even APR and returned "
        f"{signed_pct(pr['underpriced_return'])} a year (95% interval "
        f"{signed_pct(low)} to {signed_pct(high)}), against "
        f"{signed_pct(pr['priced_return'])} for the rest. "
        f"{pct(pr['new_share_of_underpriced'], 0)} of them were for new cars.",
        f"- **Loan-to-value:** the APR does not rise with it, although the risk does. "
        f"Loans above 120% returned {signed_pct(pr['high_ltv_return'])} a year, "
        f"against {signed_pct(pr['other_ltv_return'])} for all others.",
        f"- **Concentration:** subprime tiers are "
        f"{pct(p['subprime_share_of_originations'])} of dollars lent and "
        f"{pct(p['subprime_share_of_expected_loss'])} of expected loss.",
        f"- **Stress test:** a repeat of the 2006-09 rise in auto delinquency and the "
        f"2022 drop in used-car prices lifts expected loss from "
        f"{money(p['stress_base_el'])} to {money(p['stress_el'])}.",
        f"- **Early warning:** adding six months of payment history lifts AUC "
        f"from {r.early['origination']['auc']:.3f} to "
        f"{r.early['early']['auc']:.3f} on loans still open.",
        f"- **Luck check:** the underpriced loans also lost money in "
        f"{losses_in_redraws(r)} of {REDRAWS} new random portfolios I simulated. The "
        f"model beat the credit score in all of them, but by less than here "
        f"({lead['average']:.3f} against {lead['here']:.3f} AUC).",
        f"- **Look-ahead check:** with only what a lender knew in January 2024, the "
        f"underpriced loans still returned "
        f"{signed_pct(r.redraws.loc['known_underpriced_return', 'here'])} a year.",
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
