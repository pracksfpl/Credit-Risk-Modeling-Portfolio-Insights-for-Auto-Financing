"""Keep the results table in README.md in step with the pipeline."""

import re

from src import config
from src.results import join_words, load_results, money, pct, signed_pct

START, END = "<!-- results:start -->", "<!-- results:end -->"


def results_block(r):
    rows = ["| Model (tested on 2024 loans) | AUC | KS | Brier |", "|---|---|---|---|"]
    for name, m in r.test["models"].items():
        label = f"**{name}**" if name == r.champion_name else name
        rows.append(f"| {label} | {m['auc']:.3f} | {m['ks']:.3f} | {m['brier']:.4f} |")
    p, pr = r.portfolio, r.pricing
    drivers = join_words(x.lower() for x in r.importance["label"].head(4))
    new = r.tables["pricing_by_condition"].set_index("condition").loc["New"]
    bullets = [
        f"- **Strongest predictors:** {drivers}.",
        f"- **Ranking power:** the riskiest 20% of loans hold "
        f"{pct(r.test['top_two_decile_capture'], 0)} of defaults.",
        f"- **Pricing:** assuming a {pct(config.COST_OF_FUNDS)} funding cost, "
        f"{pct(pr['underpriced_share'], 0)} of 2024 loans were priced below the "
        f"model's break-even APR and returned "
        f"{signed_pct(pr['underpriced_return'])} a year, against "
        f"{signed_pct(pr['priced_return'])} for the rest. "
        f"{pct(new['share_of_underpriced'], 0)} of the underpriced loans were for "
        f"new cars.",
        f"- **Concentration:** subprime tiers are "
        f"{pct(p['subprime_share_of_originations'])} of dollars lent and "
        f"{pct(p['subprime_share_of_expected_loss'])} of expected loss.",
        f"- **Stress test:** expected loss rises from "
        f"{money(p['stress_base_el'])} to {money(p['stress_el'])}.",
        f"- **Early warning:** adding six months of payment history lifts AUC "
        f"from {r.early['origination']['auc']:.3f} to "
        f"{r.early['early']['auc']:.3f} on loans still open.",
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
