"""Write the technical report (reports/technical_report.md and .pdf).

The text lives here as a template; every figure and number is filled in from
the pipeline outputs, so rerunning the pipeline keeps the report accurate.
"""

from src import config
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.markdown_pdf import markdown_to_pdf
from src.results import (count, gap_is_meaningful, load_results, money, pct,
                         signed_pct)

FIG = "../outputs/figures"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def figure(name, caption):
    return f"![{caption}]({FIG}/{name}.png)"


def summary_section(r):
    p, pr, c = r.portfolio, r.pricing, r.champion
    drivers = ", ".join(label.lower() for label in r.importance["label"].head(4))
    return f"""## Summary

This project builds a model that estimates the chance an auto loan defaults
(90+ days past due) within 24 months, and uses those probabilities to look at
where a lender's portfolio is taking more risk than it is paid for. The data
is **simulated**: {count(p['loans'])} loans worth {money(p['originations'])},
originated 2022-2024.

**Main findings**

- The {r.champion_name.lower()} model reaches an AUC of **{c['auc']:.3f}** on
  2024 loans it never saw, compared with {r.benchmark['auc']:.3f} using the
  credit score alone.
- The riskiest 20% of test loans (by model score) contain
  **{pct(r.test['top_two_decile_capture'], 0)}** of all defaults.
- The strongest predictors are {drivers}.
- **{pct(pr['underpriced_share'], 0)}** of 2024 loans carried an APR below the
  model's break-even rate. Those loans returned
  {signed_pct(pr['underpriced_return'])} a year, against
  {signed_pct(pr['priced_return'])} for the rest.
- Subprime and deep subprime are {pct(p['subprime_share_of_originations'])} of
  dollars lent but {pct(p['subprime_share_of_expected_loss'])} of expected loss.
- In a recession-style stress test, expected loss rises
  {pct(p['stress_increase'], 0)}.

**What I would recommend**

- Add a model-based break-even APR check to pricing, not just a credit-tier
  rate sheet.
- Tighten loan-to-value limits for subprime borrowers.
- Contact any borrower who pays late in the first six months.
"""


def data_section(r):
    p = r.portfolio
    tables = [
        ("borrowers", count(p["loans"]),
         "income, employment, credit score and history, existing debt"),
        ("vehicles", count(p["loans"]), "class, new/used, age, mileage, value"),
        ("loans", count(p["loans"]),
         "amount, term, APR, payment, origination date, channel"),
        ("payments", "one per loan per month",
         "amount paid, days past due, balance, payoff"),
        ("recoveries", count(p["defaults"]),
         "balance at default, auction proceeds, fees"),
    ]
    rates = r.tables["roll_rates"].set_index("from")
    return f"""## 1. Business question

An auto lender has to decide whom to approve and what APR to charge. I set out
to answer three questions:

1. Which loans are likely to default in their first 24 months?
2. What borrower and vehicle characteristics drive that risk?
3. Is the portfolio priced well enough to cover the risk it is taking?

## 2. Data

Real loan-level data with payment histories is not public, so I generated a
synthetic portfolio (`src/generate_data.py`, random seed {config.RANDOM_SEED}).

{table(["Table", "Rows", "Contents"], tables)}

**Portfolio at a glance:** average loan {money(p['avg_loan'])}, average credit
score {p['avg_credit_score']:.0f}, average APR {pct(p['avg_apr'])}, 24-month
default rate {pct(p['default_rate'], 2)}.

**How the simulation works**

- Credit scores are left-skewed (most borrowers are prime) and correlated with
  income and length of credit history.
- APRs follow credit tier and new/used, loosely based on published US averages,
  with some 0% promotional loans on new cars.
- Lenders cap the payment at 20% of gross monthly income.
- Each month a loan can stay current, roll to 30, 60 or 90+ days past due, cure,
  or pay off early. Job-loss style income shocks and negative equity push loans
  toward default, plus random noise that no model can see.
- 2022 used-car buyers paid inflated prices that deflate afterwards.
- Some application fields are missing, as they would be in real data.

Before modeling, `src/validate.py` checks keys, value ranges, the loan payment
formula, gaps in payment histories and that every default has a recovery record.

**Monthly roll rates** (where a loan goes the next month):

{table(["From", "Current", "30 DPD", "60 DPD", "90+", "Paid off"],
       [[name] + [pct(v) for v in row] for name, row in rates.iterrows()])}

Once a loan is 60 days late, it is more likely to default than to recover
fully, so the time to act is at 30 days.

> Because the data is simulated, the model is partly recovering relationships I
> built in. The results show that the method works end to end; they are not
> evidence about any real lender or vehicle market.
"""


def feature_section(r):
    features = [
        ("Payment-to-income (PTI)", "monthly payment / gross monthly income",
         "affordability of this loan"),
        ("Debt-to-income (DTI)", "(other debt + payment) / monthly income",
         "total monthly burden"),
        ("Loan-to-value (LTV)", "loan amount / vehicle value",
         "collateral cushion"),
        ("Depreciation rate", "expected % value lost in the next year",
         "how fast the collateral shrinks"),
        ("Months underwater", "months where scheduled balance > projected value",
         "negative-equity exposure"),
        ("Log income", "log(annual income)", "tames the long right tail"),
    ]
    return f"""## 3. Feature engineering

{table(["Feature", "Definition", "Why it matters"], features)}

The depreciation features come from a simple residual value guide by vehicle
class (`src/config.py`) combined with each loan's amortization schedule.

The final models use {len(NUMERIC_FEATURES)} numeric and
{len(CATEGORICAL_FEATURES)} categorical features. I left some out on purpose:

- **Age**, because it is protected under the Equal Credit Opportunity Act.
- **APR**, because the lender sets it from its own view of risk, so using it to
  predict risk would be circular.
- **Down payment %, loan amount and projected LTV at month 24**, because they
  duplicated other features (correlation or variance inflation problems). The
  largest variance inflation factor left is {r.tables['vif']['vif'].max():.1f}.
"""


def exploration_section(r):
    pti, ltv = r.heat_pti, r.heat_ltv
    under = r.tables["underwater_by_class"].set_index("vehicle_class")
    worst = under["avg_months_underwater"].idxmax()
    best = under["avg_months_underwater"].idxmin()
    vintage = r.tables["segment_vintage"].set_index("vintage")["default_rate"]
    return f"""## 4. Exploring the data

{figure("default_by_tier", "Figure 1. Default rate rises steeply as credit tier falls.")}

Credit tier separates risk well, but there is a lot of variation inside each
tier. Among prime borrowers, the default rate is
{pct(pti.loc['Prime', 'under 8%'])} when the payment is under 8% of income and
{pct(pti.loc['Prime', '16%+'])} when it is 16% or more. For subprime borrowers,
a loan-to-value of 110% or more goes with a
{pct(ltv.loc['Subprime', '110%+'])} default rate, compared with
{pct(ltv.loc['Subprime', 'under 80%'])} under 80%.

{figure("risk_heatmaps", "Figure 2. Affordability and collateral matter within each tier.")}

{figure("segment_defaults", "Figure 3. Default rate by borrower segment and vehicle class.")}

**Negative equity.** A car loses value faster than an ordinary loan pays down.
On average, {worst.lower()} loans are projected to be underwater for
{under.loc[worst, 'avg_months_underwater']:.0f} months, against
{under.loc[best, 'avg_months_underwater']:.0f} months for {best.lower()} loans.

{figure("negative_equity", "Figure 4. The same loan is underwater far longer on a fast-depreciating car.")}

**Vintages.** The 2022, 2023 and 2024 vintages defaulted at
{pct(vintage.loc[2022])}, {pct(vintage.loc[2023])} and {pct(vintage.loc[2024])}.

{figure("vintage_curves", "Figure 5. Cumulative default by months on book.")}
"""


def method_section(r):
    t = r.training
    cv = r.tables["cv_results"]
    rows = [[row.stage.replace("early", "early warning"), row.model,
             f"{row.cv_auc:.3f}", f"{row.cv_log_loss:.4f}"]
            for row in cv.itertuples()]
    return f"""## 5. Modeling approach

**Out-of-time split.** I trained on 2022-2023 originations
({count(t['train_loans'])} loans, {pct(t['train_default_rate'])} default) and
tested on 2024 originations ({count(t['test_loans'])} loans,
{pct(t['test_default_rate'])} default). A random split would mix future loans
into training; this mirrors how a lender would actually use the model.

**Preprocessing** happens inside a scikit-learn pipeline, so nothing leaks from
the validation folds: median imputation with a "was missing" flag, standard
scaling, and one-hot encoding.

**Models.** Logistic regression (the industry standard for scorecards) and a
random forest (to pick up non-linear effects and interactions), each tuned with
5-fold cross-validation on log loss. Log loss rewards accurate probabilities,
which matters because the probabilities feed the dollar calculations later. I
did not rebalance the classes for the same reason.

{table(["Stage", "Model", "CV AUC", "CV log loss"], rows)}

The champion ({r.champion_name.lower()}) was chosen on cross-validation log
loss, before looking at the test set.
"""


def results_section(r):
    test, c, cut = r.test, r.champion, r.cutoff
    rows = []
    for name, m in test["models"].items():
        rows.append([name, f"{m['auc']:.3f}",
                     f"{m['auc_ci_low']:.3f}-{m['auc_ci_high']:.3f}",
                     f"{m['ks']:.3f}", f"{m['pr_auc']:.3f}", f"{m['brier']:.4f}"])
    low, high = test["champion_vs"][r.other_name]
    if gap_is_meaningful(r, r.other_name):
        versus_other = (f"The gap to the {r.other_name.lower()} is larger than "
                        "the bootstrap margin of error.")
    else:
        versus_other = (
            f"The 95% interval for its AUC minus the {r.other_name.lower()}'s is "
            f"{low:+.3f} to {high:+.3f}, which includes zero, so the two are "
            "effectively tied. A tie favors the model that is easier to explain "
            "to a credit committee or a regulator.")
    low, high = test["champion_vs"]["Credit score only"]
    bias = c["mean_predicted"] - c["actual_rate"]
    direction = "above" if bias > 0 else "below"
    matrix = [["Actually defaulted", count(cut["true_positives"]),
               count(cut["false_negatives"])],
              ["Actually repaid", count(cut["false_positives"]),
               count(cut["true_negatives"])]]
    return f"""## 6. Results on 2024 loans

{table(["Model", "AUC", "95% CI", "KS", "PR-AUC", "Brier"], rows)}

{versus_other} Compared with the credit score alone, the champion's AUC is
higher by {low:.3f} to {high:.3f} (95% bootstrap interval).

{figure("roc_pr_curves", "Figure 6. ROC and precision-recall curves on the test vintage.")}

Precision looks low because only {pct(c['actual_rate'])} of loans default:
even a good model flags many borrowers who end up paying.

**Calibration.** The average predicted probability is
{pct(c['mean_predicted'])} against an actual rate of {pct(c['actual_rate'])},
{abs(bias) * 100:.1f} points {direction}. The 2024 vintage performed better than
the training years, so the model should be recalibrated as new data arrives.
The score distribution itself barely moved (population stability index
{test['psi']:.3f}; under 0.10 is considered stable).

{figure("calibration", "Figure 7. Predicted versus actual default rate by decile.")}

**Ranking power.** The riskiest 10% of loans default at
{pct(test['top_decile_rate'])} and contain
{pct(test['top_decile_capture'], 0)} of all defaults. The safest half default at
{pct(test['bottom_half_rate'])}.

{figure("deciles", "Figure 8. Default rate by decile and cumulative capture.")}

**As a yes/no flag.** Flagging loans with a predicted probability of at least
{pct(cut['flag_cutoff'])} (the KS-optimal point on training data) marks
{pct(cut['flag_rate'], 0)} of loans, catches {pct(cut['recall'], 0)} of
defaults, and is right {pct(cut['precision'], 0)} of the time.

{table(["", "Flagged", "Not flagged"], matrix)}
"""


def predictor_section(r):
    odds = r.tables["odds_ratios"]
    keep = odds[odds["p_value"] < 0.05]
    names = {
        "pti_ratio": "Payment-to-income", "dti_ratio": "Debt-to-income",
        "credit_score": "Credit score", "months_underwater": "Months underwater",
        "employment_length_years": "Years at job",
        "employment_type_Gig/Contract": "Gig/contract work (vs. salaried)",
        "employment_type_Hourly": "Hourly work (vs. salaried)",
    }
    rows = [[names.get(row.term, row.term), f"{row.odds_ratio:.2f}",
             f"{row.ci_low:.2f}-{row.ci_high:.2f}", f"{row.p_value:.2g}"]
            for row in keep.itertuples()]
    score = odds.set_index("term").loc["credit_score", "odds_ratio"]
    return f"""## 7. What predicts default

Permutation importance measures how much test AUC drops when one feature is
shuffled. Both models agree on the top of the list.

{figure("feature_importance", "Figure 9. Permutation importance, top ten features.")}

For direction and size I refit an unpenalized logistic regression with
statsmodels. Numeric features are standardized, so each odds ratio is the effect
of a one standard deviation increase, holding the others fixed. Statistically
significant effects (p < 0.05):

{table(["Feature", "Odds ratio", "95% CI", "p-value"], rows)}

{figure("odds_ratios", "Figure 10. Odds ratios with 95% confidence intervals.")}

A one standard deviation higher credit score multiplies the odds of default by
{score:.2f}. Affordability (PTI and DTI) comes next, then job type and negative
equity. Vehicle class and new/used add little once LTV and months underwater are
in the model.
"""


def portfolio_section(r):
    p, pr, cut = r.portfolio, r.pricing, r.cutoff
    tiers = r.tiers
    lgd_rows = [[name, pct(value)] for name, value in r.lgd.items()]
    error = p["test_predicted_loss"] / p["test_actual_loss"] - 1
    over = "over" if error > 0 else "under"
    pricing_rows = [[row.group, count(row.loans), pct(row.avg_apr),
                     pct(row.default_rate), signed_pct(row.annual_return),
                     money(row.profit)]
                    for row in r.tables["pricing_test"].itertuples()]
    tier_rows = [[name, count(row.loans), pct(row.default_rate),
                  pct(row.avg_apr), pct(row.el_rate, 2),
                  signed_pct(row.annual_return)]
                 for name, row in tiers.iterrows()]
    bands = r.tables["tier_by_risk_band"]
    prime = bands[(bands["credit_tier"] == "Prime") & (bands["loans"] >= 30)]
    prime = prime.sort_values("risk_band")
    first, last = prime.iloc[0], prime.iloc[-1]
    stress = r.tables["stress_test"].set_index("credit_tier")
    extra = cut["test_profit"] - cut["test_profit_approve_all"]
    change = "adds" if extra >= 0 else "costs"
    return f"""## 8. Portfolio insights

### Expected loss

Expected loss = PD x LGD x EAD, where PD is the model's probability, LGD (loss
given default) is the share of the balance not recovered after auction and fees,
and EAD (exposure at default) is the typical balance when default happens. LGD
and EAD are estimated from training-vintage defaults only.

{table(["Vehicle class", "LGD"], lgd_rows)}

Across the portfolio expected loss is {money(p['expected_loss'])}
({pct(p['el_rate'], 2)} of dollars lent). As a back-test, the method predicted
{money(p['test_predicted_loss'])} of losses for the 2024 vintage and
{money(p['test_actual_loss'])} actually occurred
({pct(abs(error), 0)} {over}).

### Where the risk and the profit are

Return here is realized 24-month profit (interest collected minus funding at
{pct(config.COST_OF_FUNDS)}, servicing, fees and losses) per year of average
balance.

{table(["Credit tier", "Loans", "Default rate", "Avg APR", "EL rate",
        "Annual return"], tier_rows)}

{figure("loss_concentration", "Figure 11. Share of dollars lent versus share of expected loss.")}

Subprime lending is profitable here because its high APRs more than cover its
losses. Super prime barely breaks even: low APRs (including 0% promotions)
leave almost no margin over the cost of funds.

Tier alone hides risk. Within prime, loans in model band {first['risk_band']}
returned {signed_pct(first['annual_return'])} a year, while band
{last['risk_band']} returned {signed_pct(last['annual_return'])}, although both
were priced as "prime".

{figure("return_by_tier_band", "Figure 12. Risk-adjusted return by credit tier and model risk band.")}

### Is each loan priced for its risk?

For every loan I solved for the APR at which expected profit is zero:

```
break-even APR = funding + servicing + (expected loss + origination cost) / expected balance-years
```

On the 2024 vintage, which played no part in building the model:

{table(["Group", "Loans", "Avg APR", "Default rate", "Annual return",
        "24-month profit"], pricing_rows)}

{count(pr['promo_loans'])} of the underpriced loans are 0% promotions, which are
normally subsidized by the carmaker. Setting those aside, the remaining
{count(pr['non_promo_loans'])} underpriced loans still defaulted at
{pct(pr['non_promo_default_rate'])} and returned
{signed_pct(pr['non_promo_return'])} a year.

### Should the lender simply decline risky loans?

{figure("cutoff_tradeoff", "Figure 13. Approval rate, default rate and profit by maximum PD approved.")}

I picked the profit-maximizing cutoff on 2022-2023 loans (approve if PD is at
most {pct(cut['best_cutoff'], 0)}) and applied it to 2024. It approves
{pct(cut['test_approval_rate'])} of loans and {change} only
{money(abs(extra))} of profit compared with approving all of them. Profit is
almost flat at high cutoffs, so a blunt decline rule is not the main lever:
**pricing is**. One caveat: every loan in this data was approved by the
original lender, so I cannot say how declined applicants would have performed
(reject inference).

### Stress test

I raised every loan's odds of default by
{pct(config.STRESS_ODDS_MULTIPLIER - 1, 0)} (a recession) and cut auction
proceeds by {pct(config.STRESS_PRICE_SHOCK, 0)} (a used-car price drop).
Expected loss rises from {money(p['stress_base_el'])} to
{money(p['stress_el'])} (+{pct(p['stress_increase'], 0)}). The subprime expected
loss rate goes from {pct(stress.loc['Subprime', 'base_el_rate'])} to
{pct(stress.loc['Subprime', 'stressed_el_rate'])}.

{figure("stress_test", "Figure 14. Expected loss rate by tier, base versus stress.")}
"""


def early_section(r):
    e = r.early
    top = ", ".join(label.lower() for label in
                    r.tables["importance_early"]["label"].head(3))
    return f"""## 9. Early-warning model

After a loan is on the books, payment behavior adds information. This second
model adds three features from months 1-6 (number of late months, worst
delinquency and share of payments made) and predicts default in months 7-24.
It only uses loans still open after month 6, so no outcome leaks into the
features.

On the {count(e['loans'])} still-open 2024 loans, AUC improves from
{e['origination']['auc']:.3f} with the origination score to
{e['early']['auc']:.3f}. The most important features are {top}.

A rule a collections team could use today: {pct(e['flagged_share'])} of loans
had at least one late payment in the first six months. They went on to default
at {pct(e['flagged_default_rate'], 0)}, versus
{pct(e['clean_default_rate'])} for loans with no late payments, and they account
for {pct(e['flagged_capture'], 0)} of later defaults.
"""


def closing_section(r):
    p, ltv = r.portfolio, r.heat_ltv
    return f"""## 10. Power BI dashboard

`dashboard/AutoLoanRisk.pbip` has three pages, each with vintage, condition and
vehicle class filters:

- **Portfolio Overview** - headline figures and default rate by credit tier,
  borrower segment and vehicle class.
- **Risk Drivers** - default rate by tier against payment-to-income and
  loan-to-value bands, and predicted versus actual by risk band.
- **Loss and Pricing** - return by tier and risk band, share of expected loss,
  and a pricing table by tier.

## 11. Recommendations

1. **Price on risk within tiers.** Flag applications whose APR is below the
   break-even APR and either reprice them or require more money down.
2. **Cap loan-to-value for weaker credit.** Deep subprime loans at 110%+ LTV
   defaulted at {pct(ltv.loc['Deep Subprime', '110%+'])} and subprime at
   {pct(ltv.loc['Subprime', '110%+'])}.
3. **Watch payment size.** Treat PTI of 16% or more as a manual review trigger,
   even for prime borrowers.
4. **Act on early delinquency.** Call borrowers at the first late payment in
   months 1-6, before loans reach 60 days.
5. **Plan for stress.** Hold loss reserves that can absorb a
   {pct(p['stress_increase'], 0)} rise in expected loss.
6. **Monitor the model.** Track the population stability index and calibration
   for each new vintage and refit yearly.

## 12. Limitations and next steps

- The data is simulated. Effects such as the size of the gig-work penalty come
  from my assumptions, not from evidence.
- The 24-month window misses later defaults, especially on 72-84 month loans.
- No macroeconomic variables (unemployment, rates) are in the model.
- LGD and EAD are simple averages; a real lender would model them.
- A production model would need fair-lending testing across protected groups,
  not just dropping age.
- Next steps: try gradient boosting, add a survival model for timing of default,
  and test on a public dataset.

## Appendix: reproducing this work

Column definitions are in `docs/data_dictionary.md`. To rebuild every table,
figure, the dashboard, this report and the slides:

```
pip install -r requirements.txt
python run_pipeline.py
```
"""


def build_markdown(r):
    title = ["# Credit Risk Modeling and Portfolio Insights for Auto Financing", "",
             "*Predicting 24-month default on a simulated auto-loan portfolio*", ""]
    if r.author:
        title += [f"**{r.author}**", ""]
    sections = [
        "\n".join(title), summary_section(r), "<!-- pagebreak -->",
        data_section(r), feature_section(r), exploration_section(r),
        method_section(r), results_section(r), predictor_section(r),
        portfolio_section(r), early_section(r), closing_section(r),
    ]
    return "\n".join(sections)


def main():
    config.ensure_dirs()
    text = build_markdown(load_results())
    md_path = config.REPORT_DIR / "technical_report.md"
    md_path.write_text(text, encoding="utf-8", newline="\n")
    pages = markdown_to_pdf(text, config.REPORT_DIR / "technical_report.pdf",
                            base_dir=config.REPORT_DIR)
    print(f"  technical report written ({pages} PDF pages)")


if __name__ == "__main__":
    main()
