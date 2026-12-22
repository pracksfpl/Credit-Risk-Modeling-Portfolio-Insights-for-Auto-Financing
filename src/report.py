"""Write the technical report (reports/technical_report.md and .pdf).

The text lives here as a template; every figure and number is filled in from
the pipeline outputs, so rerunning the pipeline keeps the report accurate.
"""

from src import config
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.generate_data import MAX_DTI, MAX_PTI
from src.markdown_pdf import markdown_to_pdf
from src.results import (bands_for_tier, benchmark_rows, count,
                         expected_inside_interval, join_words, late_payment_rows,
                         leading_vintage, load_results, lucky_results, money, pct,
                         redraw_rows, return_with_interval, signed_pct,
                         underpriced_grid, wins_over_design)
from src.robustness import REDRAWS
from src.train import model_grid

# Captions in the order the figures appear; figure() adds the numbers.
CAPTIONS = {
    "default_by_tier": "Default rate rises steeply as credit tier falls.",
    "risk_heatmaps": "Affordability and collateral matter within each tier.",
    "segment_defaults": "Default rate by borrower segment and vehicle class.",
    "negative_equity": "The same loan is underwater far longer if the car "
                       "loses value fast.",
    "vintage_curves": "Cumulative default by months on book.",
    "roc_pr_curves": "ROC and precision-recall curves on the test vintage.",
    "calibration": "Predicted against actual default rate, and share of defaults "
                   "captured.",
    "feature_importance": "Permutation importance, top ten features.",
    "loss_concentration": "Share of dollars lent versus share of expected loss.",
    "return_by_tier_band": "Risk-adjusted return by credit tier and model risk band.",
    "return_by_margin": "Expected and realized return by pricing margin.",
    "ltv_pricing": "The APR stays flat as loan-to-value rises; break-even does not.",
    "cutoff_tradeoff": "Approval rate, default rate and profit by maximum PD approved.",
    "stress_test": "Expected loss rate by tier, base versus stress.",
    "redraw_returns": "Pricing results in this portfolio and in the redraws.",
    "dashboard_overview": "The Portfolio Overview page. A preview drawn in Python from "
                          "the dashboard's layout and data, not a Power BI screenshot.",
}

# Sources in the order the text first cites them; cite() adds the numbers.
REFERENCES = {
    "sec": "U.S. Securities and Exchange Commission, Regulation AB, Schedule AL, "
    "[17 CFR 229.1125](https://www.law.cornell.edu/cfr/text/17/229.1125).",
    "experian": "Experian, \"State of the Automotive Finance Market, Q4 2024,\" pages "
    "9-11, 19-20, 28, 33, 41, 43, 47 and 53. [experian.com](https://experian.com/"
    "content/dam/noindex/na/us/automotive/finance-trends/2024/"
    "experian-safm-q4-2024.pdf)",
    "experian rates": "Experian, \"Bad Credit Car Loan Rates for November 2024\" "
    "(average rates by credit tier, second quarter of 2024). [experian.com](https://"
    "www.experian.com/blogs/ask-experian/bad-credit-car-loan-interest-rates/)",
    "new york fed": "Federal Reserve Bank of New York, \"Household Debt Balances "
    "Continue Steady Increase; Delinquency Transition Rates Remain Elevated for Auto "
    "and Credit Cards,\" press release, February 13, 2025. [newyorkfed.org](https://"
    "www.newyorkfed.org/newsevents/news/research/2025/20250213)",
    "cfpb": "Consumer Financial Protection Bureau, \"Data Point: Subprime Auto Loan "
    "Outcomes by Lender Type,\" September 2021, page 24. [consumerfinance.gov](https://"
    "files.consumerfinance.gov/f/documents/cfpb_subprime-auto_data-point_2021-09.pdf)",
    "ally": "Ally Financial, \"Ally Financial Reports Fourth Quarter and Full-Year 2024 "
    "Financial Results,\" press release (Form 8-K, Exhibit 99.1), January 2025. "
    "[sec.gov](https://www.sec.gov/Archives/edgar/data/40729/000119312525009950/"
    "d891549dex991.htm)",
    "fdic": "Federal Deposit Insurance Corporation, \"Quarterly Banking Profile, Fourth "
    "Quarter 2024,\" Table III-A, cost of funding earning assets. [fdic.gov](https://"
    "www.fdic.gov/quarterly-banking-profile/quarterly-banking-profile-fourth-quarter-"
    "2024.pdf)",
    "federal reserve": "Board of Governors of the Federal Reserve System, \"A Note on "
    "Recent Dynamics of Consumer Delinquency Rates,\" FEDS Notes, November 24, 2025, "
    "data for Figure 1. [federalreserve.gov](https://www.federalreserve.gov/econres/"
    "notes/feds-notes/a-note-on-recent-dynamics-of-consumer-delinquency-rates-"
    "accessible-20251124.htm)",
    "cox": "Cox Automotive, \"Wholesale Used-Vehicle Prices Increase in December\" "
    "(Manheim Used Vehicle Value Index), January 9, 2023. [coxautoinc.com](https://"
    "www.coxautoinc.com/market-insights/december-2022-muvvi/)",
    "regulation b": "Consumer Financial Protection Bureau, Regulation B (Equal Credit "
    "Opportunity Act), [12 CFR 1002.6(b)(2)](https://www.law.cornell.edu/cfr/text/12/"
    "1002.6).",
    "four-fifths": "Uniform Guidelines on Employee Selection Procedures, "
    "[29 CFR 1607.4(D)](https://www.law.cornell.edu/cfr/text/29/1607.4).",
    "allowances": "Office of the Comptroller of the Currency, Federal Reserve, FDIC and "
    "NCUA, \"Interagency Policy Statement on Allowances for Credit Losses.\" "
    "[federalreserve.gov](https://www.federalreserve.gov/frrs/guidance/"
    "interagency-policy-statement-on-allowances-for-credit-losses.htm)",
}


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def figure(name):
    number = list(CAPTIONS).index(name) + 1
    return f"![Figure {number}. {CAPTIONS[name]}](../outputs/figures/{name}.png)"


def cite(source):
    return f"[{list(REFERENCES).index(source) + 1}]"


def summary_section(r):
    p, pr, c = r.portfolio, r.pricing, r.champion
    drivers = join_words(label.lower() for label in r.importance["label"].head(3))
    low, high = pr["underpriced_return_interval"]
    lead = r.redraws.loc["lead_over_score", "average"]
    return f"""## Summary

This project builds a model that estimates the chance an auto loan defaults
(90+ days past due) within 24 months, and uses those probabilities to look at
where a lender's portfolio is taking more risk than it is paid for. The data
is **simulated**: {count(p['loans'])} loans worth {money(p['originations'])},
originated 2022-2024.

**Main findings**

- The {r.champion_name.lower()} model reaches an AUC of **{c['auc']:.3f}** on
  2024 loans it never saw, compared with {r.benchmark['auc']:.3f} using the
  credit score alone. In {REDRAWS} new random portfolios it won every time, but by
  less ({lead:.3f} on average).
- The riskiest 20% of test loans (by model score) contain
  **{pct(r.test['top_two_decile_capture'], 0)}** of all defaults.
- The strongest predictors are {drivers}.
- **{pct(pr['underpriced_share'], 0)}** of 2024 loans carried an APR below the
  model's break-even rate, assuming the lender funds itself at
  {pct(config.COST_OF_FUNDS)}. They returned {signed_pct(pr['underpriced_return'])} a
  year (95% interval {signed_pct(low)} to {signed_pct(high)}), against
  {signed_pct(pr['priced_return'])} for the rest.
  {pct(pr['new_share_of_underpriced'], 0)} of them were for new cars.
- The APR does not rise with loan-to-value, although the risk does. Loans above 120%
  returned {signed_pct(pr['high_ltv_return'])} a year, against
  {signed_pct(pr['other_ltv_return'])} for all others.
- Subprime and deep subprime are {pct(p['subprime_share_of_originations'])} of
  dollars lent but {pct(p['subprime_share_of_expected_loss'])} of expected loss.
- In a stress test sized on 2006-09 delinquency and 2022 used-car prices, expected
  loss rises {pct(p['stress_increase'], 0)}.
- The pricing results also held in all {REDRAWS} new random portfolios. Section 11
  lists the numbers in this report that were partly luck.
- With only what a lender knew in January 2024, the underpriced loans still returned
  {signed_pct(r.redraws.loc['known_underpriced_return', 'here'])} a year (section 8).

**What I would recommend**

- Add a model-based break-even APR check to pricing, starting with new-car
  loans.
- Raise the APR with loan-to-value, or require more money down above 120%.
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
    to_default = rates.loc["60 DPD", "90+ (default)"]
    to_current = rates.loc["60 DPD", "Current"]
    ltv = p["test_average_ltv"]
    return f"""## 1. Business question

An auto lender has to decide whom to approve and what APR to charge. I set out
to answer three questions:

1. Which loans are likely to default in their first 24 months?
2. What borrower and vehicle characteristics drive that risk?
3. Is the portfolio priced well enough to cover the risk it is taking?

## 2. Data

Lenders publish loan-level files for securitized auto loans through the SEC, but
those files leave out fields I wanted to study, such as total debt, employment
type and home ownership {cite('sec')}. I therefore generated a synthetic portfolio
(`src/generate_data.py`, random seed {config.RANDOM_SEED}). Running
`python run_pipeline.py` rebuilds the data, every table and figure, the dashboard,
this report and the slides. `docs/data_dictionary.md` defines every column.

{table(["Table", "Rows", "Contents"], tables)}

**Portfolio at a glance:** average loan {money(p['avg_loan'])}, average credit
score {p['avg_credit_score']:.0f}, average APR {pct(p['avg_apr'])}, 24-month
default rate {pct(p['default_rate'], 2)}.

**How the simulation works**

- Credit scores follow the published share of auto loans in each credit tier
  {cite('experian')}. Borrowers with more income and a longer credit history tend to
  score higher.
- APRs start from published averages by credit tier for new and used cars
  {cite('experian rates')}, then vary with loan length and origination year. Some
  new-car loans carry a 0% promotional rate.
- The lender caps the new payment at {pct(MAX_PTI, 0)} and total debt at
  {pct(MAX_DTI, 0)} of gross monthly income. Buyers over a limit pick a cheaper
  car.
- Borrowers with thin credit files have no score, so the lender prices them as
  near prime.
- On 0% loans the carmaker pays the lender the interest it gives up, as
  manufacturers do in practice.
- Each month a loan can stay current, roll to 30, 60 or 90+ days past due, cure,
  or pay off early. Job-loss style income shocks and negative equity push loans
  toward default, plus random noise that no model can see.
- Loans made in 2022, and to a lesser extent 2023, carry slightly more risk than
  2024 loans. Used-car buyers in 2022 also paid inflated prices that fell afterwards.
- Some application fields are missing, as they would be in real data.

Before modeling, `src/validate.py` checks keys, value ranges, the loan payment
formula, gaps in payment histories, that every payment reconciles with the balance
and that every default has a recovery record.

**Monthly roll rates** (where a loan goes the next month):

{table(["From", "Current", "30 DPD", "60 DPD", "90+", "Paid off"],
       [[name] + [pct(v) for v in row] for name, row in rates.iterrows()])}

A loan that is 60 days late is {to_default / to_current:.1f} times as likely to
default the next month as to catch up, so the time to act is at 30 days.

**Is the simulation realistic?** I tuned it until the 2024 loans looked like US auto
loans in the fourth quarter of 2024, as Experian reports them {cite('experian')}:

{table(["2024 loans", "New, simulated", "New, published", "Used, simulated",
        "Used, published"], benchmark_rows(r))}

Experian also reports an average loan-to-value of 110% for new cars and 117% for used
cars, above my {pct(ltv['New'], 0)} and {pct(ltv['Used'], 0)}. I did not match it,
because it is also above Experian's own average loan divided by its average car value
(the second row).

{table(["Late payments", "Simulated", "Published"], late_payment_rows(r))}

- **30 and 60 days late** are from Experian, for loans and leases of every age. Mine
  are at most two years old, so fewer of them are late.
- **90+ days late** is from the New York Fed {cite('new york fed')} and is a rough
  comparison: I halve the share of loans that default within 24 months, while the Fed
  reports a share of balances.
- **Credit score up to 620** is a check I did not tune to. The Consumer Financial
  Protection Bureau followed subprime loans made in 2014-2016 for three years
  {cite('cfpb')}; mine run for two.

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
- **Credit history length and first-time buyer**, because they move with age and
  did not make the model more accurate (section 9).
- **APR**, because the lender sets it from its own view of risk, so using it to
  predict risk would be circular.
- **Down payment %, loan amount and projected LTV at month 24**, because they
  duplicated other features (correlation or variance inflation problems). The
  largest variance inflation factor left is {r.tables['vif']['vif'].max():.1f}.
"""


def exploration_section(r):
    pti, ltv = r.heat_pti, r.heat_ltv
    vintage = r.tables["segment_vintage"].set_index("vintage")["default_rate"]
    chance = r.portfolio["vintage_p_value"]
    classes = r.tables["lgd_by_class"].set_index("vehicle_class")
    underwater = classes["avg_months_underwater"]
    worst, best = underwater.idxmax(), underwater.idxmin()
    terms = r.tables["segment_term_months"].set_index("term_months")
    worst_vintage, since = leading_vintage(r)
    redraws = r.tables["robustness_draws"].iloc[1:]
    repeated = (redraws["worst_vintage"] == worst_vintage).sum()
    return f"""## 4. Exploring the data

{figure("default_by_tier")}

Credit tier separates risk well, but there is a lot of variation inside each
tier. Among prime borrowers, the default rate is
{pct(pti.loc['Prime', 'under 8%'])} when the payment is under 8% of income and
{pct(pti.loc['Prime', '16%+'])} when it is 16% or more. For subprime borrowers,
a loan-to-value of 120% or more goes with a
{pct(ltv.loc['Subprime', '120%+'])} default rate, compared with
{pct(ltv.loc['Subprime', '95-110%'])} at 95-110%.

{figure("risk_heatmaps")}

{figure("segment_defaults")}

Borrower segment matters more than vehicle class. Default rates by class only
run from {pct(classes['default_rate'].min())} to
{pct(classes['default_rate'].max())}. What the vehicle changes is how much is
lost when a loan does default (section 8).

**Negative equity.** A car loses value faster than an ordinary loan pays down.
On average, {worst.lower()} loans are projected to be underwater for
{underwater[worst]:.0f} months, against {underwater[best]:.0f} months for
{best.lower()} loans.

{figure("negative_equity")}

**Loan length.** Longer loans default more often:
{pct(terms.loc[84, 'default_rate'])} of 84-month loans against
{pct(terms.loc[36, 'default_rate'])} of 36-month loans. Length is only part of the
reason, because borrowers with better credit choose shorter loans (average score
{terms.loc[36, 'avg_score']:.0f} at 36 months, {terms.loc[84, 'avg_score']:.0f} at 84).
Longer loans also build equity more slowly, so expected loss (section 8) rises from
{pct(terms.loc[36, 'el_rate'])} to {pct(terms.loc[84, 'el_rate'])} of dollars lent.

**Vintages.** The 2022, 2023 and 2024 vintages defaulted at
{pct(vintage.loc[2022])}, {pct(vintage.loc[2023])} and {pct(vintage.loc[2024])}.
The {worst_vintage} loans ran highest from month {since} on, as the simulation
intends. The differences are too small to prove with one portfolio (chi-square test,
p = {chance:.2f}), but {worst_vintage} was also the worst year in {repeated} of the
{REDRAWS} redraws in section 11.

{figure("vintage_curves")}
"""


def method_section(r):
    t = r.training
    cv = r.tables["cv_results"]
    top = r.tables["linearity_check"].set_index("credit_tier").loc["Super Prime"]
    rows = [[row.stage.replace("early", "early warning"), row.model,
             row.best_settings.replace("min_samples_leaf", "leaf")
             .replace("max_features", "features"),
             f"{row.cv_auc:.3f} (± {row.cv_auc_std:.3f})", f"{row.cv_log_loss:.4f}"]
            for row in cv.itertuples()]
    alphas = model_grid()["logistic"][2]["model__alpha"]
    leaves = model_grid()["forest"][2]["model__min_samples_leaf"]
    return f"""## 5. Modeling approach

**Out-of-time split.** I trained on 2022-2023 originations
({count(t['train_loans'])} loans, {pct(t['train_default_rate'])} default) and
tested on 2024 originations ({count(t['test_loans'])} loans,
{pct(t['test_default_rate'])} default). A random split would mix future loans
into training. Section 6 also tests the model with only the defaults a lender would
have known about when the 2024 loans were made.

**Preprocessing** happens inside a scikit-learn pipeline, so nothing leaks from
the validation folds: median imputation with a "was missing" flag, one-hot
encoding, and standard scaling of every column. Scaling the one-hot columns keeps
the penalty from shrinking small groups, such as retirees, more than other
features.

**Models.** Logistic regression (the industry standard for scorecards) and a
random forest (to pick up non-linear effects and interactions), each tuned with
5-fold cross-validation on log loss. Log loss rewards accurate probabilities,
which matters because the probabilities feed the dollar calculations later. I
did not rebalance the classes for the same reason. The logistic regression was
tuned on the strength of its penalty (`alpha`, {min(alphas)} to {max(alphas):,}),
and the forest on its smallest leaf ({min(leaves)} to {max(leaves)} loans) and the
share of features each split can use.

**Why curved terms.** A plain logistic regression assumes every feature has a
straight-line effect on the log-odds of default. On held-out training folds it
predicted {pct(top['straight'])} default for super prime loans when
{pct(top['actual'])} defaulted. I gave the credit score, PTI, DTI and LTV a
smooth curve (a spline). That moved the super prime prediction to
{pct(top['curved'])} and lowered cross-validated log loss from
{t['log_loss_straight']:.4f} to {t['log_loss_curved']:.4f}.

**Cross-validation results**

{table(["Stage", "Model", "Best settings", "CV AUC (± SD of folds)",
        "CV log loss"], rows)}

The champion ({r.champion_name.lower()}) was chosen on cross-validation log
loss, not on its 2024 results.
"""


def results_section(r):
    test, c, cut = r.test, r.champion, r.cutoff
    rows = []
    for name, m in test["models"].items():
        rows.append([name, f"{m['auc']:.3f}",
                     f"{m['auc_ci_low']:.3f}-{m['auc_ci_high']:.3f}",
                     f"{m['ks']:.3f}", f"{m['pr_auc']:.3f}", f"{m['brier']:.4f}"])
    versus_forest, versus_score = (
        "{:.3f} to {:.3f}".format(*test["champion_vs"][name])
        for name in ("Random Forest", "Credit score only"))
    matrix = [["Actually defaulted", count(cut["true_positives"]),
               count(cut["false_negatives"])],
              ["Actually repaid", count(cut["false_positives"]),
               count(cut["true_negatives"])]]
    return f"""## 6. Results on 2024 loans

{table(["Model", "AUC", "95% CI", "KS", "PR-AUC", "Brier"], rows)}

The logistic regression's AUC is higher than the random forest's by {versus_forest},
and higher than the credit score's by {versus_score} (95% bootstrap intervals). The
forest was at a disadvantage here: I simulated risk mostly as a sum of separate effects,
which suits a logistic regression. On real loans the gap could close or reverse.

{figure("roc_pr_curves")}

Precision looks low because only {pct(c['actual_rate'])} of loans default:
even a good model flags many borrowers who end up paying.

**Calibration.** The average predicted probability is
{pct(c['mean_predicted'])} against an actual rate of {pct(c['actual_rate'])}. With
{count(r.training['test_loans'])} loans the margin of error is
{test['calibration_margin'] * 100:.1f} points, so this vintage alone shows no problem.
Section 11 finds a small lean toward predicting too much. The score distribution
barely moved (population stability index {test['psi']:.3f}; under 0.10 is considered
stable).

**Ranking power.** The riskiest 10% of loans default at
{pct(test['top_decile_rate'])} and contain
{pct(test['top_decile_capture'], 0)} of all defaults. The safest half default at
{pct(test['bottom_half_rate'])}.

**As a review flag.** Suppose loans with a predicted probability of at least
{pct(cut['flag_cutoff'])} (the KS-optimal point on training data) go to manual
review. That flags {pct(cut['flag_rate'], 0)} of loans, catches
{pct(cut['recall'], 0)} of defaults, and is right {pct(cut['precision'], 0)} of
the time:

{table(["", "Flagged", "Not flagged"], matrix)}

{figure("calibration")}

{design_text(r)}
"""


def design_text(r):
    """Would the model rank loans as well if it had been built differently?"""
    designs = {
        "auc_plain": "Application fields only",
        "auc_dollar_amounts": "Application fields and dollar amounts",
        "auc": "Application fields and my features (final model)",
        "known_auc": "Final model, trained on defaults known in January 2024",
    }
    rows = [[label, *(f"{r.redraws.loc[name, column]:.3f}"
                      for column in ("here", "average"))]
            for name, label in designs.items()]
    average = r.redraws["average"]
    gain = average["auc"] - average["auc_dollar_amounts"]
    defaults = r.training["train_loans"] * r.training["train_default_rate"]
    return f"""**Would a simpler or earlier model do as well?** I refit the logistic
regression with other inputs, and with fewer known defaults. The last column repeats
the test on {REDRAWS} new random portfolios (section 11).

{table(["Logistic regression with", "AUC in this report",
        f"Average of {REDRAWS} redraws"], rows)}

- **My features help a little.** PTI, DTI, LTV and the depreciation features rank
  loans better than the dollar amounts they are built from (income, loan, payment,
  other debt and car value), here and in {wins_over_design(r, 'auc_dollar_amounts')} of
  the {REDRAWS} redraws. The gain there averages only {gain:.3f}, because the credit
  score does most of the work.
- **A lender could have built it in time.** In January 2024 the 2023 loans had at most
  a year of history, so only {count(r.redraws.loc['known_defaults', 'here'])} of the
  {count(defaults)} training defaults were known. Trained on those, the model ranks
  loans nearly as well. Section 8 repeats the pricing test the same way."""


def predictor_section(r):
    rows = [[row.label, f"{row.odds_ratio:.2f}",
             f"{row.ci_low:.2f}-{row.ci_high:.2f}",
             "<0.001" if row.p_value < 0.001 else f"{row.p_value:.3f}",
             f"{row.average:.2f}"]
            for row in r.odds.itertuples()]
    odds = r.tables["odds_ratios"].set_index("term")["odds_ratio"]
    tested = len(odds)
    unusual = join_words(
        f"\"{row.label.split(' (')[0]}\" ({row.odds_ratio:.2f} here, "
        f"{row.average:.2f} on average)"
        for row in r.odds[~r.odds["typical"]].itertuples())
    gap = r.redraws.loc["electric_lgd_gap", "average"]
    logistic, forest = (r.tables[f"importance_{name}"]["label"].str.lower()
                        for name in ("logistic", "forest"))
    return f"""## 7. What predicts default

Permutation importance measures how much AUC drops when one feature is shuffled. I
measured it on loans the model had not seen, the five held-out folds and the 2024
vintage, and averaged the six results. One group alone has too few defaults to rank
the smaller effects.

{logistic[0].capitalize()} matters most by far in both models. Next come
{logistic[1]} and {logistic[2]} in the logistic regression, and {forest[1]} and
{forest[2]} in the forest. The black lines overlap from there on, so the exact order is
uncertain.

{figure("feature_importance")}

For direction and size I refit a plain straight-line logistic regression with
statsmodels, so each effect is a single number. Numeric features are
standardized, so each odds ratio is the effect of a one standard deviation
increase, holding the others fixed. Statistically significant effects (p < 0.05),
strongest first:

{table(["Feature", "Odds ratio", "95% CI", "p-value",
        f"Average of {REDRAWS} redraws"], rows)}

I tested {tested} effects, so about {tested * 0.05:.0f} would pass p < 0.05 by luck
alone. The last column is a stronger check: it averages the same regression over
{REDRAWS} new random portfolios (section 11). Most effects hold up. The exceptions,
which no redraw repeated at this size, are {unusual}.
A small p-value does not mean the size is right.

Three of the features I engineered (LTV, DTI and PTI) add to the credit score. The
depreciation rate has no clear effect of its own on whether a borrower defaults (odds
ratio {odds['depreciation_rate']:.2f}, not significant). It matters after a
default. Electric cars lose value fastest and pickups slowest, and the lender expects to
lose {pct(r.lgd['Electric'], 0)} of the balance on a defaulted electric car against
{pct(r.lgd['Pickup'], 0)} on a pickup. The electric car cost more in all {REDRAWS}
redraws, by {gap * 100:.1f} points on average.
"""


def example_table(r):
    """Two loans side by side, so the pricing math can be followed by hand."""
    low, high = (row for _, row in r.tables["example_pair"].iterrows())
    gap = high["apr"] - high["break_even_apr"]
    rows = [
        ["Credit score", f"{low['credit_score']:.0f}", f"{high['credit_score']:.0f}"],
        ["Loan", *[f"{money(x['loan_amount'])} {x['vehicle_class']}, "
                   f"{x['term_months']} months" for x in (low, high)]],
        ["Loan-to-value", pct(low["ltv"], 0), pct(high["ltv"], 0)],
        ["APR", pct(low["apr"]), pct(high["apr"])],
        ["PD", pct(low["pd"]), pct(high["pd"])],
        ["LGD", pct(low["lgd"]), pct(high["lgd"])],
        ["EAD", f"${low['ead']:,.0f}", f"${high['ead']:,.0f}"],
        ["Expected loss (PD x LGD x EAD)", f"${low['expected_loss']:,.0f}",
         f"${high['expected_loss']:,.0f}"],
        ["Break-even APR", pct(low["break_even_apr"]), pct(high["break_even_apr"])],
        ["APR minus break-even", signed_pct(low["apr"] - low["break_even_apr"]),
         signed_pct(gap)],
    ]
    return f"""**Example.** Two prime borrowers financed new cars at the same rate,
but the model sees very different risk:

{table(["", "Loan A", "Loan B"], rows)}

At {pct(high['apr'])}, a lender should expect to lose money on Loan B.
{example_outcome(low, high)} A break-even rate describes the average of many such
loans, not one borrower."""


def example_outcome(low, high):
    defaulted = [name for name, row in (("Loan A", low), ("Loan B", high))
                 if row["default_24m"] == 1]
    if not defaulted:
        return "Neither borrower actually defaulted within 24 months."
    return f"{join_words(defaulted)} did default within 24 months."


def loss_section(r):
    p = r.portfolio
    classes = r.tables["lgd_by_class"].sort_values("lgd", ascending=False)
    lgd_rows = [[row.vehicle_class, pct(row.lgd), pct(row.default_rate)]
                for row in classes.itertuples()]
    backtest = [[row.credit_tier, count(row.loans), pct(row.predicted_default),
                 pct(row.actual_default), money(row.predicted_loss),
                 money(row.actual_loss)]
                for row in r.tables["backtest_by_tier"].itertuples()]
    low, high = p["test_actual_loss_interval"]
    yearly = p["test_annual_loss"]
    return f"""## 8. Portfolio insights

### Expected loss

Expected loss = PD x LGD x EAD, estimated from training-vintage defaults only:

- **PD** (probability of default) comes from the model.
- **LGD** (loss given default) is the share of the balance not recovered after
  the auction and {money(config.REPO_COSTS)} of repossession fees. A linear
  regression on vehicle class and loan-to-value predicts it: each extra 10 points
  of LTV adds
  {p['lgd_per_10pt_ltv'] * 100:.1f} points of LGD. If a car sells for more than
  the debt and fees, the surplus belongs to the borrower, not the lender.
- **EAD** (exposure at default) is the scheduled balance after
  {p['payments_before_default']} payments, the median number made before default.

{table(["Vehicle class", "Average LGD", "Default rate"], lgd_rows)}

Across the portfolio expected loss is {money(p['expected_loss'])}
({pct(p['el_rate'], 2)} of dollars lent). As a back-test, the method predicted
{money(p['test_predicted_loss'])} of losses for the 2024 vintage and
{money(p['test_actual_loss'])} actually occurred. The difference is within the margin
of error (95% interval for the actual figure: {money(low)} to {money(high)}), but
section 11 shows that the method does lean high.

{table(["Credit tier", "Loans", "Predicted default", "Actual default",
        "Predicted loss", "Actual loss"], backtest)}

**Are losses this size realistic?** The 2024 loans lost {pct(yearly['All'])} of their
average balance a year (new cars {pct(yearly['New'])}, used cars
{pct(yearly['Used'])}). Ally Financial, a large US auto lender, charged off 2.16% in
2024 {cite('ally')}, with more used cars in its mix: 69% of its retail volume that
year, against {pct(p['test_used_share_of_dollars'], 0)} here.
"""


def return_section(r):
    rows = [[name, count(row.loans), pct(row.default_rate), pct(row.avg_apr),
             pct(row.el_rate, 2), signed_pct(row.annual_return)]
            for name, row in r.tiers.iterrows()]
    subprime, super_prime = r.tiers.loc["Subprime"], r.tiers.loc["Super Prime"]
    prime = bands_for_tier(r, "Prime")
    first, last = prime.iloc[0], prime.iloc[-1]
    return f"""### Where the risk and the profit are

Return here is realized 24-month profit (interest collected minus funding at
{pct(config.COST_OF_FUNDS)}, servicing, fees and losses) per year of average
balance.

{table(["Credit tier", "Loans", "Default rate", "Avg APR", "EL rate",
        "Annual return"], rows)}

Subprime loans earn {signed_pct(subprime['annual_return'])} a year here because
APRs averaging {pct(subprime['avg_apr'])} more than cover their losses. Super
prime earns only {signed_pct(super_prime['annual_return'])}: competitive rates
leave almost no margin over the cost of funds.

{figure("loss_concentration")}

Tier alone hides risk. Within prime, loans in model band {first['risk_band']}
returned {signed_pct(first['annual_return'])} a year, while band
{last['risk_band']} returned {signed_pct(last['annual_return'])}, although both
were priced as "prime".

{figure("return_by_tier_band")}
"""


def pricing_section(r):
    pr = r.pricing
    groups = r.tables["pricing_test"]
    above, below = (row for _, row in groups.iterrows())
    rows = [[row.group, count(row.loans), pct(row.avg_apr),
             pct(row.avg_break_even_apr), return_with_interval(row), money(row.profit)]
            for row in groups.itertuples()]
    inside, bands = expected_inside_interval(r)
    how_many = "all" if inside == bands else f"{inside} of"
    far_below = r.tables["return_by_margin"].iloc[0]
    return f"""### Is each loan priced for its risk?

For every loan I solved for the APR at which expected profit is zero:

```
break-even APR = funding + servicing + (expected loss + origination cost) / balance
```

My cost assumptions are {pct(config.COST_OF_FUNDS)} a year for funding,
{pct(config.SERVICING_COST, 2)} of the balance a year for servicing and
{money(config.ORIGINATION_COST)} to book a loan. The balance is measured in
dollar-years ($1 owed for one year). It allows for defaults that stop paying partway
through and for early payoffs, which cut the average balance by
{pct(1 - pr['balance_factor'], 0)}.

On the 2024 vintage, which played no part in building the model:

{table(["Group", "Loans", "Avg APR", "Break-even APR",
        "Annual return (95% interval)", "Profit"], rows)}

On average the first group pays
{(above['avg_apr'] - above['avg_break_even_apr']) * 100:.1f} points more than it needs
to, and the second {(below['avg_break_even_apr'] - below['avg_apr']) * 100:.1f} points
less. The second group's interval just reaches zero, so this portfolio alone is weak
evidence of a loss. The stronger evidence is that such loans lost money in all
{REDRAWS} redraws of section 11.

**Can the break-even rate be trusted?** I sorted the 2024 loans by the gap between
their APR and their break-even APR. Realized returns rise with the gap and land close
to what the model expected: in {how_many} {bands} groups the expected return is
inside the 95% interval. Loans less than a point short roughly broke even. Most of the
loss came from the {count(far_below['loans'])} loans that were further below.

{figure("return_by_margin")}

{hindsight_text(r)}

{new_car_text(r)}

{funding_text(r)}

The {count(pr['promo_loans'])} loans with a 0% promotional APR are judged at the
rate the lender actually earns after the carmaker's subsidy, so none is flagged
just for being a promotion.

{ltv_text(r)}

{example_table(r)}
"""


def hindsight_text(r):
    here, average = r.redraws["here"], r.redraws["average"]
    redraws = r.tables["robustness_draws"].iloc[1:]
    lost_money = int((redraws["known_underpriced_return"] < 0).sum())
    return f"""**Would it have worked at the time?** The test above looks ahead: the
model learned from defaults that nobody could have seen yet when the 2024 loans were
made. I repeated it with only the history known on 1 January 2024, and scaled the
probabilities up because young loans have not had time to default. That version flags
{pct(here['known_underpriced_share'], 0)} of the 2024 loans. They returned
{signed_pct(here['known_underpriced_return'])} a year, against
{signed_pct(here['known_priced_return'])} for the rest. In the redraws of section 11 the
flagged loans lost money in {lost_money} of {REDRAWS} portfolios, so the check does not
depend on hindsight. The loss forecast does get a little worse: in the redraws it is
{pct(average['known_loss_ratio'] - 1, 0)} too high on average, compared with
{pct(average['loss_ratio'] - 1, 0)}."""


def new_car_text(r):
    pr = r.pricing
    loans = r.tables["pricing_by_condition"].set_index("condition")["loans"]
    share = underpriced_grid(r)["New"]
    return f"""**Most underpriced loans are for new cars.** New cars are
{pct(loans['New'] / loans.sum(), 0)} of the 2024 loans, but
{pct(pr['new_share_of_underpriced'], 0)} of the underpriced ones. Raising every
underpriced loan to its break-even APR would have brought in {money(pr['shortfall'])}
more interest over 24 months, {pct(pr['new_share_of_shortfall'], 0)} of it from new
cars. New-car rates are so competitive that a little extra risk wipes out the
margin: {pct(share['Super Prime'], 0)} of super prime new-car loans are below
break-even, and {pct(share['Prime'], 0)} of prime ones."""


def ltv_text(r):
    pr = r.pricing
    return f"""**The APR ignores loan-to-value.** The simulated lender sets rates by
credit tier, term, year, and new or used. Loan-to-value is not on that list, and it
shows:

{figure("ltv_pricing")}

Across all tiers and years, the {count(pr['high_ltv_loans'])} loans above 120% returned
{signed_pct(pr['high_ltv_return'])} a year, against
{signed_pct(pr['other_ltv_return'])} for the rest. I built the lender this way, so the
lesson is that the method can find such a gap, not that real lenders leave one."""


def funding_text(r):
    funding = r.tables["funding_sensitivity"]
    rows = [[pct(row.cost_of_funds), pct(row.underpriced_share),
             pct(row.new_car_share, 0), return_with_interval(row),
             signed_pct(row.priced_return)] for row in funding.itertuples()]
    return f"""**How much depends on the funding cost?** The {pct(config.COST_OF_FUNDS)}
rate is my assumption. In 2024 US banks as a whole paid 2.61% to fund their earning
assets, and banks that focus on consumer loans paid 3.84% {cite('fdic')}. I repeated
the 2024 test with rates on both sides:

{table(["Funding cost", "Loans below break-even", "Of those, new cars",
        "Return, below (95% interval)", "Return, above"], rows)}

The share of underpriced loans moves a lot, so the
{pct(r.pricing['underpriced_share'], 0)} should never be quoted without its assumption.
The pattern is steadier: at every rate most of these loans are for new cars, and as a
group they return less than zero. At the two lowest rates, where fewer loans qualify,
the interval includes zero. The table also covers my other yearly cost: a point more
for servicing has the same effect as a point more for funding."""


def cutoff_section(r):
    cut = r.cutoff
    extra = cut["test_profit"] - cut["test_profit_approve_all"]
    return f"""### Should the lender simply decline risky loans?

{figure("cutoff_tradeoff")}

I picked the profit-maximizing cutoff on 2022-2023 loans (approve if PD is at
most {pct(cut['best_cutoff'], 0)}) and applied it to 2024. It approves
{pct(cut['test_approval_rate'])} of loans and
{"adds" if extra >= 0 else "costs"} only {money(abs(extra))} of profit compared with
approving all of them. Profit is almost flat at high cutoffs, so a blunt decline
rule is not the main lever: **pricing is**. One caveat: every loan in this data was
approved by the original lender, so I cannot say how declined applicants would
have performed (reject inference).
"""


def stress_section(r):
    p = r.portfolio
    subprime = r.tables["stress_test"].set_index("credit_tier").loc["Subprime"]
    return f"""### Stress test

I sized the stress case on two real shocks. Between the end of 2006 and early 2009,
the share of US auto-loan balances at least 30 days late rose from 3.42% to 4.57%,
which is 35% higher odds {cite('federal reserve')}. During 2022, wholesale used-car
prices fell 14.9%, the largest yearly drop in the index's history up to then
{cite('cox')}. So I raised every loan's odds of default by
{pct(config.STRESS_ODDS_MULTIPLIER - 1, 0)} and cut auction proceeds by
{pct(config.STRESS_PRICE_SHOCK, 0)}, both at once. This assumes that defaults rise in
step with late payments.

Expected loss rises from {money(p['stress_base_el'])} to
{money(p['stress_el'])} (+{pct(p['stress_increase'], 0)}). The subprime expected
loss rate goes from {pct(subprime['base_el_rate'])} to
{pct(subprime['stressed_el_rate'])}.

{figure("stress_test")}
"""


def fairness_section(r):
    ages, fair = r.tables["fair_lending_age"], r.fairness
    rows = [[row.age_band, count(row.loans), pct(row.predicted_default),
             pct(row.actual_default), pct(row.approved),
             f"{pct(1 - row.not_reviewed)} ({row.not_reviewed_ratio:.2f})",
             f"{pct(1 - row.not_repriced)} ({row.not_repriced_ratio:.2f})"]
            for row in ages.itertuples()]
    young, old = ages.iloc[0], ages.iloc[-1]
    low = ages[ages["not_reviewed_ratio"] < 0.80]
    tied = fair["age_correlation"]
    retired = r.tables["odds_ratios"].set_index("term").loc["employment_type_Retired"]
    return f"""## 9. Fair-lending check

Leaving age out of the model does not guarantee fair treatment, because other
features can move with age. Regulation B allows age in a sound scoring model but
does not allow it to count against applicants aged 62 or older {cite('regulation b')}.

**Features tied to age.** I removed credit history length (correlation
{tied['credit_history_years']:.2f} with age) and the first-time buyer flag
({tied['first_time_buyer']:.2f}). Cross-validated AUC was {fair['auc_without']:.4f}
without them and {fair['auc_with']:.4f} with them, so nothing was lost. "Retired"
({tied['retired']:.2f}) stays as an employment type because it does not count
against older borrowers: its odds ratio against salaried workers is
{retired['odds_ratio']:.2f} (not significant).

**Results by age**, on all {count(ages['loans'].sum())} loans. The impact ratio in
parentheses is a band's share with the better outcome (not reviewed, not repriced)
divided by the best band's share:

{table(["Age", "Loans", "Predicted default", "Actual default", "Approved",
        "Sent to review", "Repriced"], rows)}

- **Accuracy.** In every band the prediction is within the margin of error of the
  actual rate, so the model does not overstate risk for any age group.
- **Approval.** At the cutoff from section 8, at least
  {pct(ages['approved'].min())} of every band is approved.
- **Review.** The review flag from section 6 would catch
  {pct(1 - young['not_reviewed'], 0)} of borrowers under 25 but
  {pct(1 - old['not_reviewed'], 0)} of those 62 or older. The impact ratio for the
  {join_words(low['age_band'])} bands is below 0.80, the "four-fifths" line borrowed
  from employment law {cite('four-fifths')}.
- **Repricing.** My main recommendation would reach older borrowers most.
  {pct(1 - old['not_repriced'], 0)} of loans to the 62+ band were priced below
  break-even, because that group holds more super prime loans with thin margins.
  The impact ratio of {old['not_repriced_ratio']:.2f} is above 0.80, but the lender
  should document the cost behind every rate change.

The review gap reflects real differences in default rates in this data. A lender
would still have to show the rule is necessary and look for a less one-sided
alternative. Age is the only protected trait in the data, so race and sex could
not be tested.
"""


def early_section(r):
    e = r.early
    low, high = e["auc_gain"]
    top = join_words(label.lower() for label in
                     r.tables["importance_early"]["label"].head(3))
    return f"""## 10. Early-warning model

After a loan is on the books, payment behavior adds information. This second
model (a {r.training['early_champion_name'].lower()}, tuned the same way) adds
three features from months 1-6 (number of late months, worst delinquency and share
of payments made) and predicts default in months 7-24. It only uses loans still
open after month 6, so no outcome leaks into the features.

On the {count(e['loans'])} still-open 2024 loans, AUC improves from
{e['origination']['auc']:.3f} with the origination score to
{e['early']['auc']:.3f} (95% interval for the gain: {low:.3f} to {high:.3f}). The most
important features are {top}.

**A simple rule works too.** {count(e['flagged_loans'])} of these loans
({pct(e['flagged_share'])}) had at least one late payment in the first six months.
{pct(e['flagged_default_rate'], 0)} of them went on to default, against
{pct(e['clean_default_rate'])} of loans with no late payments. They account for
{pct(e['flagged_capture'], 0)} of later defaults. With so few loans the
{pct(e['flagged_default_rate'], 0)} is uncertain: the redraws in section 11 average
{pct(r.redraws.loc['late_payer_default_rate', 'average'], 0)}.
"""


def robustness_section(r):
    draws = r.tables["robustness_draws"].iloc[1:]
    wins = (draws["lead_over_forest"] > 0).sum()
    too_high = (draws["loss_ratio"] > 1).sum()
    loss, auc = r.redraws.loc["loss_ratio"], r.redraws.loc["auc"]
    lucky = lucky_results(r)
    checked = len(redraw_rows(r)) + len(r.odds)
    # The chance that one of 21 similar draws is the highest or the lowest.
    by_chance = checked * 2 / (REDRAWS + 1)
    lucky_list = "\n".join(f"- {name}: {here} here, {average} on average"
                           for name, here, average in lucky)
    return f"""## 11. Would another random draw tell the same story?

Everything above comes from one random portfolio, so some of it could be luck. A real
lender cannot rerun history, but a simulation can. I created {REDRAWS} more portfolios
with new random seeds, refit both models with the same settings and recomputed the
main results:

{table(["Result", "This report", f"Average of {REDRAWS} redraws", "Lowest to highest"],
       redraw_rows(r).values())}

**What holds.** The model ranked loans better than the credit score alone in all
{REDRAWS} portfolios, and better than the random forest in {wins}. Loans priced below
break-even never made money, and loans above 120% loan-to-value always earned much less
than the rest. The AUCs range from {auc['lowest']:.3f} to {auc['highest']:.3f}, close to
the bootstrap interval in section 6, so that interval was a fair measure of luck.

{figure("redraw_returns")}

**What was partly luck.** I compared {checked} numbers with the redraws: the table above
and the odds ratios in section 7. About {by_chance:.0f} should fall outside the range of
all {REDRAWS} by chance alone, and {len(lucky)} did. For those the average is the better
estimate:

{lucky_list}

**What one vintage could not show.** The method predicted too much loss in {too_high} of
{REDRAWS} redraws, by {pct(loss['average'] - 1, 0)} on average. It learned from
2022-2023 loans, which I simulated as slightly riskier than 2024. A real lender faces
the same problem when the economy improves. The error is on the safe side for reserves,
but it also makes some loans look more underpriced than they are.
"""


def closing_section(r):
    p, pr = r.portfolio, r.pricing
    pti = r.heat_pti.loc["Prime"]
    ltv = r.tables["return_by_ltv"].set_index("ltv_band")["annual_return"]
    profit = r.tables["pricing_test"]["profit"].sum()
    vintages = r.tables["segment_vintage"].set_index("vintage")
    underpriced = vintages["underpriced_share"]
    all_years = (underpriced * vintages["loans"]).sum() / p["loans"]
    references = "\n".join(f"{i}. {text}"
                           for i, text in enumerate(REFERENCES.values(), 1))
    return f"""## 12. Power BI dashboard

`dashboard/AutoLoanRisk.pbip` has three pages, each with vintage, condition and
vehicle class filters:

- **Portfolio Overview** - default rate by credit tier, borrower segment and vehicle
  class.
- **Risk Drivers** - default rate by payment-to-income and loan-to-value, and
  predicted versus actual defaults on the 2024 loans.
- **Loss and Pricing** - return by tier and risk band, expected loss, and pricing by
  tier.

The pages cover all three years until a vintage is chosen, so the pricing page counts
{pct(all_years, 0)} of loans as underpriced, against {pct(underpriced[2024], 0)} for
2024 alone. I assume the same 3.5% funding cost in every year, and APRs were lower in
2022, when {pct(underpriced[2022], 0)} of loans fell short.

{figure("dashboard_overview")}

## 13. Recommendations

1. **Price on risk within tiers.** Flag applications whose APR is below the
   break-even APR, starting with new-car loans to prime and super prime borrowers,
   and either reprice them or require more money down. For the 2024 loans this was
   worth at most {money(pr['shortfall'])} over 24 months
   ({pct(pr['shortfall'] / profit, 0)} of their profit), if every borrower accepted.
   Document the reason, because it would reach older borrowers most (section 9).
2. **Charge for loan-to-value.** Raise the APR as LTV rises, or require more money
   down above 120%, where loans returned {signed_pct(ltv['120%+'])} a year. A lower cap
   would turn away good business: at 110-120% they still returned
   {signed_pct(ltv['110-120%'])}.
3. **Watch payment size.** Treat PTI of 16% or more as a manual review trigger,
   even for prime borrowers. Their default rate is {pct(pti['16%+'])}, against
   {pct(pti['under 8%'])} when the payment is under 8% of income.
4. **Act on early delinquency.** Call borrowers at the first late payment in
   months 1-6, before loans reach 60 days.
5. **Plan for stress.** Reserves cover expected losses. Hold enough capital on top
   to absorb the {money(p['stress_el'] - p['stress_base_el'])}
   ({pct(p['stress_increase'], 0)}) that the stress case adds. Banks must reserve
   for the whole loan term {cite('allowances')}, so a real reserve would be higher than
   my 24-month figure.
6. **Monitor the model.** It leans slightly high for 2024 because it learned from
   riskier years. Check calibration and the population stability index on each new
   vintage, and refit when either one drifts.

## 14. Limitations and next steps

- The data is simulated. Effects such as the size of the gig-work penalty come
  from my assumptions, not from evidence.
- The 24-month window misses later defaults, especially on 72-84 month loans, and
  charges the whole booking cost to the first two years. Balances still open at
  month 24 are counted at full value, even if late.
- The main results use 24-month outcomes that a lender would not have had in January
  2024. Section 8 repeats the pricing test without them.
- Funding cost is one flat rate, although market rates rose sharply in 2022-2023.
  Section 8 shows how much the pricing results depend on it.
- No macroeconomic variables (unemployment, interest rates) are in the model.
- Returns leave out late fees, and also the extra capital and collection staff that
  risky loans need, so subprime probably looks better here than it would on a
  lender's books.
- The fair-lending check covers age only. A real lender must also consider race,
  sex and other protected traits.
- Next steps: test the pipeline on the loan-level files lenders publish through the
  SEC {cite('sec')}, try gradient boosting, and add a survival model for the timing of
  default.

## References

All links accessed December 2026.

{references}
"""


def build_markdown(r):
    title = (f"# {config.TITLE}\n\n"
             "*Predicting 24-month default on a simulated auto-loan portfolio*")
    if r.author:
        title += f"\n\n**{r.author}**"
    sections = [
        title, summary_section(r), data_section(r), feature_section(r),
        exploration_section(r), method_section(r), results_section(r),
        predictor_section(r), loss_section(r), return_section(r), pricing_section(r),
        cutoff_section(r), stress_section(r), fairness_section(r), early_section(r),
        robustness_section(r), closing_section(r),
    ]
    return "\n\n".join(section.strip() for section in sections) + "\n"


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
