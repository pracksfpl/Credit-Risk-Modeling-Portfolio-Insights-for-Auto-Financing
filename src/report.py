"""Write the technical report (reports/technical_report.md and .pdf).

The text lives here as a template; every figure and number is filled in from
the pipeline outputs, so rerunning the pipeline keeps the report accurate.
"""

from src import config
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.markdown_pdf import markdown_to_pdf
from src.results import (bands_for_tier, benchmark_rows, count, in_redraws,
                         join_words, load_results, money, pct,
                         performance_rows, redraw_rows, return_with_interval,
                         signed_pct, underpriced_grid)
from src.robustness import REDRAWS
from src.train import model_grid
from src.utils import write_text

# Captions in the order the figures appear; figure() adds the numbers.
CAPTIONS = {
    "default_by_group": "Default rate by credit tier, borrower segment and vehicle "
                        "class.",
    "risk_heatmaps": "Affordability and collateral matter within each tier.",
    "negative_equity": "The same loan is underwater far longer if the car "
                       "loses value fast.",
    "vintage_curves": "Used-car prices, and the default rate of loans made in each year.",
    "roc_pr_curves": "ROC and precision-recall curves on the test vintage.",
    "calibration": "Predicted against actual default rate, and share of defaults "
                   "captured.",
    "feature_importance": "Permutation importance, top ten features.",
    "return_by_tier_band": "Risk-adjusted return by credit tier and model risk band.",
    "return_by_margin": "Expected and realized return by pricing margin.",
    "ltv_pricing": "The APR barely moves as loan-to-value rises; break-even climbs.",
    "redraw_returns": "Pricing results in this portfolio and in the redraws.",
    "dashboard_overview": "The Portfolio Overview page. A preview drawn in Python from "
                          "the dashboard's layout and data, not a Power BI screenshot.",
}

# Sources in the order the text first cites them; cite() adds the numbers.
REFERENCES = {
    "sec": "U.S. Securities and Exchange Commission, Regulation AB, Schedule AL, "
    "[17 CFR 229.1125](https://www.law.cornell.edu/cfr/text/17/229.1125).",
    "experian": "Experian, \"State of the Automotive Finance Market, Q4 2024,\" pages "
    "9-11, 15-16, 19-20, 28, 32-33, 41, 43, 46-47, 53 and 54. [experian.com](https://"
    "experian.com/content/dam/noindex/na/us/automotive/finance-trends/2024/"
    "experian-safm-q4-2024.pdf)",
    "negative equity": "Consumer Financial Protection Bureau, \"Negative Equity in Auto "
    "Lending,\" June 2024, pages 2, 13, 14 and 16. [consumerfinance.gov](https://files."
    "consumerfinance.gov/f/documents/cfpb_negative-equity-in-auto-lending-report_"
    "2024-06.pdf)",
    "experian rates": "Experian, \"Bad Credit Car Loan Rates for November 2024\" "
    "(average rates by credit tier, second quarter of 2024). [experian.com](https://"
    "www.experian.com/blogs/ask-experian/bad-credit-car-loan-interest-rates/)",
    "used car prices": "U.S. Bureau of Labor Statistics, Consumer Price Index for All "
    "Urban Consumers: Used Cars and Trucks, series CUUR0000SETA02, January 2022 to "
    "November 2026. "
    "[fred.stlouisfed.org](https://fred.stlouisfed.org/data/CUUR0000SETA02.txt)",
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
    "fdic": "Federal Deposit Insurance Corporation, \"Quarterly Banking Profile, Fourth "
    "Quarter 2024,\" Table III-A, cost of funding earning assets. [fdic.gov](https://"
    "www.fdic.gov/quarterly-banking-profile/quarterly-banking-profile-fourth-quarter-"
    "2024.pdf)",
    "allowances": "Office of the Comptroller of the Currency, Federal Reserve, FDIC and "
    "NCUA, \"Interagency Policy Statement on Allowances for Credit Losses.\" "
    "[federalreserve.gov](https://www.federalreserve.gov/frrs/guidance/"
    "interagency-policy-statement-on-allowances-for-credit-losses.htm)",
    "edmunds": "Auto Remarketing, \"Edmunds: Down Payments for Financed Used Cars Edge "
    "Higher in Q4,\" January 3, 2025. [autoremarketing.com](https://www.autoremarketing."
    "com/subprime/edmunds-down-payments-for-financed-used-cars-edge-higher-in-q4/)",
    "experian used": "Experian, \"Special Report: Inside the Used Vehicle Finance "
    "Market,\" January 21, 2025. [experian.com](https://www.experian.com/blogs/insights/"
    "auto-special-report-inside-the-used-vehicle-finance-market/)",
    "new york fed": "Federal Reserve Bank of New York, \"Household Debt Balances "
    "Continue Steady Increase; Delinquency Transition Rates Remain Elevated for Auto "
    "and Credit Cards,\" press release, February 13, 2025. [newyorkfed.org](https://"
    "www.newyorkfed.org/newsevents/news/research/2025/20250213)",
    "cfpb": "Consumer Financial Protection Bureau, \"Data Point: Subprime Auto Loan "
    "Outcomes by Lender Type,\" September 2021, page 24. [consumerfinance.gov](https://"
    "files.consumerfinance.gov/f/documents/cfpb_subprime-auto_data-point_2021-09.pdf)",
    "prepayments": "Katcher, Li, Mezza and Ramos, \"One Month Longer, One Month Later? "
    "Prepayments in the Auto Loan Market,\" Finance and Economics Discussion Series "
    "2024-056, Federal Reserve Board, July 2024, table 4 and page 23. "
    "[doi.org](https://doi.org/10.17016/FEDS.2024.056)",
    "kbra": "KBRA, \"Auto Loan ABS Indices: December 2023,\" January 18, 2024. "
    "[kbra.com](https://www.kbra.com/publications/GKbCmmMW)",
    "repossessions": "Consumer Financial Protection Bureau, \"Repossession in Auto "
    "Finance,\" January 2025, pages 4 and 14. [consumerfinance.gov](https://files."
    "consumerfinance.gov/f/documents/cfpb_report-repossession-in-auto-finance_"
    "2025-01.pdf)",
    "ally": "Ally Financial, \"Ally Financial Reports Fourth Quarter and Full-Year 2024 "
    "Financial Results,\" press release (Form 8-K, Exhibit 99.1), January 2025. "
    "[sec.gov](https://www.sec.gov/Archives/edgar/data/40729/000119312525009950/"
    "d891549dex991.htm)",
    "bls": "U.S. Bureau of Labor Statistics, \"A Consumption Measure for Automobiles,\" "
    "Monthly Labor Review, January 2024, chart 1. [bls.gov](https://www.bls.gov/opub/mlr/"
    "2024/article/a-consumption-measure-for-automobiles.htm)",
    "iseecars": "iSeeCars, \"The Top 25 Cars That Hold Their Value Best - and the 25 "
    "Worst,\" 2025 figures. [iseecars.com](https://www.iseecars.com/cars-that-hold-their-"
    "value-study)",
    "cpi": "U.S. Bureau of Labor Statistics, Consumer Price Index for All Urban Consumers, "
    "series CPIAUCNS, December 2014 and December 2024. [fred.stlouisfed.org](https://fred."
    "stlouisfed.org/data/CPIAUCNS.txt)",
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
    p, pr, c, a = r.portfolio, r.pricing, r.champion, r.actions
    drivers = join_words(label.lower() for label in r.importance["label"].head(3))
    typical, lean = (r.redraws.loc[name, "average"]
                     for name in ("reprice_return", "loss_ratio"))
    return f"""## Summary

This project builds a model that estimates the chance an auto loan defaults
(90+ days past due) within 24 months, and uses those probabilities to find where a
lender takes more risk than it is paid for. The data is **simulated**:
{count(p['loans'])} loans worth {money(p['originations'])}, originated 2022-2024 and
tuned to published US figures.

**Main findings**

- **The model beats the credit score alone.** On 2024 loans it never saw, the
  {r.champion_name.lower()} reaches an AUC of {c['auc']:.3f}, against
  {r.benchmark['auc']:.3f} for the score. The riskiest 20% of loans hold
  {pct(r.test['top_two_decile_capture'], 0)} of all defaults. The strongest predictors
  are {drivers}.
- **Vehicle class mostly shows who buys the car.** Compacts and sedans default about
  twice as often as SUVs, but mainly because buyers with weaker credit choose them.
- **Losses are concentrated.** Expected loss is {money(p['expected_loss'])}
  ({pct(p['el_rate'])} of dollars lent). Subprime and deep subprime are
  {pct(p['subprime_share_of_originations'], 0)} of lending and
  {pct(p['subprime_share_of_expected_loss'], 0)} of that loss. A stress test sized on
  past shocks raises it by {pct(p['stress_increase'], 0)}.
- **Some loans are priced too low for their risk.** {pct(pr['reprice_share'], 0)} of
  2024 loans carried an APR more than a point below the model's break-even rate. They
  returned {signed_pct(pr['reprice_return'])} a year, against
  {signed_pct(pr['priced_return'])} for the loans above break-even, and lost
  {money(-a['reprice_profit'])}.
- **The APR ignores loan-to-value, but the risk does not.** Loans above 120% returned
  {signed_pct(pr['high_ltv_return'])} a year, against
  {signed_pct(pr['other_ltv_return'])} for all others. In
  {pct(pr['high_ltv_old_debt_share'], 0)} of them the buyer had added debt from an old
  car.
- **Falling used-car prices leave a mark.** They fell {pct(-r.price_change[2022], 0)} in the
  two years after the average 2022 loan. A model trained on 2022-2023 loans therefore
  expects too much loss on later ones, by {pct(lean - 1, 0)} on average.
- **The conclusions are not luck.** I repeated the analysis on {REDRAWS} new random
  portfolios. The model beat the credit score in {in_redraws(r, "lead_over_score > 0")},
  loans priced more than a point too low lost money in
  {in_redraws(r, "reprice_return < 0")} ({signed_pct(typical)} a year on average), and loans
  above 120% loan-to-value always earned less than the rest (section 12).

**What I would recommend**

1. Compare every APR with the model's break-even APR, and reprice loans that are more
   than a point short.
2. Raise the APR with loan-to-value, or require more money down above 120%.
3. Call any borrower who pays late in the first six months.
"""


def data_section(r):
    p = r.portfolio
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
(`src/generate_data.py`, random seed {config.RANDOM_SEED}). It has five linked tables:
borrowers, vehicles, loans, monthly payments, and recoveries on the
{count(p['defaults'])} loans that defaulted. `docs/data_dictionary.md` defines every
column, and `python run_pipeline.py` rebuilds the data and every result in this report.

**Portfolio at a glance:** {count(p['loans'])} loans, average loan
{money(p['avg_loan'])}, average credit score {p['avg_credit_score']:.0f}, average APR
{pct(p['avg_apr'])}, 24-month default rate {pct(p['default_rate'])}.

**How the simulation works**

- Credit scores follow the published share of auto loans in each credit tier
  {cite('experian')}. Borrowers with more income and a longer credit history tend to
  score higher.
- Every buyer has a type of car and a budget. The lender caps the new payment at
  {pct(config.MAX_PTI, 0)} and total debt at {pct(config.MAX_DTI, 0)} of gross monthly
  income. Buyers who cannot afford the car they want settle for an older one. Weaker credit
  goes with smaller budgets, so these buyers choose used cars, compacts and sedans more
  often.
- Vehicle class has no effect of its own on default, but some classes lose value faster.
- The loan covers the price, sales tax, fees and any debt left on a traded-in car, less
  the down payment. The share of buyers who trade in a car, and how much they still owe
  on it, follow a study by the CFPB {cite('negative equity')}.
- APRs start from published averages by credit tier for new and used cars
  {cite('experian rates')}, then vary with loan length and origination year. Some
  new-car loans carry a 0% promotional rate, and the carmaker pays the lender the
  interest it gives up. Borrowers with thin credit files have no score, so they are
  priced as near prime.
- Each month a loan can stay current, fall 30, 60 or 90+ days behind, catch up, or be
  paid off early. Income shocks such as a job loss and negative equity push loans toward
  default, plus random noise that no model can see.
- Used-car prices follow the monthly index of the Bureau of Labor Statistics
  {cite('used car prices')}. They peaked in 2022, so used-car buyers paid more that year and
  saw their cars lose value faster than anyone expected.
- Some application fields are missing, as they would be in real data.

Before modeling, `src/validate.py` checks keys, value ranges, the loan payment
formula, gaps in payment histories, that every payment reconciles with the balance
and that every default has a recovery record.

**Is it realistic?** I tuned the simulation until loan sizes, down payments, rates, late
payments, early payoffs and recoveries came close to published US figures. Appendix A
shows the comparison.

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
    guide = r.tables["depreciation_guide"].set_index("vehicle_class")
    suv, electric = guide.loc["SUV"], guide.loc["Electric"]
    return f"""## 3. Feature engineering

{table(["Feature", "Definition", "Why it matters"], features)}

The two depreciation features combine each loan's amortization schedule with a small
residual value guide that I built from published studies (appendix A). In that guide a
new SUV loses {pct(suv['year_1'], 0)} of its value in the first year and
{pct(suv['years_2_to_7'], 0)} in each of the next six. A new electric car loses
{pct(electric['year_1'], 0)} and {pct(electric['years_2_to_7'], 0)}. These figures are
adjusted for inflation but loan balances are not, so I add {pct(config.INFLATION, 0)} a
year back when I project what a car will be worth.

The final models use {len(NUMERIC_FEATURES)} numeric and
{len(CATEGORICAL_FEATURES)} categorical features. I left some out on purpose:

- **Age**, because it is protected under the Equal Credit Opportunity Act.
- **Credit history length and first-time buyer**, because they move with age and made
  almost no difference to the model's accuracy (section 11).
- **APR**, because the lender sets it from its own view of risk, so using it to
  predict risk would be circular.
- **Vehicle class and new or used**, because the depreciation rate is calculated from
  the class and age of the car. With all of them in the model, a regression could not
  tell their effects apart.
- **Mileage and trade-in**, because mileage follows the age of the car, and a trade-in
  matters through the loan-to-value.
- **Down payment %, loan amount and projected LTV at month 24**, because they
  duplicated other features. The largest variance inflation factor left is
  {r.tables['vif']['vif'].max():.1f}.
"""


def exploration_section(r):
    pti, ltv = r.heat_pti, r.heat_ltv
    vintage = r.tables["segment_vintage"].set_index("vintage")["default_rate"]
    underwater = r.vehicles["avg_months_underwater"]
    worst, best = underwater.idxmax(), underwater.idxmin()
    terms = r.tables["segment_term_months"].set_index("term_months")
    trade_ins = r.tables["segment_trade_in"].set_index("trade_in")
    owed, equity = trade_ins.loc["Negative equity"], trade_ins.loc["Positive equity"]
    prime = r.tables["tier_by_trade_in"].set_index(["credit_tier", "trade_in"]).loc[
        "Prime", "default_rate"]
    return f"""## 4. Exploring the data

{figure("default_by_group")}

Credit tier separates risk far better than borrower segment or vehicle class. But there
is a lot of variation inside each tier. Among prime borrowers, the default rate is
{pct(pti.loc['Prime', 'under 8%'])} when the payment is under 8% of income and
{pct(pti.loc['Prime', '16%+'])} when it is 16% or more. For subprime borrowers,
a loan-to-value of 120% or more goes with a
{pct(ltv.loc['Subprime', '120%+'], 0)} default rate, compared with
{pct(ltv.loc['Subprime', '95-110%'], 0)} at 95-110%.

{figure("risk_heatmaps")}

{vehicle_text(r)}

**Negative equity.** In the first years a car loses value faster than an ordinary loan
pays down. On average, {worst.lower()} loans are projected to be underwater for
{underwater[worst]:.0f} months, against {underwater[best]:.0f} months for
{best.lower()} loans.

Some buyers start out behind. {pct(owed['loans'] / r.portfolio['loans'], 0)} still owed
more on their old car than it was worth, and added the difference to the new loan.
{pct(owed['default_rate'])} of them defaulted, against {pct(equity['default_rate'])} of
buyers whose old car was worth more than the debt on it. Weaker credit is only part of the
reason, because the gap is also there among prime borrowers alone
({pct(prime['Negative equity'])} against {pct(prime['Positive equity'])}). The old debt
also raises the loan-to-value, to {pct(owed['avg_ltv'], 0)} on average against
{pct(equity['avg_ltv'], 0)}.

{figure("negative_equity")}

**Loan length.** Longer loans default more often:
{pct(terms.loc[84, 'default_rate'])} of 84-month loans against
{pct(terms.loc[36, 'default_rate'])} of 36-month loans. Length is only part of the
reason, because borrowers with better credit choose shorter loans (average score
{terms.loc[36, 'avg_score']:.0f} at 36 months, {terms.loc[84, 'avg_score']:.0f} at 84).

**Vintages.** Two years after the average 2022 loan was made, used-car prices were
{pct(-r.price_change[2022], 0)} lower. After a 2023 loan they fell
{pct(-r.price_change[2023], 0)}, and after a 2024 loan they did not change
{cite('used car prices')}. So people who bought a used car in 2022 more often ended up owing
more than it was worth, and that raises default. The 2022, 2023 and 2024 vintages defaulted
at {pct(vintage.loc[2022])}, {pct(vintage.loc[2023])} and {pct(vintage.loc[2024])}. In one
portfolio those differences could be chance (chi-square test, p =
{r.portfolio['vintage_p_value']:.2f}). Averaged over the {REDRAWS} redraws of section 12,
they follow the prices: the earlier the loan, the more defaults (Figure 4).

{figure("vintage_curves")}
"""


def vehicle_text(r):
    """Do some vehicle classes default more, or do riskier borrowers buy them?"""
    vehicles = r.vehicles.sort_values("default_rate", ascending=False)
    rows = [[row.Index, f"{row.avg_score:.0f}", pct(row.default_rate),
             pct(row.rate_from_tier)] for row in vehicles.itertuples()]
    gap = (vehicles["default_rate"] - vehicles["rate_from_tier"]).abs().max()
    return f"""**Vehicle class looks like a driver of default, but it mostly shows who buys
the car.** Compacts and sedans default about twice as often as SUVs, but their buyers
have the lowest credit scores. To separate the two, I gave every loan the average default
rate of its credit tier (last column). The borrowers' tiers alone reproduce every class's
default rate to within {gap * 100:.1f} points:

{table(["Vehicle class", "Average credit score", "Default rate",
        "Rate expected from credit tier"], rows)}

What the vehicle does change is how much is lost after a default (section 8)."""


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
into training.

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
    lean = r.redraws.loc["default_rate_error", "average"]
    here = r.redraws["here"]
    rows = []
    for name, m in test["models"].items():
        rows.append([name, f"{m['auc']:.3f}",
                     f"{m['auc_ci_low']:.3f}-{m['auc_ci_high']:.3f}",
                     f"{m['ks']:.3f}", f"{m['pr_auc']:.3f}", f"{m['brier']:.4f}"])
    versus_forest, versus_score = (
        "{:.3f} to {:.3f}".format(*test["champion_vs"][name])
        for name in ("Random Forest", "Credit score only"))
    return f"""## 6. Results on 2024 loans

{table(["Model", "AUC", "95% CI", "KS", "PR-AUC", "Brier"], rows)}

The logistic regression beats the credit score by {here['lead_over_score']:.3f} (95%
bootstrap interval {versus_score}). The interval just includes zero, so this test set alone
does not settle it, but the model also won in {in_redraws(r, "lead_over_score > 0")} new
portfolios of section 12. It beats the random forest by {here['lead_over_forest']:.3f}
({versus_forest}). The forest was at a disadvantage, though: I simulated risk mostly as a
sum of separate effects, which suits a logistic regression. On real loans the order could
reverse.

{figure("roc_pr_curves")}

Precision looks low because only {pct(c['actual_rate'])} of loans default:
even a good model flags many borrowers who end up paying.

**Calibration.** The average predicted probability is
{pct(c['mean_predicted'])} against an actual rate of {pct(c['actual_rate'])}. With
{count(r.training['test_loans'])} loans the margin of error is
{test['calibration_margin'] * 100:.1f} points, so the model predicts too much default. It
learned from 2022-2023 loans, when falling used-car prices pushed defaults up. This test
set was also lucky: in the redraws of section 12 the model predicts only
{lean * 100:.1f} points too much on average. The borrowers themselves did not change: the
score distribution barely moved (population stability index {test['psi']:.3f}; under 0.10 is
considered stable).

**Ranking power.** The riskiest 10% of loans default at
{pct(test['top_decile_rate'])} and contain
{pct(test['top_decile_capture'], 0)} of all defaults. The safest half default at
{pct(test['bottom_half_rate'])}.

**As a review flag.** Suppose loans with a predicted probability of at least
{pct(cut['flag_cutoff'])} (the KS-optimal point on training data) go to manual
review. That flags {pct(cut['flag_rate'], 0)} of loans, catches
{pct(cut['recall'], 0)} of defaults, and is right {pct(cut['precision'], 0)} of
the time.

{figure("calibration")}
"""


def predictor_section(r):
    rows = [[row.label, f"{row.odds_ratio:.2f}",
             f"{row.ci_low:.2f}-{row.ci_high:.2f}",
             "<0.001" if row.p_value < 0.001 else f"{row.p_value:.3f}",
             f"{row.average:.2f}"]
            for row in r.odds.itertuples()]
    odds = r.tables["odds_ratios"].set_index("term")["odds_ratio"]
    tested = len(odds)
    unusual = [f"\"{row.label.split(' (')[0]}\" ({row.odds_ratio:.2f} here, "
               f"{row.average:.2f} on average)"
               for row in r.odds[~r.odds["typical"]].itertuples()]
    verdict = ("Every effect here falls within the range of those redraws."
               if not unusual else
               "Most effects fall within the range of those redraws, but not "
               f"{join_words(unusual)}: a small p-value does not mean the size is right.")
    first, *others = r.importance["label"].str.lower().head(3)
    forest = r.tables["importance_forest"]["label"].str.lower().iloc[1:3]
    runners_up = f"{join_words(others)} in both"
    if set(others) != set(forest):
        runners_up = (f"{join_words(others)} in the logistic regression, and "
                      f"{join_words(forest)} in the forest")
    pti_p_value = r.tables["odds_ratios"].set_index("term").loc["pti_ratio", "p_value"]
    return f"""## 7. What predicts default

Permutation importance measures how much AUC drops when one feature is shuffled. I
measured it on loans the model had not seen, the five held-out folds and the 2024
vintage, and averaged the six results. One group alone has too few defaults to rank
the smaller effects.

{first.capitalize()} matters most by far in both models. Next come {runners_up}. The black
lines of the smaller effects overlap, so their exact order is uncertain.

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
{REDRAWS} new random portfolios (section 12). {verdict}

Of the features I engineered, LTV and DTI add to the credit score. PTI is not significant
here (p = {pti_p_value:.2f}), partly because it shares the monthly payment with DTI, but
its odds ratio was above 1 in {in_redraws(r, "odds_pti_ratio > 1")} redraws. The
depreciation rate adds almost nothing: its odds ratio is {odds['depreciation_rate']:.2f}
here and averages {r.redraws.loc['odds_depreciation_rate', 'average']:.2f} in the redraws.
The car matters more after a default, when it decides how much the lender gets back
(section 8).
"""


def loss_section(r):
    p, vehicles = r.portfolio, r.vehicles.sort_values("lgd", ascending=False)
    lgd_rows = [[row.Index, pct(row.ltv, 0), pct(row.ltv_at_default, 0), pct(row.lgd, 0)]
                for row in vehicles.itertuples()]
    electric, pickup = vehicles.loc["Electric"], vehicles.loc["Pickup"]
    backtest = [[row.credit_tier, count(row.loans), pct(row.predicted_default),
                 pct(row.actual_default), money(row.predicted_loss),
                 money(row.actual_loss)]
                for row in r.tables["backtest_by_tier"].itertuples()]
    low, high = p["test_actual_loss_interval"]
    subprime = r.tables["stress_test"].set_index("credit_tier").loc["Subprime"]
    return f"""## 8. Expected loss

Expected loss = PD x LGD x EAD, estimated from training-vintage defaults only:

- **PD** (probability of default) comes from the model.
- **EAD** (exposure at default) is the scheduled balance after
  {p['payments_before_default']} payments, the median number made before default.
- **LGD** (loss given default) is the share of that balance not recovered after the
  auction and {money(config.REPO_COSTS)} of repossession fees. In 2022-2023 the auctions
  brought in {pct(p['auction_share_of_value'], 0)} of what the cars were worth that month,
  counting cars that were never found as zero. I apply that share to the value each car
  should have by the time of default. Comparing with the value in the same month keeps the
  fall in used-car prices out of the estimate. If a car sells for more than the debt and
  fees, the surplus belongs to the borrower, not the lender.

{table(["Vehicle class", "LTV at origination", "Expected LTV at default",
        "Average LGD"], lgd_rows)}

Here the depreciation rate matters. Electric-car loans start with a low LTV, but the cars
lose value so fast that these loans end up with the highest one. So if a typical
electric-car loan defaults, the lender expects to lose {pct(electric['lgd'], 0)} of the
balance, against {pct(pickup['lgd'], 0)} on a typical pickup loan.

Across the portfolio, expected loss is {money(p['expected_loss'])}
({pct(p['el_rate'], 2)} of dollars lent).

**Back-test.** For the 2024 loans the method predicted
{money(p['test_predicted_loss'])} of losses, and {money(p['test_actual_loss'])} actually
occurred. The prediction is within the margin of error (95% interval for the actual
figure: {money(low)} to {money(high)}). Section 12 shows that the method usually predicts
too much, for the same reason as in section 6: it learned from riskier years.

{table(["Credit tier", "Loans", "Predicted default", "Actual default",
        "Predicted loss", "Actual loss"], backtest)}

**Stress test.** I sized the stress case on two real shocks. Between the end of 2006 and
early 2009, the share of US auto-loan balances at least 30 days late rose from 3.42% to
4.57%, which is 35% higher odds {cite('federal reserve')}. During 2022, wholesale
used-car prices fell 14.9%, the largest yearly drop in the index's history up to then
{cite('cox')}. So I raised every loan's odds of default by
{pct(config.STRESS_ODDS_MULTIPLIER - 1, 0)} and cut auction proceeds by
{pct(config.STRESS_PRICE_SHOCK, 0)}, both at once. Expected loss rises from
{money(p['stress_base_el'])} to {money(p['stress_el'])}
(+{pct(p['stress_increase'], 0)}), and the subprime loss rate from
{pct(subprime['base_el_rate'])} to {pct(subprime['stressed_el_rate'])}. This assumes that
defaults rise in step with late payments.
"""


def pricing_section(r):
    return "\n\n".join([
        return_text(r), break_even_text(r), example_table(r), pricing_result_text(r),
        new_car_text(r), ltv_text(r), cutoff_text(r)])


def return_text(r):
    rows = [[name, count(row.loans), pct(row.default_rate),
             pct(row.share_of_originations, 0), pct(row.share_of_expected_loss, 0),
             pct(row.avg_apr), signed_pct(row.annual_return)]
            for name, row in r.tiers.iterrows()]
    returns, subprime = r.tiers["annual_return"], r.tiers.loc["Subprime"]
    deep = r.tiers.loc["Deep Subprime"]
    prime = bands_for_tier(r, "Prime")
    first, last = prime.iloc[0], prime.iloc[-1]
    return f"""## 9. Pricing

Return here is realized 24-month profit (interest collected minus funding at
{pct(config.COST_OF_FUNDS)}, servicing, fees and losses) per year of average
balance.

{table(["Credit tier", "Loans", "Default rate", "Share of dollars lent",
        "Share of expected loss", "Avg APR", "Annual return"], rows)}

Subprime loans carry a large share of the loss but still returned
{signed_pct(returns['Subprime'])} a year, against {signed_pct(returns['Prime'])} for prime
loans, because APRs averaging {pct(subprime['avg_apr'])} more than cover it. That works less
well one tier down: {pct(deep['default_rate'], 0)} of deep subprime loans defaulted, so an
average APR of {pct(deep['avg_apr'])} left a return of only
{signed_pct(returns['Deep Subprime'])}. Super prime loans earned
{signed_pct(returns['Super Prime'])}: competitive rates leave almost no margin over the
cost of funds.

Tier alone hides risk, though. Within prime, loans in model band {first['risk_band']}
returned {signed_pct(first['annual_return'])} a year, while band {last['risk_band']}
returned {signed_pct(last['annual_return'])}, although both were priced as "prime".

{figure("return_by_tier_band")}"""


def break_even_text(r):
    factor = r.pricing["payoff_factor"]
    return f"""### Is each loan priced for its risk?

For every loan I solved for the APR at which expected profit is zero:

```
break-even APR = funding + servicing + (expected loss + origination cost) / balance
```

My cost assumptions are {pct(config.COST_OF_FUNDS)} a year for funding,
{pct(config.SERVICING_COST, 2)} of the balance a year for servicing and
{money(config.ORIGINATION_COST)} to book a loan. The balance is measured in
dollar-years ($1 owed for one year). It allows for defaults that stop paying partway
through, and for early payoffs, which cut the average balance by
{pct(1 - factor['New'], 0)} on new cars and {pct(1 - factor['Used'], 0)} on used ones.
Loans with a 0% promotional APR are judged at the rate the lender actually earns after the
carmaker's subsidy."""


def example_table(r):
    """Two loans side by side, so the pricing math can be followed by hand."""
    low, high = (row for _, row in r.tables["example_pair"].iterrows())
    rows = [
        ["Credit score", f"{low['credit_score']:.0f}", f"{high['credit_score']:.0f}"],
        ["Loan", *[f"{money(x['loan_amount'])} {x['vehicle_class']}, "
                   f"{x['term_months']} months" for x in (low, high)]],
        ["Loan-to-value", pct(low["ltv"], 0), pct(high["ltv"], 0)],
        ["Payment-to-income", pct(low["pti_ratio"], 0), pct(high["pti_ratio"], 0)],
        ["Debt-to-income", pct(low["dti_ratio"], 0), pct(high["dti_ratio"], 0)],
        ["PD", pct(low["pd"]), pct(high["pd"])],
        ["LGD", pct(low["lgd"]), pct(high["lgd"])],
        ["EAD", f"${low['ead']:,.0f}", f"${high['ead']:,.0f}"],
        ["Expected loss (PD x LGD x EAD)", f"${low['expected_loss']:,.0f}",
         f"${high['expected_loss']:,.0f}"],
        ["Break-even APR", pct(low["break_even_apr"]), pct(high["break_even_apr"])],
        ["APR charged", pct(low["apr"]), pct(high["apr"])],
        ["APR minus break-even", signed_pct(low["apr"] - low["break_even_apr"]),
         signed_pct(high["apr"] - high["break_even_apr"])],
    ]
    return f"""**Example.** These two 2024 loans look alike to the lender: prime borrowers
with nearly the same credit score, a new car and nearly the same rate. The model also sees
that Loan B has less collateral behind it, and that its payment takes
{pct(high['pti_ratio'], 0)} of the borrower's income, against {pct(low['pti_ratio'], 0)}
for Loan A:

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


def pricing_result_text(r):
    pr, a = r.pricing, r.actions
    groups = r.tables["pricing_test"]
    rows = [[row.group, count(row.loans), pct(row.avg_apr),
             pct(row.avg_break_even_apr), pct(row.default_rate),
             return_with_interval(row)] for row in groups.itertuples()]
    _, just_below, far_below = (row for _, row in groups.iterrows())
    low, high = pr["reprice_return_interval"]
    lowest = r.tables["return_by_margin"].iloc[0]
    return f"""**Results.** The 2024 loans played no part in building the model:

{table(["APR", "Loans", "Avg APR", "Break-even APR", "Default rate",
        "Annual return (95% interval)"], rows)}

{pct(pr['underpriced_share'], 0)} of the loans were priced below break-even, and as a group
they lost money. The size of the gap matters. Loans up to a point short came out about even
({signed_pct(just_below['annual_return'])} a year). The {count(pr['reprice_loans'])} loans
that were more than a point short returned {signed_pct(far_below['annual_return'])}, and
{pct(far_below['default_rate'], 0)} of them defaulted. They lost
{money(-a['reprice_profit'])}, most of the money lost on underpriced loans, so they are the
ones to fix first.

**How sure is that?** Only {count(far_below['loans'] * far_below['default_rate'])} of these
loans defaulted, so luck plays a large part. The interval runs from {signed_pct(low)} to
{signed_pct(high)} a year. That is far below the {signed_pct(pr['priced_return'])} of the
loans above break-even, but this portfolio alone cannot prove a loss. The {REDRAWS} new
portfolios of section 12 can: these loans lost money in
{in_redraws(r, "reprice_return < 0")}.

**A higher rate is not always the answer.** At the break-even APR, the average payment on
those {count(pr['reprice_loans'])} loans goes from {money(a['payment_now'])} to
{money(a['payment_at_break_even'])} a month. That is harder to pay, so the model's average
PD rises from {pct(a['pd_now'])} to {pct(a['pd_at_break_even'])}, and
{count(a['over_limit'])} of the loans would break the lender's own limits on payments, debt
or rates (it charges at most {pct(config.MAX_APR)}). Those borrowers need a bigger down
payment or a smaller loan. If neither is possible, the lender should decline. Some of the
others would find a cheaper offer elsewhere, which I do not model.

**Can the break-even rate be trusted?** Realized returns rise steadily with the gap
between a loan's APR and its break-even APR, and land close to what the model expected. The
exception is the lowest group, which did better than expected here
({signed_pct(lowest['annual_return'])} instead of {signed_pct(lowest['expected_return'])}).
The model usually predicts a little too much loss (section 12), so a loan just below
break-even may be priced well enough. That is one more reason to act only on gaps of more
than a point.

{figure("return_by_margin")}"""


def new_car_text(r):
    pr = r.pricing
    loans = r.tables["pricing_by_condition"].set_index("condition")["loans"]
    share = underpriced_grid(r)["New"]
    return f"""**Most underpriced loans are for new cars.** New cars are
{pct(loans['New'] / loans.sum(), 0)} of the 2024 loans, but
{pct(pr['new_share_of_underpriced'], 0)} of those below break-even. New-car rates are so
competitive that a little extra risk wipes out the margin:
{pct(share['Super Prime'], 0)} of super prime new-car loans are below break-even, and
{pct(share['Prime'], 0)} of prime ones."""


def ltv_text(r):
    pr = r.pricing
    return f"""**The APR ignores loan-to-value.** The simulated lender sets rates by
credit tier, term, year, and new or used. Loan-to-value is not on that list, and it
shows. The average APR rises a little with it, but only because more of the loans with a
high loan-to-value are for used cars:

{figure("ltv_pricing")}

Across all tiers and years, the {count(pr['high_ltv_loans'])} loans above 120% returned
{signed_pct(pr['high_ltv_return'])} a year, against
{signed_pct(pr['other_ltv_return'])} for the rest. In
{pct(pr['high_ltv_old_debt_share'], 0)} of them the buyer had added debt from an old car. I
built the lender this way, so the lesson is that the method can find such a gap, not that
real lenders leave one."""


def cutoff_text(r):
    cut, lost = r.cutoff, -r.actions["reprice_profit"]
    return f"""**Should the lender simply decline risky loans?** I picked the most
profitable cutoff on 2022-2023 loans (approve if PD is at most
{pct(cut['best_cutoff'], 0)}) and applied it to 2024. It declines
{count(cut['test_declined'])} loans and lowers profit by {money(-cut['test_gain'])}, because
the high interest on those loans more than covers their losses. Even the best cutoff picked
in hindsight adds less ({money(cut['best_gain_with_hindsight'])}) than the
{money(lost)} that the badly priced loans lost, and that is also true in
{in_redraws(r, "-reprice_profit > best_cutoff_gain")} redraws. So the main lever is the
price, not the approval. One caveat: every loan in this data was approved by the original
lender, so I cannot say how declined applicants would have performed (reject inference)."""


def early_section(r):
    e, a = r.early, r.actions
    low, high = e["auc_gain"]
    rates = r.tables["roll_rates"].set_index("from")
    late_30, late_60 = rates.loc["30 DPD"], rates.loc["60 DPD"]
    return f"""## 10. After a loan is booked: early warning

**Monthly roll rates** show where a loan goes the next month:

{table(["From", "Current", "30 days late", "60 days late", "90+ (default)", "Paid off"],
       [[name.replace("DPD", "days late")] + [pct(v) for v in row]
        for name, row in rates.iterrows()])}

At 30 days late, {pct(late_30['Current'], 0)} of borrowers catch up by the next month. At
60 days only {pct(late_60['Current'], 0)} do, and {pct(late_60['90+ (default)'], 0)}
default. So the time to act is the first missed payment.

**Early-warning model.** This second model (a
{r.training['early_champion_name'].lower()}, tuned the same way) adds three features from
months 1-6 (number of late months, worst delinquency and share of payments made) and
predicts default in months 7-24. It only uses loans still open after month 6, so no
outcome leaks into the features. On the {count(e['loans'])} such loans from 2024, AUC
improves from {e['origination']['auc']:.3f} with the origination score to
{e['early']['auc']:.3f} (95% interval for the gain: {low:.3f} to {high:.3f}). It also
improved in {in_redraws(r, "early_warning_gain > 0")} redraws of section 12.

**A simple rule works too.** {pct(e['flagged_share'], 0)} of these loans had at least one
late payment in the first six months. {pct(e['flagged_default_rate'], 0)} of them went on
to default, against {pct(e['clean_default_rate'], 0)} of the others. They account for
{pct(e['flagged_capture'], 0)} of later defaults, which cost
{money(a['late_payer_loss'])}. If phone calls prevented one in ten of those defaults, they
would save about ${a['late_payer_loss'] / 10 / a['late_payers']:,.0f} for each of the
{count(a['late_payers'])} borrowers called.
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
    return f"""## 11. Fair-lending check

Leaving age out of the model does not guarantee fair treatment, because other
features can move with age. Regulation B allows age in a sound scoring model but
does not allow it to count against applicants aged 62 or older {cite('regulation b')}.

**Features tied to age.** I removed credit history length (correlation
{tied['credit_history_years']:.2f} with age) and the first-time buyer flag
({tied['first_time_buyer']:.2f}). Cross-validated AUC was {fair['auc_without']:.3f}
without them and {fair['auc_with']:.3f} with them, so almost nothing was lost. "Retired"
({tied['retired']:.2f}) stays as an employment type, because a lender needs to know how
steady the income is. The accuracy check below shows that it does not make the model
overstate the risk of older borrowers.

**Results by age**, on all {count(ages['loans'].sum())} loans. The impact ratio in
parentheses is a band's share with the better outcome (not reviewed, not repriced)
divided by the best band's share:

{table(["Age", "Loans", "Predicted default", "Actual default", "Approved",
        "Sent to review", "Repriced"], rows)}

- **Accuracy.** In every band the prediction is within the margin of error of the
  actual rate, so the model does not overstate risk for any age group.
- **Approval.** At the cutoff from section 9, at least
  {pct(ages['approved'].min())} of every band is approved.
- **Review.** The review flag from section 6 would catch
  {pct(1 - young['not_reviewed'], 0)} of borrowers under 25 but
  {pct(1 - old['not_reviewed'], 0)} of those 62 or older. The impact ratio for the
  {join_words(low['age_band'])} bands is below 0.80, the "four-fifths" line borrowed
  from employment law {cite('four-fifths')}. The gap reflects real differences in default
  rates in this data, but a lender would still have to show the rule is necessary and look
  for a less one-sided alternative.
- **Repricing.** Raising the APR on loans more than a point below break-even reaches
  {pct(1 - ages['not_repriced'].max(), 0)} to {pct(1 - ages['not_repriced'].min(), 0)} of
  every band. Repricing every loan below break-even would be less even:
  {pct(1 - old['not_underpriced'], 0)} of borrowers 62 or older against
  {pct(1 - young['not_underpriced'], 0)} of those under 25, because older borrowers hold
  more super prime loans with thin margins.

Age is the only protected trait in the data, so race and sex could not be tested.
"""


def robustness_section(r):
    loss, error, auc, gap, lost, over = (r.redraws.loc[name] for name in (
        "loss_ratio", "default_rate_error", "auc", "reprice_return", "reprice_profit",
        "over_limit_share"))
    steady = r.steady
    return f"""## 12. How sure are these results?

### New random portfolios

Everything above comes from one random portfolio, so some of it could be luck. A real
lender cannot rerun history, but a simulation can. I created {REDRAWS} more portfolios
with new random seeds, refit both models with the same settings and recomputed the
main results:

{table(["Result", "This report", f"Average of {REDRAWS} redraws", "Lowest to highest"],
       redraw_rows(r).values())}

**The conclusions hold.** The model ranked loans better than the credit score alone in
{in_redraws(r, "lead_over_score > 0")} portfolios, and better than the random forest in
{in_redraws(r, "lead_over_forest > 0")}. Loans priced more than a point below break-even
lost money in {in_redraws(r, "reprice_return < 0")}, and loans above 120% loan-to-value
always earned less than the rest. The AUCs range from {auc['lowest']:.3f}
to {auc['highest']:.3f}. That spread is about as wide as the bootstrap interval in
section 6, so the interval was a fair measure of luck.

{figure("redraw_returns")}

**The pricing loss is probably larger than it looks here.** Loans more than a point below
break-even returned {signed_pct(gap['here'])} a year in this portfolio. Their average in the
redraws, {signed_pct(gap['average'])}, is the better estimate. In dollars that is
{money(-lost['average'])} instead of {money(-lost['here'])}. At the break-even APR,
{pct(over['average'], 0)} of those loans would break the lender's limits, close to the
{pct(over['here'], 0)} here.

**The model leans high, and falling used-car prices are the reason.** On average it
predicted {pct(loss['average'] - 1, 0)} too much loss and
{error['average'] * 100:.1f} points too much default. It learned from 2022-2023 loans,
whose cars lost value faster than usual. To test that reason, I ran the same {REDRAWS}
redraws again with used-car prices that only rise with inflation. All three vintages then
defaulted at about {pct(steady['default_2024'])}, and the average error shrank to
{pct(abs(steady['loss_ratio'] - 1), 0)} of the loss and
{abs(steady['default_rate_error']) * 100:.1f} points of default. A real lender faces the
same problem whenever conditions change. The error is on the safe side for reserves, but it
also makes some loans look more underpriced than they are.

{hindsight_text(r)}

{funding_text(r)}

{design_text(r)}
"""


def hindsight_text(r):
    here, average = r.redraws["here"], r.redraws["average"]
    defaults = r.training["train_loans"] * r.training["train_default_rate"]
    return f"""### Only what a lender knew in January 2024

The tests above look ahead: the model learned from defaults that nobody could have seen
yet when the 2024 loans were made. In January 2024 only
{count(here['known_defaults'])} of the {count(defaults)} training defaults had happened. I
refit everything on that history, and scaled the probabilities up because young loans have
not had time to default. The AUC on 2024 loans is {here['known_auc']:.3f} instead of
{here['auc']:.3f}. This version puts {pct(here['known_reprice_share'], 0)} of the loans
more than a point below break-even. They returned
{signed_pct(here['known_reprice_return'])} a year, and lost money in
{in_redraws(r, "known_reprice_return < 0")} redraws. So the pricing check does not depend on
hindsight. Nor does the loss forecast: in the redraws it is
{pct(average['known_loss_ratio'] - 1, 0)} too high on average, the same as with the full
history."""


def funding_text(r):
    funding = r.tables["funding_sensitivity"]
    new_cars = r.tables["pricing_by_condition"].set_index("condition")["loans"]
    rows = [[pct(row.cost_of_funds), pct(row.underpriced_share),
             pct(row.new_car_share, 0), return_with_interval(row),
             signed_pct(row.priced_return)] for row in funding.itertuples()]
    return f"""### Other funding costs

The {pct(config.COST_OF_FUNDS)} funding rate is my assumption. In 2024 US banks as a whole
paid 2.61% to fund their earning assets, and banks that focus on consumer loans paid 3.84%
{cite('fdic')}. I repeated the 2024 pricing test with rates on both sides:

{table(["Funding cost", "Loans below break-even", "Of those, new cars",
        "Return, below (95% interval)", "Return, above"], rows)}

The share of loans below break-even moves a lot, so it should never be quoted without its
assumption. The pattern is steadier. At every rate these loans lost money as a group, while
the others earned more than {pct(funding['priced_return'].min(), 0)}. New cars are only
{pct(new_cars['New'] / new_cars.sum(), 0)} of the 2024 loans but at least
{pct(funding['new_car_share'].min(), 0)} of the underpriced ones."""


def design_text(r):
    """Would the model rank loans as well if it had been built differently?"""
    here, average = r.redraws["here"], r.redraws["average"]
    gain = average["auc"] - average["auc_dollar_amounts"]
    return f"""### Do the features I built help?

With only the fields on the application, the AUC on 2024 loans is
{here['auc_plain']:.3f}. Adding raw dollar amounts (income, loan, payment, other debt and
car value) gives {here['auc_dollar_amounts']:.3f}, and using my ratios and depreciation
features instead gives {here['auc']:.3f}. My features beat the dollar amounts
in {in_redraws(r, "auc > auc_dollar_amounts")} redraws, but by only {gain:.3f} on average.
Their real advantage is that a ratio is easier to explain, and to set a limit on, than five
dollar amounts."""


def closing_section(r):
    p, pr, a = r.portfolio, r.pricing, r.actions
    pti = r.heat_pti.loc["Prime"]
    ltv = r.tables["return_by_ltv"].set_index("ltv_band")["annual_return"]
    by_ltv = r.tables["return_by_tier_ltv"]
    prime = by_ltv[by_ltv["credit_tier"] == "Prime"].set_index("ltv_band")
    vintages = r.tables["segment_vintage"].set_index("vintage")
    underpriced = vintages["underpriced_share"]
    all_years = (underpriced * vintages["loans"]).sum() / p["loans"]
    late_60 = r.tables["roll_rates"].set_index("from").loc["60 DPD"]
    return f"""## 13. Power BI dashboard

`dashboard/AutoLoanRisk.pbip` has three pages, each with vintage, condition and
vehicle class filters:

- **Portfolio Overview** - default rate by credit tier, borrower segment and vehicle
  class.
- **Risk Drivers** - default rate by payment-to-income and loan-to-value, and
  predicted versus actual defaults on the 2024 loans.
- **Loss and Pricing** - return by tier and risk band, expected loss, and how many loans
  are more than a point below break-even and what they earned.

{figure("dashboard_overview")}

The pages cover all three years until a vintage is chosen, so the pricing page counts
{pct(all_years, 0)} of loans as underpriced, against {pct(underpriced[2024], 0)} for
2024 alone. I assume the same {pct(config.COST_OF_FUNDS)} funding cost in every year, and
APRs were lower in 2022, when {pct(underpriced[2022], 0)} of loans fell short.

## 14. Recommendations

1. **Price on risk within tiers.** Compare every APR with the loan's break-even APR
   before booking. Where it is more than a point short, reprice the loan, require more
   money down or decline. In 2024 that was {count(pr['reprice_loans'])} loans, which lost
   {money(-a['reprice_profit'])}. Document the reason for each change (section 11).
2. **Charge for loan-to-value.** For prime loans the break-even APR rises from
   {pct(prime.loc['under 95%', 'avg_break_even_apr'])} below 95% LTV to
   {pct(prime.loc['120%+', 'avg_break_even_apr'])} above 120%, but the lender does not
   charge for that. Raise the APR by a similar amount, or require more money down above
   120%. Start with buyers who add debt from an old car: they are
   {pct(pr['high_ltv_old_debt_share'], 0)} of the loans above 120%. A lower cap would turn
   away good business: at 110-120% loans still returned {signed_pct(ltv['110-120%'])} a
   year.
3. **Watch payment size.** Treat PTI of 16% or more as a manual review trigger,
   even for prime borrowers. Their default rate is {pct(pti['16%+'])}, against
   {pct(pti['under 8%'])} when the payment is under 8% of income.
4. **Act on the first late payment.** Call borrowers at 30 days, because at 60 days only
   {pct(late_60['Current'], 0)} catch up by the next month. Among the 2024 loans, borrowers
   who paid late in the first six months went on to cost {money(a['late_payer_loss'])}.
5. **Plan for stress.** Reserves cover expected losses. Hold enough capital on top
   to absorb the {money(p['stress_el'] - p['stress_base_el'])} that the stress case adds.
   Banks must reserve for the whole loan term {cite('allowances')}, so a real reserve
   would be higher than my 24-month figure.
6. **Monitor the model.** It usually predicts too much loss, because it learned from
   years when used-car prices were falling. Check calibration and the population stability
   index on each new vintage, and refit when either one drifts.

## 15. Limitations and next steps

- The data is simulated. Effects such as the size of the gig-work penalty come
  from my assumptions, not from evidence.
- The 24-month window misses later defaults, especially on 72-84 month loans, and
  charges the whole booking cost to the first two years. Balances still open at
  month 24 count in full, even if late.
- Funding cost is one flat rate, although market rates rose sharply in 2022-2023.
- The model has no economic variables such as unemployment, interest rates or used-car
  prices, so it cannot see a change like the one after 2022 coming.
- Returns leave out late fees, and also the extra capital and collection staff that
  risky loans need, so subprime probably looks better here than it would on a
  lender's books.
- Next steps: test the pipeline on the loan-level files lenders publish through the
  SEC {cite('sec')}, try gradient boosting, and add a survival model for the timing of
  default.
"""


def appendix_section(r):
    tiers = r.tables["benchmarks_by_tier"]
    tiers = tiers[tiers["loans"] >= 50]
    gap = (tiers["simulated"] / tiers["published"] - 1).abs().max()
    by_age = r.tables["benchmarks_by_car_age"]
    simulated, published = (join_words(f"${v:,.0f}" for v in by_age[c])
                            for c in ("simulated", "published"))
    trade_ins = r.tables["benchmarks_trade_in"]
    trade_in_rows = [[row.trade_in, pct(row.ltv, 0), pct(row.published_ltv, 0),
                      pct(row.new_car_defaults), pct(row.published_repossessions)]
                     for row in trade_ins.itertuples()]
    my_ltv, cfpb_ltv = ((trade_ins[share] * trade_ins[ltv]).sum() for share, ltv in
                        (("share", "ltv"), ("published_share", "published_ltv")))
    ltv, yearly = r.portfolio["test_average_ltv"], r.portfolio["test_annual_loss"]
    performance = [[*row, cite(source)] for *row, source in performance_rows(r)]
    references = "\n".join(f"{i}. {text}"
                           for i, text in enumerate(REFERENCES.values(), 1))
    return f"""## Appendix A. How realistic is the simulation?

**The loans.** I tuned the 2024 loans to look like US auto loans in the fourth quarter of
2024. In every credit tier with at least 50 loans, my average loan is within {pct(gap)} of
Experian's. The published down payments are from Edmunds {cite('edmunds')} and the rest is
from Experian {cite('experian')}:

{table(["2024 loans", "New, simulated", "New, published", "Used, simulated",
        "Used, published"], benchmark_rows(r))}

**Car ages.** {pct(r.portfolio['test_recent_car_share'], 0)} of my 2024 loans are for cars
up to three model years old, the same as in Experian's data. My used-car loans average
{simulated} for cars up to 3, 4-8 and 9 or more model years old, against Experian's
{published} {cite('experian used')}.

**Trade-ins and loan-to-value.** I tuned the down payments to the average loan-to-value
that the CFPB reports for each type of trade-in {cite('negative equity')}:

{table(["Trade-in", "LTV, simulated", "LTV, published", "Default, simulated",
        "Repossession, published"], trade_in_rows)}

The last two columns cover new-car loans only. I did not tune to them, so they are a check.
The order is right, but my buyers with negative equity default more often than the CFPB's
lost their cars. Part of that is the definition: a loan can be 90 days late without a
repossession.

Experian reports a higher average loan-to-value: 110% for new cars and 117% for used cars,
against my {pct(ltv['New'], 0)} and {pct(ltv['Used'], 0)}. That does not fit with its own
average loan and car value in the first table, so it must measure car values differently
there. My overall average of {pct(my_ltv, 0)} is close to the {pct(cfpb_ltv, 0)} in the
CFPB's data.

**What happens after booking**, for all my loans:

{table(["Measure", "Simulated", "Published", "Source"], performance)}

- **Late payments.** Experian covers loans and leases of every age; mine are at most two
  years old. Its rates by type of car do not average to its total, so I compare only their
  ratios. The New York Fed measures balances; I count loans. The CFPB followed loans made
  in 2014-2016 for three years, mine run for two, and I did not tune to that row.
- **Early payoffs.** The Federal Reserve study also finds that new-car loans are paid off
  about half as often as comparable used-car loans, which I built in.
- **Recoveries.** KBRA reports on pools of prime and non-prime loans, and the credit score
  limits are my translation. More debt is left after a sale in my data, partly because all
  my defaults fall in the first two years, when borrowers owe the most.
- **Loss level.** My 2024 loans lost {pct(yearly['All'])} of their average balance a year
  (new cars {pct(yearly['New'])}, used cars {pct(yearly['Used'])}). Ally Financial, a large
  US auto lender, charged off 2.16% in 2024 {cite('ally')}, with more used cars in its mix:
  69% of its retail volume that year, against
  {pct(r.portfolio['test_used_share_of_dollars'], 0)} here.

{depreciation_text(r)}

## References

All links accessed December 2026.

{references}
"""


def depreciation_text(r):
    *classes, average = r.tables["depreciation_guide"].itertuples()
    rows = [[row.vehicle_class, pct(row.year_1), pct(row.years_2_to_7),
             pct(row.year_8_on), pct(row.five_years), pct(row.published)]
            for row in classes]
    return f"""**Depreciation.** The residual value guide (`src/config.py`) follows two
studies. The pattern by age is from the Bureau of Labor Statistics {cite('bls')}: cars lost
24% of their value in the first year, about 12% in each of the next six and about 8% a year
from then to age ten. So in my guide a car loses value twice as fast in year 1 as in years
2-7, and 40% more slowly after that. The level of each class follows iSeeCars
{cite('iseecars')}:

{table(["Vehicle class", "Year 1", "Years 2-7, each", "Later, each", "First five years",
        "Published, five years"], rows)}

iSeeCars has no figure for compacts, sedans or luxury cars. I chose those three so that
the average over my loans ({pct(average.five_years)}) stays close to its
{pct(average.published)} for all cars. Both studies adjust for inflation. To turn the guide
into dollars I add {pct(config.INFLATION, 0)} a year, the average rise in US consumer prices
from 2014 to 2024 {cite('cpi')}. That is what the lender expects a car to be worth. What a
used car really is worth in the simulation follows the price index
{cite('used car prices')} instead."""


def build_markdown(r):
    title = (f"# {config.TITLE}\n\n"
             "*Predicting 24-month default on a simulated auto-loan portfolio*")
    if r.author:
        title += f"\n\n**{r.author}**"
    sections = [
        title, summary_section(r), data_section(r), feature_section(r),
        exploration_section(r), method_section(r), results_section(r),
        predictor_section(r), loss_section(r), pricing_section(r), early_section(r),
        fairness_section(r), robustness_section(r), closing_section(r),
        appendix_section(r),
    ]
    return "\n\n".join(section.strip() for section in sections) + "\n"


def main():
    config.ensure_dirs()
    text = build_markdown(load_results())
    write_text(config.REPORT_DIR / "technical_report.md", text)
    pages = markdown_to_pdf(text, config.REPORT_DIR / "technical_report.pdf",
                            base_dir=config.REPORT_DIR)
    print(f"  technical report written ({pages} PDF pages)")


if __name__ == "__main__":
    main()
