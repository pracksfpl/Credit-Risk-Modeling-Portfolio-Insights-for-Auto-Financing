# Credit Risk Modeling and Portfolio Insights for Auto Financing

*Predicting 24-month default on a simulated auto-loan portfolio*

## Summary

This project builds a model that estimates the chance an auto loan defaults
(90+ days past due) within 24 months, and uses those probabilities to look at
where a lender's portfolio is taking more risk than it is paid for. The data
is **simulated**: 15,000 loans worth $458.0M,
originated 2022-2024.

**Main findings**

- The logistic regression model reaches an AUC of **0.774** on
  2024 loans it never saw, compared with 0.753 using the
  credit score alone.
- The riskiest 20% of test loans (by model score) contain
  **56%** of all defaults.
- The strongest predictors are credit score, debt-to-income, loan-to-value, payment-to-income.
- **11%** of 2024 loans carried an APR below the
  model's break-even rate. Those loans returned
  -1.2% a year, against
  +3.0% for the rest.
- Subprime and deep subprime are 6.7% of
  dollars lent but 25.0% of expected loss.
- In a recession-style stress test, expected loss rises
  50%.

**What I would recommend**

- Add a model-based break-even APR check to pricing, not just a credit-tier
  rate sheet.
- Tighten loan-to-value limits for subprime borrowers.
- Contact any borrower who pays late in the first six months.

<!-- pagebreak -->
## 1. Business question

An auto lender has to decide whom to approve and what APR to charge. I set out
to answer three questions:

1. Which loans are likely to default in their first 24 months?
2. What borrower and vehicle characteristics drive that risk?
3. Is the portfolio priced well enough to cover the risk it is taking?

## 2. Data

Real loan-level data with payment histories is not public, so I generated a
synthetic portfolio (`src/generate_data.py`, random seed 42).

| Table | Rows | Contents |
|---|---|---|
| borrowers | 15,000 | income, employment, credit score and history, existing debt |
| vehicles | 15,000 | class, new/used, age, mileage, value |
| loans | 15,000 | amount, term, APR, payment, origination date, channel |
| payments | one per loan per month | amount paid, days past due, balance, payoff |
| recoveries | 1,045 | balance at default, auction proceeds, fees |

**Portfolio at a glance:** average loan $31K, average credit
score 711, average APR 9.2%, 24-month
default rate 6.97%.

**How the simulation works**

- Credit scores are left-skewed (most borrowers are prime) and correlated with
  income and length of credit history.
- APRs follow credit tier and new/used, loosely based on published US averages,
  with some 0% promotional loans on new cars.
- The lender caps the new payment at 20% and total debt at
  55% of gross monthly income. Buyers over a limit pick a cheaper
  car.
- Borrowers with thin credit files have no score, so the lender prices them as
  near prime.
- On 0% loans the carmaker pays the lender the interest it gives up, as
  manufacturers do in practice.
- Each month a loan can stay current, roll to 30, 60 or 90+ days past due, cure,
  or pay off early. Job-loss style income shocks and negative equity push loans
  toward default, plus random noise that no model can see.
- 2022 used-car buyers paid inflated prices that deflate afterwards.
- Some application fields are missing, as they would be in real data.

Before modeling, `src/validate.py` checks keys, value ranges, the loan payment
formula, gaps in payment histories and that every default has a recovery record.

**Monthly roll rates** (where a loan goes the next month):

| From | Current | 30 DPD | 60 DPD | 90+ | Paid off |
|---|---|---|---|---|---|
| Current | 98.2% | 0.9% | 0.0% | 0.0% | 0.9% |
| 30 DPD | 39.5% | 20.4% | 40.2% | 0.0% | 0.0% |
| 60 DPD | 12.3% | 0.0% | 33.6% | 54.1% | 0.0% |

A loan that is 60 days late is 4.4 times as likely to
default the next month as to catch up, so the time to act is at 30 days.

> Because the data is simulated, the model is partly recovering relationships I
> built in. The results show that the method works end to end; they are not
> evidence about any real lender or vehicle market.

## 3. Feature engineering

| Feature | Definition | Why it matters |
|---|---|---|
| Payment-to-income (PTI) | monthly payment / gross monthly income | affordability of this loan |
| Debt-to-income (DTI) | (other debt + payment) / monthly income | total monthly burden |
| Loan-to-value (LTV) | loan amount / vehicle value | collateral cushion |
| Depreciation rate | expected % value lost in the next year | how fast the collateral shrinks |
| Months underwater | months where scheduled balance > projected value | negative-equity exposure |
| Log income | log(annual income) | tames the long right tail |

The depreciation features come from a simple residual value guide by vehicle
class (`src/config.py`) combined with each loan's amortization schedule.

The final models use 16 numeric and
5 categorical features. I left some out on purpose:

- **Age**, because it is protected under the Equal Credit Opportunity Act.
- **APR**, because the lender sets it from its own view of risk, so using it to
  predict risk would be circular.
- **Down payment %, loan amount and projected LTV at month 24**, because they
  duplicated other features (correlation or variance inflation problems). The
  largest variance inflation factor left is 3.5.

## 4. Exploring the data

![Figure 1. Default rate rises steeply as credit tier falls.](../outputs/figures/default_by_tier.png)

Credit tier separates risk well, but there is a lot of variation inside each
tier. Among prime borrowers, the default rate is
3.8% when the payment is under 8% of income and
8.4% when it is 16% or more. For subprime borrowers,
a loan-to-value of 110% or more goes with a
35.6% default rate, compared with
11.1% at 80-95%.

![Figure 2. Affordability and collateral matter within each tier.](../outputs/figures/risk_heatmaps.png)

![Figure 3. Default rate by borrower segment and vehicle class.](../outputs/figures/segment_defaults.png)

Borrower segment matters more than vehicle class. Default rates by class only
run from 6.1% to
7.7%. What the vehicle changes is how much is
lost when a loan does default (section 8).

**Negative equity.** A car loses value faster than an ordinary loan pays down.
On average, electric loans are projected to be underwater for
27 months, against
9 months for pickup loans.

![Figure 4. The same loan is underwater far longer on a fast-depreciating car.](../outputs/figures/negative_equity.png)

**Vintages.** The 2022, 2023 and 2024 vintages defaulted at
7.4%, 7.0% and 6.5%.
Each newer vintage has done better at the same age.

![Figure 5. Cumulative default by months on book.](../outputs/figures/vintage_curves.png)

## 5. Modeling approach

**Out-of-time split.** I trained on 2022-2023 originations
(10,217 loans, 7.2% default) and
tested on 2024 originations (4,783 loans,
6.5% default). A random split would mix future loans
into training; this mirrors how a lender would actually use the model.

**Preprocessing** happens inside a scikit-learn pipeline, so nothing leaks from
the validation folds: median imputation with a "was missing" flag, standard
scaling, and one-hot encoding.

**Models.** Logistic regression (the industry standard for scorecards) and a
random forest (to pick up non-linear effects and interactions), each tuned with
5-fold cross-validation on log loss. Log loss rewards accurate probabilities,
which matters because the probabilities feed the dollar calculations later. I
did not rebalance the classes for the same reason.

**Why curved terms.** A plain logistic regression assumes every feature has a
straight-line effect on the log-odds of default. On held-out training folds it
predicted 2.9% default for super prime loans when
1.7% defaulted. I gave the credit score, PTI, DTI and LTV a
smooth curve (a spline). That moved the super prime prediction to
2.3% and lowered cross-validated log loss from
0.2277 to 0.2270.

| Credit tier | Actual default rate | Straight-line model | With curves |
|---|---|---|---|
| Deep Subprime | 36.5% | 34.4% | 35.3% |
| Subprime | 20.8% | 18.4% | 19.7% |
| Near Prime | 11.3% | 10.5% | 11.2% |
| Prime | 5.2% | 5.4% | 5.2% |
| Super Prime | 1.7% | 2.9% | 2.3% |
| No Score | 12.9% | 11.2% | 11.0% |

**Cross-validation results**

| Stage | Model | CV AUC | CV log loss |
|---|---|---|---|
| origination | Logistic Regression | 0.760 | 0.2270 |
| origination | Random Forest | 0.758 | 0.2276 |
| early warning | Logistic Regression | 0.779 | 0.2139 |
| early warning | Random Forest | 0.770 | 0.2154 |

The champion (logistic regression) was chosen on cross-validation log
loss, before looking at the test set.

## 6. Results on 2024 loans

| Model | AUC | 95% CI | KS | PR-AUC | Brier |
|---|---|---|---|---|---|
| Logistic Regression | 0.774 | 0.747-0.800 | 0.416 | 0.238 | 0.0552 |
| Random Forest | 0.767 | 0.739-0.793 | 0.405 | 0.241 | 0.0553 |
| Credit score only | 0.753 | 0.723-0.781 | 0.389 | 0.229 | 0.0556 |

The logistic regression's AUC minus the random forest's has a 95% bootstrap interval of -0.0001 to +0.0140. It includes zero, so the two are effectively tied. A tie favors the model that is easier to explain to a credit committee or a regulator. Compared with the credit score alone, the champion's AUC is
higher by 0.007 to 0.036 (95% bootstrap interval).

![Figure 6. ROC and precision-recall curves on the test vintage.](../outputs/figures/roc_pr_curves.png)

Precision looks low because only 6.5% of loans default:
even a good model flags many borrowers who end up paying.

**Calibration.** The average predicted probability is
7.3% against an actual rate of 6.5%,
0.8 points above. The 2024 vintage performed
better than the training years, so the model should
be recalibrated as new data arrives.
The score distribution itself barely moved (population stability index
0.002; under 0.10 is considered stable).

![Figure 7. Predicted versus actual default rate by decile.](../outputs/figures/calibration.png)

**Ranking power.** The riskiest 10% of loans default at
26.7% and contain
41% of all defaults. The safest half default at
2.3%.

![Figure 8. Default rate by decile and cumulative capture.](../outputs/figures/deciles.png)

**As a yes/no flag.** Flagging loans with a predicted probability of at least
7.7% (the KS-optimal point on training data) marks
30% of loans, catches 68% of
defaults, and is right 15% of the time.

|  | Flagged | Not flagged |
|---|---|---|
| Actually defaulted | 212 | 99 |
| Actually repaid | 1,245 | 3,227 |

## 7. What predicts default

Permutation importance measures how much test AUC drops when one feature is
shuffled. Both models rank credit score, debt-to-income and payment-to-income in their top five.

![Figure 9. Permutation importance, top ten features.](../outputs/figures/feature_importance.png)

For direction and size I refit a plain straight-line logistic regression with
statsmodels, so each effect is a single number. Numeric features are
standardized, so each odds ratio is the effect of a one standard deviation
increase, holding the others fixed. Statistically significant effects (p < 0.05),
strongest first:

| Feature | Odds ratio | 95% CI | p-value |
|---|---|---|---|
| No credit score on file | 2.72 | 1.39-5.35 | 0.004 |
| Gig/Contract (vs. Salaried) | 2.04 | 1.47-2.84 | <0.001 |
| Credit score | 0.62 | 0.54-0.70 | <0.001 |
| Self-Employed (vs. Salaried) | 1.44 | 1.11-1.85 | 0.005 |
| Loan-to-value | 1.34 | 1.15-1.56 | <0.001 |
| Compact (vs. SUV) | 1.32 | 1.01-1.74 | 0.046 |
| Rent (vs. Mortgage) | 1.29 | 1.07-1.57 | 0.008 |
| Hourly (vs. Salaried) | 1.26 | 1.04-1.53 | 0.020 |
| Debt-to-income | 1.21 | 1.10-1.33 | <0.001 |
| Payment-to-income | 1.18 | 1.03-1.34 | 0.014 |

![Figure 10. Odds ratios with 95% confidence intervals.](../outputs/figures/odds_ratios.png)

A one standard deviation higher credit score multiplies the odds of default by
0.62. The features I engineered add to it: the same step up
in LTV multiplies the odds by 1.34, in DTI by
1.21 and in PTI by 1.18. The depreciation
rate has no clear effect of its own on whether a borrower defaults
(odds ratio 0.96, not significant). It works through
negative equity and loss severity instead.

## 8. Portfolio insights

### Expected loss

Expected loss = PD x LGD x EAD, estimated from training-vintage defaults only:

- **PD** (probability of default) comes from the model.
- **LGD** (loss given default) is the share of the balance not recovered after
  the auction and fees. A linear regression on vehicle class and loan-to-value
  predicts it: each extra 10 points of LTV adds
  5.0 points of LGD. If a car sells for more than
  the debt and fees, the surplus belongs to the borrower, not the lender.
- **EAD** (exposure at default) is the scheduled balance after
  12 payments, the median number made before default.

| Vehicle class | Average LGD | Default rate |
|---|---|---|
| Electric | 47.7% | 7.0% |
| Luxury | 43.9% | 6.1% |
| Sedan | 42.2% | 7.0% |
| Compact | 41.4% | 7.6% |
| SUV | 40.9% | 6.6% |
| Pickup | 40.3% | 7.7% |

Across the portfolio expected loss is $11.5M
(2.51% of dollars lent). As a back-test, the method predicted
$3.6M of losses for the 2024 vintage and
$3.2M actually occurred
(11% over):

| Credit tier | Loans | Predicted default | Actual default | Predicted loss | Actual loss |
|---|---|---|---|---|---|
| Deep Subprime | 83 | 38.0% | 44.6% | $205K | $274K |
| Subprime | 397 | 19.7% | 20.7% | $698K | $851K |
| Near Prime | 616 | 11.0% | 10.2% | $666K | $622K |
| Prime | 2,737 | 5.2% | 3.9% | $1.7M | $1.2M |
| Super Prime | 898 | 2.3% | 1.9% | $284K | $193K |
| No Score | 52 | 11.0% | 9.6% | $60K | $43K |

### Where the risk and the profit are

Return here is realized 24-month profit (interest earned minus funding at
3.5%, servicing, fees and losses) per year of average
balance.

| Credit tier | Loans | Default rate | Avg APR | EL rate | Annual return |
|---|---|---|---|---|---|
| Deep Subprime | 305 | 38.7% | 21.1% | 14.72% | +1.5% |
| Subprime | 1,143 | 20.7% | 18.1% | 8.21% | +5.4% |
| Near Prime | 1,929 | 10.9% | 12.8% | 4.43% | +4.4% |
| Prime | 8,600 | 4.8% | 8.0% | 1.98% | +1.7% |
| Super Prime | 2,878 | 1.8% | 5.5% | 0.87% | +0.5% |
| No Score | 145 | 11.7% | 12.5% | 4.26% | +4.0% |

![Figure 11. Share of dollars lent versus share of expected loss.](../outputs/figures/loss_concentration.png)

Subprime loans earn +5.4% a year here because
APRs averaging 18.1% more than cover their losses. Super
prime earns only +0.5%: competitive rates
leave almost no margin over the cost of funds.

Tier alone hides risk. Within prime, loans in model band A (<3%)
returned +2.3% a year, while band
D (15-30%) returned -1.0%, although both
were priced as "prime".

![Figure 12. Risk-adjusted return by credit tier and model risk band.](../outputs/figures/return_by_tier_band.png)

### Is each loan priced for its risk?

For every loan I solved for the APR at which expected profit is zero:

```
break-even APR = funding + servicing + (expected loss + origination cost) / balance
```

The balance is measured in dollar-years ($1 owed for one year) and allows for
early payoffs and for defaults that stop paying partway through.

On the 2024 vintage, which played no part in building the model:

| Group | Loans | Avg APR | Default rate | Annual return | 24-month profit |
|---|---|---|---|---|---|
| Priced above break-even | 4,242 | 10.2% | 6.1% | +3.0% | $5.7M |
| Priced below break-even | 541 | 7.6% | 10.0% | -1.2% | -$299K |

The 466 loans with a 0% promotional APR are judged at the
rate the lender actually earns after the carmaker's subsidy, so none is flagged
just for being a promotion.

### Should the lender simply decline risky loans?

![Figure 13. Approval rate, default rate and profit by maximum PD approved.](../outputs/figures/cutoff_tradeoff.png)

I picked the profit-maximizing cutoff on 2022-2023 loans (approve if PD is at
most 36%) and applied it to 2024. It approves
98.7% of loans and costs only
$7,037 of profit compared with approving all of them. Profit is
almost flat at high cutoffs, so a blunt decline rule is not the main lever:
**pricing is**. One caveat: every loan in this data was approved by the
original lender, so I cannot say how declined applicants would have performed
(reject inference).

### Stress test

I raised every loan's odds of default by
30% (a recession) and cut auction
proceeds by 15% (a used-car price drop).
Expected loss rises from $11.5M to
$17.2M (+50%). The subprime expected
loss rate goes from 8.2% to
11.8%.

![Figure 14. Expected loss rate by tier, base versus stress.](../outputs/figures/stress_test.png)

## 9. Early-warning model

After a loan is on the books, payment behavior adds information. This second
model adds three features from months 1-6 (number of late months, worst
delinquency and share of payments made) and predicts default in months 7-24.
It only uses loans still open after month 6, so no outcome leaks into the
features.

On the 4,509 still-open 2024 loans, AUC improves from
0.768 with the origination score to
0.791. The most important features are credit score, debt-to-income, share of payments made (first 6).

A rule a collections team could use today: 2.9% of loans
had at least one late payment in the first six months. They went on to default
at 35%, versus
5.5% for loans with no late payments, and they account
for 16% of later defaults.

## 10. Power BI dashboard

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
2. **Cap loan-to-value for weaker credit.** Subprime loans at 110%+ LTV
   defaulted at 35.6%, and high LTV also raises
   the loss on each default.
3. **Watch payment size.** Treat PTI of 16% or more as a manual review trigger,
   even for prime borrowers.
4. **Act on early delinquency.** Call borrowers at the first late payment in
   months 1-6, before loans reach 60 days.
5. **Plan for stress.** Hold loss reserves that can absorb a
   50% rise in expected loss.
6. **Monitor the model.** Track the population stability index and calibration
   for each new vintage and refit yearly.

## 12. Limitations and next steps

- The data is simulated. Effects such as the size of the gig-work penalty come
  from my assumptions, not from evidence.
- The 24-month window misses later defaults, especially on 72-84 month loans.
  Balances still open at month 24 are counted at full value, even if late.
- The train/test split is by origination year. In real time, the 24-month results
  of late-2023 loans would not be known until late 2025, so a lender could not
  have used them to score 2024 applications.
- Funding cost is one flat rate, although market rates rose sharply in 2022-2023,
  and no macroeconomic variables (unemployment, rates) are in the model.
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
