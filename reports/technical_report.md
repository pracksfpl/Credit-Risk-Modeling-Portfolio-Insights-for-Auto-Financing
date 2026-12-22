# Credit Risk Modeling and Portfolio Insights for Auto Financing

*Predicting 24-month default on a simulated auto-loan portfolio*

## Summary

This project builds a model that estimates the chance an auto loan defaults
(90+ days past due) within 24 months, and uses those probabilities to look at
where a lender's portfolio is taking more risk than it is paid for. The data
is **simulated**: 15,000 loans worth $474.9M,
originated 2022-2024.

**Main findings**

- The logistic regression model reaches an AUC of **0.803** on
  2024 loans it never saw, compared with 0.764 using the
  credit score alone.
- The riskiest 20% of test loans (by model score) contain
  **63%** of all defaults.
- The strongest predictors are credit score, payment-to-income, debt-to-income, months underwater.
- **10%** of 2024 loans carried an APR below the
  model's break-even rate. Those loans returned
  -2.8% a year, against
  +3.2% for the rest.
- Subprime and deep subprime are 7.5% of
  dollars lent but 29.6% of expected loss.
- In a recession-style stress test, expected loss rises
  55%.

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
| recoveries | 1,077 | balance at default, auction proceeds, fees |

**Portfolio at a glance:** average loan $32K, average credit
score 711, average APR 9.2%, 24-month
default rate 7.18%.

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

| From | Current | 30 DPD | 60 DPD | 90+ | Paid off |
|---|---|---|---|---|---|
| Current | 98.2% | 1.0% | 0.0% | 0.0% | 0.9% |
| 30 DPD | 38.0% | 21.3% | 40.8% | 0.0% | 0.0% |
| 60 DPD | 15.1% | 0.0% | 30.2% | 54.7% | 0.0% |

Once a loan is 60 days late, it is more likely to default than to recover
fully, so the time to act is at 30 days.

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
  largest variance inflation factor left is 3.2.

## 4. Exploring the data

![Figure 1. Default rate rises steeply as credit tier falls.](../outputs/figures/default_by_tier.png)

Credit tier separates risk well, but there is a lot of variation inside each
tier. Among prime borrowers, the default rate is
3.1% when the payment is under 8% of income and
9.0% when it is 16% or more. For subprime borrowers,
a loan-to-value of 110% or more goes with a
45.0% default rate, compared with
22.8% under 80%.

![Figure 2. Affordability and collateral matter within each tier.](../outputs/figures/risk_heatmaps.png)

![Figure 3. Default rate by borrower segment and vehicle class.](../outputs/figures/segment_defaults.png)

**Negative equity.** A car loses value faster than an ordinary loan pays down.
On average, electric loans are projected to be underwater for
27 months, against
7 months for pickup loans.

![Figure 4. The same loan is underwater far longer on a fast-depreciating car.](../outputs/figures/negative_equity.png)

**Vintages.** The 2022, 2023 and 2024 vintages defaulted at
7.7%, 7.4% and 6.5%.

![Figure 5. Cumulative default by months on book.](../outputs/figures/vintage_curves.png)

## 5. Modeling approach

**Out-of-time split.** I trained on 2022-2023 originations
(10,190 loans, 7.5% default) and
tested on 2024 originations (4,810 loans,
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

| Stage | Model | CV AUC | CV log loss |
|---|---|---|---|
| origination | Logistic Regression | 0.779 | 0.2260 |
| origination | Random Forest | 0.779 | 0.2269 |
| early warning | Logistic Regression | 0.800 | 0.2097 |
| early warning | Random Forest | 0.799 | 0.2099 |

The champion (logistic regression) was chosen on cross-validation log
loss, before looking at the test set.

## 6. Results on 2024 loans

| Model | AUC | 95% CI | KS | PR-AUC | Brier |
|---|---|---|---|---|---|
| Logistic Regression | 0.803 | 0.777-0.827 | 0.474 | 0.275 | 0.0534 |
| Random Forest | 0.801 | 0.774-0.824 | 0.483 | 0.272 | 0.0538 |
| Credit score only | 0.764 | 0.735-0.790 | 0.409 | 0.223 | 0.0558 |

The 95% interval for its AUC minus the random forest's is -0.005 to +0.011, which includes zero, so the two are effectively tied. A tie favors the model that is easier to explain to a credit committee or a regulator. Compared with the credit score alone, the champion's AUC is
higher by 0.024 to 0.059 (95% bootstrap interval).

![Figure 6. ROC and precision-recall curves on the test vintage.](../outputs/figures/roc_pr_curves.png)

Precision looks low because only 6.5% of loans default:
even a good model flags many borrowers who end up paying.

**Calibration.** The average predicted probability is
7.5% against an actual rate of 6.5%,
1.0 points above. The 2024 vintage performed better than
the training years, so the model should be recalibrated as new data arrives.
The score distribution itself barely moved (population stability index
0.002; under 0.10 is considered stable).

![Figure 7. Predicted versus actual default rate by decile.](../outputs/figures/calibration.png)

**Ranking power.** The riskiest 10% of loans default at
27.2% and contain
42% of all defaults. The safest half default at
2.0%.

![Figure 8. Default rate by decile and cumulative capture.](../outputs/figures/deciles.png)

**As a yes/no flag.** Flagging loans with a predicted probability of at least
8.0% (the KS-optimal point on training data) marks
27% of loans, catches 69% of
defaults, and is right 17% of the time.

|  | Flagged | Not flagged |
|---|---|---|
| Actually defaulted | 215 | 96 |
| Actually repaid | 1,065 | 3,434 |

## 7. What predicts default

Permutation importance measures how much test AUC drops when one feature is
shuffled. Both models agree on the top of the list.

![Figure 9. Permutation importance, top ten features.](../outputs/figures/feature_importance.png)

For direction and size I refit an unpenalized logistic regression with
statsmodels. Numeric features are standardized, so each odds ratio is the effect
of a one standard deviation increase, holding the others fixed. Statistically
significant effects (p < 0.05):

| Feature | Odds ratio | 95% CI | p-value |
|---|---|---|---|
| Gig/contract work (vs. salaried) | 1.79 | 1.28-2.49 | 0.00059 |
| Payment-to-income | 1.48 | 1.21-1.82 | 0.00018 |
| Hourly work (vs. salaried) | 1.30 | 1.07-1.58 | 0.0077 |
| Debt-to-income | 1.27 | 1.16-1.40 | 3.9e-07 |
| Months underwater | 1.18 | 1.01-1.36 | 0.032 |
| Years at job | 0.89 | 0.82-0.98 | 0.013 |
| Credit score | 0.59 | 0.52-0.67 | 9.1e-16 |

![Figure 10. Odds ratios with 95% confidence intervals.](../outputs/figures/odds_ratios.png)

A one standard deviation higher credit score multiplies the odds of default by
0.59. Affordability (PTI and DTI) comes next, then job type and negative
equity. Vehicle class and new/used add little once LTV and months underwater are
in the model.

## 8. Portfolio insights

### Expected loss

Expected loss = PD x LGD x EAD, where PD is the model's probability, LGD (loss
given default) is the share of the balance not recovered after auction and fees,
and EAD (exposure at default) is the typical balance when default happens. LGD
and EAD are estimated from training-vintage defaults only.

| Vehicle class | LGD |
|---|---|
| Compact | 40.1% |
| Electric | 47.1% |
| Luxury | 35.7% |
| Pickup | 32.4% |
| SUV | 36.7% |
| Sedan | 42.0% |

Across the portfolio expected loss is $10.7M
(2.25% of dollars lent). As a back-test, the method predicted
$3.4M of losses for the 2024 vintage and
$3.0M actually occurred
(11% over).

### Where the risk and the profit are

Return here is realized 24-month profit (interest collected minus funding at
3.5%, servicing, fees and losses) per year of average
balance.

| Credit tier | Loans | Default rate | Avg APR | EL rate | Annual return |
|---|---|---|---|---|---|
| Deep Subprime | 308 | 40.6% | 20.9% | 14.53% | +3.5% |
| Subprime | 1,138 | 24.0% | 18.0% | 7.54% | +5.4% |
| Near Prime | 1,934 | 11.7% | 12.7% | 3.83% | +4.6% |
| Prime | 8,588 | 4.7% | 8.0% | 1.66% | +1.6% |
| Super Prime | 2,879 | 1.4% | 5.6% | 0.75% | +0.2% |
| No Score | 153 | 3.9% | 9.7% | 1.29% | +3.0% |

![Figure 11. Share of dollars lent versus share of expected loss.](../outputs/figures/loss_concentration.png)

Subprime lending is profitable here because its high APRs more than cover its
losses. Super prime barely breaks even: low APRs (including 0% promotions)
leave almost no margin over the cost of funds.

Tier alone hides risk. Within prime, loans in model band A (<3%)
returned +1.9% a year, while band
D (15-30%) returned -2.7%, although both
were priced as "prime".

![Figure 12. Risk-adjusted return by credit tier and model risk band.](../outputs/figures/return_by_tier_band.png)

### Is each loan priced for its risk?

For every loan I solved for the APR at which expected profit is zero:

```
break-even APR = funding + servicing + (expected loss + origination cost) / expected balance-years
```

On the 2024 vintage, which played no part in building the model:

| Group | Loans | Avg APR | Default rate | Annual return | 24-month profit |
|---|---|---|---|---|---|
| Priced above break-even | 4,317 | 10.2% | 6.1% | +3.2% | $6.4M |
| Priced below break-even | 493 | 5.2% | 9.3% | -2.8% | -$749K |

134 of the underpriced loans are 0% promotions, which are
normally subsidized by the carmaker. Setting those aside, the remaining
359 underpriced loans still defaulted at
12.5% and returned
-1.8% a year.

### Should the lender simply decline risky loans?

![Figure 13. Approval rate, default rate and profit by maximum PD approved.](../outputs/figures/cutoff_tradeoff.png)

I picked the profit-maximizing cutoff on 2022-2023 loans (approve if PD is at
most 51%) and applied it to 2024. It approves
99.4% of loans and adds only
$34K of profit compared with approving all of them. Profit is
almost flat at high cutoffs, so a blunt decline rule is not the main lever:
**pricing is**. One caveat: every loan in this data was approved by the
original lender, so I cannot say how declined applicants would have performed
(reject inference).

### Stress test

I raised every loan's odds of default by
30% (a recession) and cut auction
proceeds by 15% (a used-car price drop).
Expected loss rises from $10.7M to
$16.6M (+55%). The subprime expected
loss rate goes from 7.5% to
11.3%.

![Figure 14. Expected loss rate by tier, base versus stress.](../outputs/figures/stress_test.png)

## 9. Early-warning model

After a loan is on the books, payment behavior adds information. This second
model adds three features from months 1-6 (number of late months, worst
delinquency and share of payments made) and predicts default in months 7-24.
It only uses loans still open after month 6, so no outcome leaks into the
features.

On the 4,546 still-open 2024 loans, AUC improves from
0.798 with the origination score to
0.816. The most important features are credit score, payment-to-income, share of payments made (first 6).

A rule a collections team could use today: 2.8% of loans
had at least one late payment in the first six months. They went on to default
at 36%, versus
5.3% for loans with no late payments, and they account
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
2. **Cap loan-to-value for weaker credit.** Deep subprime loans at 110%+ LTV
   defaulted at 63.0% and subprime at
   45.0%.
3. **Watch payment size.** Treat PTI of 16% or more as a manual review trigger,
   even for prime borrowers.
4. **Act on early delinquency.** Call borrowers at the first late payment in
   months 1-6, before loans reach 60 days.
5. **Plan for stress.** Hold loss reserves that can absorb a
   55% rise in expected loss.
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
