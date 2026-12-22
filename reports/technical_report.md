# Credit Risk Modeling and Portfolio Insights for Auto Financing

*Predicting 24-month default on a simulated auto-loan portfolio*

## Summary

This project builds a model that estimates the chance an auto loan defaults
(90+ days past due) within 24 months, and uses those probabilities to find where a
lender takes more risk than it is paid for. The data is **simulated**:
15,000 loans worth $486.6M, originated 2022-2024 and
tuned to published US figures.

**Main findings**

- **The model beats the credit score alone.** On 2024 loans it never saw, the
  logistic regression reaches an AUC of 0.820, against
  0.801 for the score. The riskiest 20% of loans hold
  66% of all defaults. The strongest predictors
  are credit score, debt-to-income and payment-to-income.
- **Vehicle class mostly shows who buys the car.** Compacts and sedans default more
  than twice as often as SUVs, but mainly because buyers with weaker credit choose them.
- **Losses are concentrated.** Expected loss is $11.6M
  (2.4% of dollars lent). Subprime and deep subprime are
  12% of lending and
  44% of that loss. A stress test sized on
  past shocks raises it by 44%.
- **Some loans are priced too low for their risk.** 4% of
  2024 loans carried an APR more than a point below the model's break-even rate. They
  returned -3.8% a year, against
  +3.3% for the loans above break-even.
- **The APR ignores loan-to-value, but the risk does not.** Loans above 120% returned
  -0.1% a year, against
  +2.3% for all others.
- **The conclusions are not luck.** I repeated the analysis on 20 new random
  portfolios. The model beat the credit score in all 20,
  and loans priced more than a point too low lost money in
  all 20 (section 12).

**What I would recommend**

1. Compare every APR with the model's break-even APR, and reprice loans that are more
   than a point short.
2. Raise the APR with loan-to-value, or require more money down above 120%.
3. Call any borrower who pays late in the first six months.

## 1. Business question

An auto lender has to decide whom to approve and what APR to charge. I set out
to answer three questions:

1. Which loans are likely to default in their first 24 months?
2. What borrower and vehicle characteristics drive that risk?
3. Is the portfolio priced well enough to cover the risk it is taking?

## 2. Data

Lenders publish loan-level files for securitized auto loans through the SEC, but
those files leave out fields I wanted to study, such as total debt, employment
type and home ownership [1]. I therefore generated a synthetic portfolio
(`src/generate_data.py`, random seed 42). It has five linked tables:
borrowers, vehicles, loans, monthly payments, and recoveries on the
765 loans that defaulted. `docs/data_dictionary.md` defines every
column, and `python run_pipeline.py` rebuilds the data and every result in this report.

**Portfolio at a glance:** 15,000 loans, average loan
$32K, average credit score 707, average APR
9.5%, 24-month default rate 5.1%.

**How the simulation works**

- Credit scores follow the published share of auto loans in each credit tier
  [2]. Borrowers with more income and a longer credit history tend to
  score higher.
- Buyers with weaker credit choose used cars, compacts and sedans more often. Vehicle
  class has no effect of its own on default, but some classes lose value faster.
- APRs start from published averages by credit tier for new and used cars
  [3], then vary with loan length and origination year. Some
  new-car loans carry a 0% promotional rate, and the carmaker pays the lender the
  interest it gives up.
- The lender caps the new payment at 20% and total debt at
  55% of gross monthly income. Buyers over a limit pick a cheaper car.
  Borrowers with thin credit files have no score, so they are priced as near prime.
- Each month a loan can stay current, fall 30, 60 or 90+ days behind, catch up, or be
  paid off early. Income shocks such as a job loss and negative equity push loans toward
  default, plus random noise that no model can see.
- Loans made in 2022, and to a lesser extent 2023, carry slightly more risk than
  2024 loans. Used-car buyers in 2022 also paid inflated prices that fell afterwards.
- Some application fields are missing, as they would be in real data.

Before modeling, `src/validate.py` checks keys, value ranges, the loan payment
formula, gaps in payment histories, that every payment reconciles with the balance
and that every default has a recovery record.

**Is it realistic?** I tuned the simulation until loan sizes, rates, late payments,
early payoffs and recoveries came close to published US figures. Appendix A shows the
comparison.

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

The two depreciation features combine each loan's amortization schedule with a small
residual value guide that I built from published studies (appendix A). In that guide a
new SUV loses 21% of its value in the first year and
10% in each of the next six. A new electric car loses
27% and 13%.

The final models use 14 numeric and
3 categorical features. I left some out on purpose:

- **Age**, because it is protected under the Equal Credit Opportunity Act.
- **Credit history length and first-time buyer**, because they move with age and
  hardly made the model more accurate (section 11).
- **APR**, because the lender sets it from its own view of risk, so using it to
  predict risk would be circular.
- **Vehicle class and new or used**, because the depreciation rate is calculated from
  the class and age of the car. With all of them in the model, a regression could not
  tell their effects apart.
- **Down payment %, loan amount and projected LTV at month 24**, because they
  duplicated other features. The largest variance inflation factor left is
  3.7.

## 4. Exploring the data

![Figure 1. Default rate by credit tier, borrower segment and vehicle class.](../outputs/figures/default_by_group.png)

Credit tier separates risk far better than borrower segment or vehicle class. But there
is a lot of variation inside each tier. Among prime borrowers, the default rate is
2.4% when the payment is under 8% of income and
5.0% when it is 16% or more. For subprime borrowers,
a loan-to-value of 120% or more goes with a
28% default rate, compared with
14% at 95-110%.

![Figure 2. Affordability and collateral matter within each tier.](../outputs/figures/risk_heatmaps.png)

**Vehicle class looks like a driver of default, but it mostly shows who buys
the car.** Compacts and sedans default more than twice as often as SUVs, but their buyers
have the lowest credit scores. To separate the two, I gave every loan the average default
rate of its credit tier (last column). The borrowers' tiers alone reproduce every class's
default rate to within 0.8 points:

| Vehicle class | Average credit score | Default rate | Rate expected from credit tier |
|---|---|---|---|
| Compact | 651 | 8.4% | 8.2% |
| Sedan | 653 | 8.3% | 8.1% |
| Pickup | 732 | 4.6% | 3.8% |
| Luxury | 724 | 4.4% | 4.1% |
| SUV | 719 | 3.9% | 4.4% |
| Electric | 772 | 2.2% | 2.1% |

What the vehicle does change is how much is lost after a default (section 8).

**Negative equity.** In the first years a car loses value faster than an ordinary loan
pays down. On average, electric loans are projected to be underwater for
21 months, against 10 months for
pickup loans.

![Figure 3. The same loan is underwater far longer if the car loses value fast.](../outputs/figures/negative_equity.png)

**Loan length.** Longer loans default more often:
6.4% of 84-month loans against
4.0% of 36-month loans. Length is only part of the
reason, because borrowers with better credit choose shorter loans (average score
757 at 36 months, 697 at 84).

**Vintages.** The 2022, 2023 and 2024 vintages defaulted at
5.7%, 4.8% and 4.8%.
The 2022 loans ran highest from month 9 on, as the simulation
intends. One portfolio is not quite enough to prove the difference (chi-square test,
p = 0.055), but 2022 was also the worst year in
19 of 20 redraws in section 12.

![Figure 4. Cumulative default by months on book.](../outputs/figures/vintage_curves.png)

## 5. Modeling approach

**Out-of-time split.** I trained on 2022-2023 originations
(10,292 loans, 5.2% default) and
tested on 2024 originations (4,708 loans,
4.8% default). A random split would mix future loans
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
tuned on the strength of its penalty (`alpha`, 1 to 1,000),
and the forest on its smallest leaf (5 to 100 loans) and the
share of features each split can use.

**Why curved terms.** A plain logistic regression assumes every feature has a
straight-line effect on the log-odds of default. On held-out training folds it
predicted 1.2% default for super prime loans when
0.8% defaulted. I gave the credit score, PTI, DTI and LTV a
smooth curve (a spline). That moved the super prime prediction to
1.0% and lowered cross-validated log loss from
0.1692 to 0.1678.

**Cross-validation results**

| Stage | Model | Best settings | CV AUC (± SD of folds) | CV log loss |
|---|---|---|---|---|
| origination | Logistic Regression | alpha = 100 | 0.825 (± 0.011) | 0.1678 |
| origination | Random Forest | features = 0.3, leaf = 50 | 0.816 (± 0.013) | 0.1705 |
| early warning | Logistic Regression | alpha = 100 | 0.839 (± 0.025) | 0.1625 |
| early warning | Random Forest | features = 0.3, leaf = 25 | 0.833 (± 0.029) | 0.1643 |

The champion (logistic regression) was chosen on cross-validation log
loss, not on its 2024 results.

## 6. Results on 2024 loans

| Model | AUC | 95% CI | KS | PR-AUC | Brier |
|---|---|---|---|---|---|
| Logistic Regression | 0.820 | 0.792-0.848 | 0.527 | 0.248 | 0.0403 |
| Random Forest | 0.816 | 0.787-0.843 | 0.507 | 0.245 | 0.0409 |
| Credit score only | 0.801 | 0.772-0.830 | 0.487 | 0.197 | 0.0417 |

The logistic regression's AUC is higher than the credit score's by 0.005 to 0.033 (95%
bootstrap interval). Its lead over the random forest is too small to be sure of
(-0.004 to 0.012). The forest was at a disadvantage anyway: I simulated risk mostly as a
sum of separate effects, which suits a logistic regression. On real loans the order could
reverse.

![Figure 5. ROC and precision-recall curves on the test vintage.](../outputs/figures/roc_pr_curves.png)

Precision looks low because only 4.8% of loans default:
even a good model flags many borrowers who end up paying.

**Calibration.** The average predicted probability is
5.1% against an actual rate of 4.8%. With
4,708 loans the margin of error is
0.6 points, so this vintage alone shows no problem.
In the redraws of section 12, though, the model predicts 0.6 points too much
on average. The score distribution barely moved (population stability index
0.003; under 0.10 is considered stable).

**Ranking power.** The riskiest 10% of loans default at
22.5% and contain
47% of all defaults. The safest half default at
1.0%.

**As a review flag.** Suppose loans with a predicted probability of at least
6.7% (the KS-optimal point on training data) go to manual
review. That flags 22% of loans, catches
70% of defaults, and is right 15% of
the time.

![Figure 6. Predicted against actual default rate, and share of defaults captured.](../outputs/figures/calibration.png)

## 7. What predicts default

Permutation importance measures how much AUC drops when one feature is shuffled. I
measured it on loans the model had not seen, the five held-out folds and the 2024
vintage, and averaged the six results. One group alone has too few defaults to rank
the smaller effects.

Credit score matters most by far in both models, followed by debt-to-income and
payment-to-income. The black lines of the smaller effects overlap, so their exact order is
uncertain.

![Figure 7. Permutation importance, top ten features.](../outputs/figures/feature_importance.png)

For direction and size I refit a plain straight-line logistic regression with
statsmodels, so each effect is a single number. Numeric features are
standardized, so each odds ratio is the effect of a one standard deviation
increase, holding the others fixed. Statistically significant effects (p < 0.05),
strongest first:

| Feature | Odds ratio | 95% CI | p-value | Average of 20 redraws |
|---|---|---|---|---|
| No credit score on file | 3.28 | 1.64-6.55 | <0.001 | 2.06 |
| Credit score | 0.47 | 0.39-0.56 | <0.001 | 0.50 |
| Gig/Contract (vs. Salaried) | 1.87 | 1.29-2.71 | <0.001 | 1.92 |
| Loan-to-value | 1.68 | 1.35-2.08 | <0.001 | 1.56 |
| Debt-to-income | 1.44 | 1.27-1.63 | <0.001 | 1.32 |
| Own (vs. Mortgage) | 1.42 | 1.07-1.90 | 0.017 | 1.03 |
| Payment-to-income | 1.34 | 1.19-1.50 | <0.001 | 1.14 |
| Loan term | 1.30 | 1.09-1.54 | 0.003 | 1.19 |
| Hourly (vs. Salaried) | 1.27 | 1.01-1.58 | 0.039 | 1.38 |
| Years at job | 0.85 | 0.76-0.94 | 0.003 | 0.92 |
| Delinquencies, last 2 years | 1.09 | 1.01-1.18 | 0.022 | 1.11 |

I tested 22 effects, so about 1 would pass p < 0.05 by luck
alone. The last column is a stronger check: it averages the same regression over
20 new random portfolios (section 12). Most effects fall within the range of those redraws. The exceptions are "Own" (1.42 here, 1.03 on average), "Payment-to-income" (1.34 here, 1.14 on average) and "Years at job" (0.85 here, 0.92 on average): a small p-value does not mean the size is right.

Three of the features I engineered (LTV, DTI and PTI) add to the credit score. The
depreciation rate adds little: its odds ratio of 1.12 is not
significant here, and averages
1.20 in the redraws. The car matters
more after a default, when it decides how much the lender gets back (section 8).

## 8. Expected loss

Expected loss = PD x LGD x EAD, estimated from training-vintage defaults only:

- **PD** (probability of default) comes from the model.
- **EAD** (exposure at default) is the scheduled balance after
  12 payments, the median number made before default.
- **LGD** (loss given default) is the share of that balance not recovered after the
  auction and $900 of repossession fees. It depends on what the
  car is worth by then, so a linear regression predicts it from the loan-to-value
  expected at the time of default. Every extra 10 points add
  3.7 points of LGD. If a car sells for more than the debt
  and fees, the surplus belongs to the borrower, not the lender.

| Vehicle class | LTV at origination | Expected LTV at default | Average LGD |
|---|---|---|---|
| Electric | 97% | 109% | 57% |
| Luxury | 99% | 104% | 55% |
| SUV | 100% | 102% | 55% |
| Sedan | 104% | 102% | 55% |
| Compact | 104% | 100% | 54% |
| Pickup | 99% | 97% | 53% |

Here the depreciation rate matters. Electric cars start with the lowest LTV, but lose
value so fast that they end up with the highest. So if a typical electric-car loan
defaults, the lender expects to lose 57% of the balance, against
53% on a typical pickup loan.

Across the portfolio, expected loss is $11.6M
(2.38% of dollars lent).

**Back-test.** For the 2024 loans the method predicted
$3.5M of losses, and $3.1M actually
occurred. The prediction is at the top of the margin of error (95% interval for the
actual figure: $2.7M to $3.5M). Section 12 shows why: the method learned
from the riskier 2022-2023 loans, so it leans high.

| Credit tier | Loans | Predicted default | Actual default | Predicted loss | Actual loss |
|---|---|---|---|---|---|
| Deep Subprime | 89 | 32.5% | 30.3% | $299K | $268K |
| Subprime | 608 | 15.2% | 16.0% | $1.2M | $1.2M |
| Near Prime | 751 | 7.1% | 6.1% | $881K | $742K |
| Prime | 1,756 | 2.7% | 2.2% | $821K | $585K |
| Super Prime | 1,446 | 1.0% | 1.0% | $258K | $168K |
| No Score | 58 | 9.0% | 5.2% | $96K | $66K |

**Stress test.** I sized the stress case on two real shocks. Between the end of 2006 and
early 2009, the share of US auto-loan balances at least 30 days late rose from 3.42% to
4.57%, which is 35% higher odds [4]. During 2022, wholesale
used-car prices fell 14.9%, the largest yearly drop in the index's history up to then
[5]. So I raised every loan's odds of default by
35% and cut auction proceeds by
15%, both at once. Expected loss rises from
$11.6M to $16.6M
(+44%), and the subprime loss rate from
8.2% to 11.5%. This assumes that
defaults rise in step with late payments.

## 9. Pricing

Return here is realized 24-month profit (interest collected minus funding at
3.5%, servicing, fees and losses) per year of average
balance.

| Credit tier | Loans | Default rate | Share of dollars lent | Share of expected loss | Avg APR | Annual return |
|---|---|---|---|---|---|---|
| Deep Subprime | 291 | 29.2% | 1% | 8% | 20.9% | +2.3% |
| Subprime | 2,033 | 16.1% | 11% | 36% | 17.8% | +5.2% |
| Near Prime | 2,413 | 6.6% | 15% | 24% | 12.7% | +4.6% |
| Prime | 5,527 | 2.5% | 38% | 22% | 8.0% | +2.0% |
| Super Prime | 4,578 | 0.8% | 34% | 7% | 5.3% | +0.3% |
| No Score | 158 | 8.9% | 1% | 2% | 12.1% | +3.0% |

Subprime loans carry a large share of the loss but earn the best return, because APRs
averaging 17.8% more than cover it. Super prime loans earn only
+0.3%: competitive rates leave almost no margin over
the cost of funds.

Tier alone hides risk, though. Within prime, loans in model band A (<3%)
returned +2.3% a year, while band C (7-15%)
returned -0.6%, although both were priced as "prime".

![Figure 8. Risk-adjusted return by credit tier and model risk band.](../outputs/figures/return_by_tier_band.png)

### Is each loan priced for its risk?

For every loan I solved for the APR at which expected profit is zero:

```
break-even APR = funding + servicing + (expected loss + origination cost) / balance
```

My cost assumptions are 3.5% a year for funding,
0.75% of the balance a year for servicing and
$350 to book a loan. The balance is measured in
dollar-years ($1 owed for one year). It allows for defaults that stop paying partway
through, and for early payoffs, which cut the average balance by
10% on new cars and 19% on used ones.
Loans with a 0% promotional APR are judged at the rate the lender actually earns after the
carmaker's subsidy.

**Example.** These two 2024 loans look alike to the lender: prime borrowers
with nearly the same credit score, a new car and nearly the same rate. The model also sees
that Loan B has less collateral behind it, and that its payment takes
18% of the borrower's income, against 7%
for Loan A:

|  | Loan A | Loan B |
|---|---|---|
| Credit score | 673 | 672 |
| Loan | $36K SUV, 48 months | $40K SUV, 72 months |
| Loan-to-value | 108% | 118% |
| Payment-to-income | 7% | 18% |
| Debt-to-income | 30% | 34% |
| PD | 2.1% | 9.9% |
| LGD | 56.8% | 65.4% |
| EAD | $27,938 | $33,995 |
| Expected loss (PD x LGD x EAD) | $336 | $2,193 |
| Break-even APR | 5.6% | 8.6% |
| APR charged | 6.6% | 6.6% |
| APR minus break-even | +1.0% | -2.0% |

At 6.6%, a lender should expect to lose money on Loan B.
Loan B did default within 24 months. A break-even rate describes the average of many such
loans, not one borrower.

**Results.** The 2024 loans played no part in building the model:

| APR | Loans | Avg APR | Break-even APR | Default rate | Annual return (95% interval) |
|---|---|---|---|---|---|
| Above break-even | 4,114 | 10.5% | 6.9% | 4.2% | +3.3% (+3.1% to +3.6%) |
| Up to 1 point below | 384 | 6.0% | 6.4% | 2.3% | +0.2% (-0.2% to +0.6%) |
| More than 1 point below | 210 | 9.8% | 13.4% | 20.0% | -3.8% (-6.0% to -1.8%) |

13% of the loans were priced below break-even. As a group
they lost money: -1.0% a year (95% interval
-1.8% to -0.3%). But the size of the gap matters. Loans up to a
point short came out about even (+0.2%). The
210 loans that were more than a point short returned
-3.8%, and 20% of them
defaulted. Bringing every loan up to break-even would have taken
$414K more interest over 24 months, and
77% of that is missing on those
210 loans. They are the ones to fix first.

**Can the break-even rate be trusted?** Realized returns rise steadily with the gap
between a loan's APR and its break-even APR, and land close to what the model expected.
Near break-even they were slightly better, because the model predicts a little too much
loss (section 12). That is one more reason to act only on gaps of more than a point.

![Figure 9. Expected and realized return by pricing margin.](../outputs/figures/return_by_margin.png)

**Most underpriced loans are for new cars.** New cars are
38% of the 2024 loans, but
78% of those below break-even. New-car rates are so
competitive that a little extra risk wipes out the margin:
42% of super prime new-car loans are below break-even, and
10% of prime ones.

**The APR ignores loan-to-value.** The simulated lender sets rates by
credit tier, term, year, and new or used. Loan-to-value is not on that list, and it
shows:

![Figure 10. The APR stays flat as loan-to-value rises; break-even does not.](../outputs/figures/ltv_pricing.png)

Across all tiers and years, the 787 loans above 120% returned
-0.1% a year, against
+2.3% for the rest. I built the lender this way, so the
lesson is that the method can find such a gap, not that real lenders leave one.

**Should the lender simply decline risky loans?** I picked the
profit-maximizing cutoff on 2022-2023 loans (approve if PD is at most
33%) and applied it to 2024. It approves
98.6% of loans and
adds only $130K of profit compared with
approving all of them. So a blunt decline rule is not the main lever: pricing is. One
caveat: every loan in this data was approved by the original lender, so I cannot say how
declined applicants would have performed (reject inference).

## 10. After a loan is booked: early warning

**Monthly roll rates** show where a loan goes the next month:

| From | Current | 30 days late | 60 days late | 90+ (default) | Paid off |
|---|---|---|---|---|---|
| Current | 96.0% | 2.4% | 0.0% | 0.0% | 1.6% |
| 30 days late | 54.6% | 29.0% | 16.4% | 0.0% | 0.0% |
| 60 days late | 21.4% | 0.0% | 49.0% | 29.5% | 0.0% |

At 30 days late, 55% of borrowers catch up by the next month. At
60 days only 21% do, and 30%
default. So the time to act is the first missed payment.

**Early-warning model.** This second model (a
logistic regression, tuned the same way) adds three features from
months 1-6 (number of late months, worst delinquency and share of payments made) and
predicts default in months 7-24. It only uses loans still open after month 6, so no
outcome leaks into the features. On the 4,227 such loans from 2024, AUC
improves from 0.820 with the origination score to
0.842 (95% interval for the gain: 0.010 to 0.036).

**A simple rule works too.** 9% of these loans had at least one
late payment in the first six months. 18% of them went on
to default, against 4% of the others. They account for
32% of later defaults.

## 11. Fair-lending check

Leaving age out of the model does not guarantee fair treatment, because other
features can move with age. Regulation B allows age in a sound scoring model but
does not allow it to count against applicants aged 62 or older [6].

**Features tied to age.** I removed credit history length (correlation
0.86 with age) and the first-time buyer flag
(-0.28). Cross-validated AUC was 0.8251
without them and 0.8254 with them, so little was lost. "Retired"
(0.62) stays as an employment type because it works in favor of older
borrowers: its odds ratio against salaried workers is 0.67.

**Results by age**, on all 15,000 loans. The impact ratio in
parentheses is a band's share with the better outcome (not reviewed, not repriced)
divided by the best band's share:

| Age | Loans | Predicted default | Actual default | Approved | Sent to review | Repriced |
|---|---|---|---|---|---|---|
| Under 25 | 607 | 8.6% | 8.2% | 96.2% | 41.4% (0.66) | 8.4% (1.00) |
| 25-39 | 6,578 | 6.2% | 6.5% | 98.1% | 29.3% (0.79) | 8.0% (1.00) |
| 40-61 | 6,253 | 4.4% | 4.1% | 99.2% | 18.5% (0.91) | 9.0% (0.99) |
| 62+ | 1,562 | 2.9% | 2.1% | 99.6% | 10.9% (1.00) | 11.1% (0.97) |

- **Accuracy.** In every band the prediction is within the margin of error of the
  actual rate, so the model does not overstate risk for any age group.
- **Approval.** At the cutoff from section 9, at least
  96% of every band is approved.
- **Review.** The review flag from section 6 would catch
  41% of borrowers under 25 but
  11% of those 62 or older. The impact ratio for the
  Under 25 and 25-39 bands is below 0.80, the "four-fifths" line borrowed
  from employment law [7]. The gap reflects real differences in default
  rates in this data, but a lender would still have to show the rule is necessary and look
  for a less one-sided alternative.
- **Repricing.** Raising the APR on loans more than a point below break-even reaches
  8% to 11% of
  every band. Repricing every loan below break-even would be less even:
  26% of borrowers 62 or older against
  17% of those under 25, because older borrowers hold
  more super prime loans with thin margins.

Age is the only protected trait in the data, so race and sex could not be tested.

## 12. How sure are these results?

### New random portfolios

Everything above comes from one random portfolio, so some of it could be luck. A real
lender cannot rerun history, but a simulation can. I created 20 more portfolios
with new random seeds, refit both models with the same settings and recomputed the
main results:

| Result | This report | Average of 20 redraws | Lowest to highest |
|---|---|---|---|
| AUC | 0.820 | 0.805 | 0.777 to 0.828 |
| AUC lead over the credit score alone | +0.019 | +0.021 | +0.009 to +0.033 |
| AUC lead over the random forest | +0.004 | +0.006 | -0.001 to +0.013 |
| Predicted minus actual default rate (points) | +0.3 | +0.6 | -0.1 to +1.0 |
| Predicted loss as a share of actual loss | 115% | 116% | 100% to 135% |
| Loans priced below break-even | 12.6% | 13.4% | 12.0% to 15.0% |
| Return on loans above break-even | +3.3% | +3.4% | +3.2% to +3.6% |
| Return on all loans below break-even | -1.0% | -0.6% | -1.3% to +0.0% |
| Return on loans more than 1 point below | -3.8% | -1.8% | -3.5% to -0.5% |
| Same, with January 2024 knowledge only | -2.5% | -1.4% | -3.7% to +0.1% |
| Return above 120% loan-to-value | -0.1% | +0.0% | -0.6% to +0.5% |
| Return up to 120% loan-to-value | +2.3% | +2.2% | +2.1% to +2.3% |
| Default rate after an early late payment | 18% | 19% | 14% to 22% |
| Loss given default, electric minus pickup (points) | +4.4 | +4.0 | +2.8 to +6.0 |

**The conclusions hold.** The model ranked loans better than the credit score alone in
all 20 portfolios, and better than the random forest in
19 of 20. Loans priced more than a point below break-even
lost money in all 20, and loans above 120% loan-to-value
always earned less than the rest. The AUCs range from 0.777
to 0.828. That spread is about as wide as the bootstrap interval in
section 6, so the interval was a fair measure of luck.

![Figure 11. Pricing results in this portfolio and in the redraws.](../outputs/figures/redraw_returns.png)

**The size of the pricing loss was partly bad luck.** Loans more than a point below
break-even returned -3.8% a year here, but
-1.8% on average, which is the better estimate.

**The model leans high.** It predicted too much loss in
18 of 20 redraws,
by 16% on average. It learned from 2022-2023 loans, which I
simulated as slightly riskier than 2024. A real lender faces the same problem when the
economy improves. The error is on the safe side for reserves, but it also makes some loans
look more underpriced than they are.

### Only what a lender knew in January 2024

The tests above look ahead: the model learned from defaults that nobody could have seen
yet when the 2024 loans were made. In January 2024 only
238 of the 540 training defaults had happened. I
refit everything on that history, and scaled the probabilities up because young loans have
not had time to default. The AUC on 2024 loans is 0.819 instead of
0.820. This version puts 5% of the loans
more than a point below break-even. They returned
-2.5% a year, and lost money in
19 of 20 redraws. So the pricing
check does not depend on hindsight. The loss forecast does get a little worse: in the
redraws it is 21% too high on average, compared with
16%.

### Other funding costs

The 3.5% funding rate is my assumption. In 2024 US banks as a whole
paid 2.61% to fund their earning assets, and banks that focus on consumer loans paid 3.84%
[8]. I repeated the 2024 pricing test with rates on both sides:

| Funding cost | Loans below break-even | Of those, new cars | Return, below (95% interval) | Return, above |
|---|---|---|---|---|
| 2.5% | 4.5% | 68% | -2.8% (-5.0% to -0.8%) | +4.0% |
| 3.5% | 12.6% | 78% | -1.0% (-1.8% to -0.3%) | +3.3% |
| 4.5% | 27.5% | 77% | -0.9% (-1.3% to -0.6%) | +3.0% |
| 5.5% | 43.6% | 68% | -1.3% (-1.6% to -1.0%) | +2.7% |

The share of loans below break-even moves a lot, so it should never be quoted without its
assumption. The pattern is steadier: at every rate most of these loans are for new cars,
and as a group they lose money.

### Simpler inputs

I refit the logistic regression without the features I built. With only the fields on the
application, the AUC on 2024 loans is 0.812. Adding the raw dollar
amounts (income, loan, payment, other debt and car value) gives
0.818. Replacing them with my ratios and depreciation features
gives 0.820. My features beat the dollar amounts in
19 of 20 redraws, but by only
0.004 on average, because the credit score does most of the work.

## 13. Power BI dashboard

`dashboard/AutoLoanRisk.pbip` has three pages, each with vintage, condition and
vehicle class filters:

- **Portfolio Overview** - default rate by credit tier, borrower segment and vehicle
  class.
- **Risk Drivers** - default rate by payment-to-income and loan-to-value, and
  predicted versus actual defaults on the 2024 loans.
- **Loss and Pricing** - return by tier and risk band, expected loss, and the share of
  loans below break-even or more than a point below it.

![Figure 12. The Portfolio Overview page. A preview drawn in Python from the dashboard's layout and data, not a Power BI screenshot.](../outputs/figures/dashboard_overview.png)

The pages cover all three years until a vintage is chosen, so the pricing page counts
20% of loans as underpriced, against 13% for
2024 alone. I assume the same 3.5% funding cost in every year, and
APRs were lower in 2022, when 32% of loans fell short.

## 14. Recommendations

1. **Price on risk within tiers.** Compare every APR with the loan's break-even APR
   before booking. Where it is more than a point short, reprice the loan or require more
   money down. In 2024 that was 210 loans
   (4%). Document the reason for each change (section 11).
2. **Charge for loan-to-value.** For prime loans the break-even APR rises from
   5.7% below 95% LTV to
   8.0% above 120%, but the rate charged
   barely moves. Raise the APR by a similar amount, or require more money down above
   120%. A lower cap would turn away good business: at 110-120% loans still returned
   +1.0% a year.
3. **Watch payment size.** Treat PTI of 16% or more as a manual review trigger,
   even for prime borrowers. Their default rate is 5.0%, against
   2.4% when the payment is under 8% of income.
4. **Act on the first late payment.** Call borrowers at 30 days. By 60 days only
   21% catch up in the next month.
5. **Plan for stress.** Reserves cover expected losses. Hold enough capital on top
   to absorb the $5.1M that the stress case adds.
   Banks must reserve for the whole loan term [9], so a real reserve
   would be higher than my 24-month figure.
6. **Monitor the model.** It usually predicts too much loss, because it learned from
   riskier years. Check calibration and the population stability index on each new
   vintage, and refit when either one drifts.

## 15. Limitations and next steps

- The data is simulated. Effects such as the size of the gig-work penalty come
  from my assumptions, not from evidence.
- The 24-month window misses later defaults, especially on 72-84 month loans, and
  charges the whole booking cost to the first two years. Balances still open at
  month 24 are counted at full value, even if late.
- Funding cost is one flat rate, although market rates rose sharply in 2022-2023.
- No macroeconomic variables (unemployment, interest rates) are in the model.
- Returns leave out late fees, and also the extra capital and collection staff that
  risky loans need, so subprime probably looks better here than it would on a
  lender's books.
- Next steps: test the pipeline on the loan-level files lenders publish through the
  SEC [1], try gradient boosting, and add a survival model for the timing of
  default.

## Appendix A. How realistic is the simulation?

**The loans.** I tuned the 2024 loans to look like US auto loans in the fourth quarter of
2024, as Experian reports them [2]:

| 2024 loans | New, simulated | New, published | Used, simulated | Used, published |
|---|---|---|---|---|
| Average loan | $42,442 | $41,572 | $25,697 | $26,468 |
| Average loan / average car value | 97.0% | 97.0% | 101.1% | 102.6% |
| Average monthly payment | $762 | $742 | $529 | $525 |
| Average APR | 6.51% | 6.35% | 12.06% | 11.62% |
| Average term in months | 69.0 | 68.0 | 68.5 | 67.2 |
| Average credit score | 750 | 748 | 682 | 691 |
| Super prime share | 45.7% | 46.9% | 22.1% | 22.6% |
| Prime share | 39.3% | 36.6% | 36.8% | 37.0% |
| Near prime share | 10.4% | 10.9% | 19.7% | 18.8% |
| Subprime and deep subprime share | 4.6% | 5.7% | 21.4% | 21.7% |

I did not tune loan size within credit tiers, so that is a check: in every tier with at
least 50 loans, my average loan is within 13% of Experian's.

Experian also reports an average loan-to-value of 110% for new cars and 117% for used
cars, above my 98% and 102%. I could not match both
that and the second row of the table, so Experian must measure car values differently
there. I matched the averages in the table.

**What happens after booking**, for all my loans:

| Measure | Simulated | Published | Source |
|---|---|---|---|
| 30 days late in a typical month | 3.07% | 3.17% | [2] |
| 60 days late in a typical month | 0.91% | 0.99% | [2] |
| 60 days late, used cars / new cars | 2.1 times | 2.0 times | [2] |
| 60 days late, compacts and sedans / SUVs | 2.1 times | 1.8 times | [2] |
| 60 days late, pickups / SUVs | 1.1 times | 0.9 times | [2] |
| Reaching 90+ days late, per year | 3.11% | 2.96% | [10] |
| Ever 60+ days late, credit score up to 620 | 24% | 27% | [11] |
| Paid off early, first 12 months | 17% | 15% | [12] |
| Paid off early, months 13-24 of 72-month loans | 16% | 18% | [12] |
| Recovered after a default, credit score above 660 | 48% | 49% | [13] |
| Recovered after a default, credit score up to 600 | 41% | 36% | [13] |
| Average debt left after the car is sold | $13,180 | $11,340 | [14] |

- **Late payments.** Experian covers loans and leases of every age, while mine are at
  most two years old. Its rates by type of car do not average to its total, so I compare
  only the ratios between them. The New York Fed measures balances; I count loans. The
  CFPB followed subprime loans made in 2014-2016 for three years, mine run for two, and I
  did not tune to that row.
- **Early payoffs.** The Federal Reserve study also finds that new-car loans are paid off
  about half as often as comparable used-car loans, which I built in.
- **Recoveries.** KBRA reports on pools of prime and non-prime loans. The credit score
  limits in those rows are my translation. More debt is left after a sale in my data,
  partly because all my defaults fall in the first two years, when borrowers still owe the
  most.
- **Loss level.** My 2024 loans lost 1.4% of their average balance a year
  (new cars 1.0%, used cars 1.9%). Ally Financial, a large
  US auto lender, charged off 2.16% in 2024 [15], with more used cars in its mix:
  69% of its retail volume that year, against
  50% here.

**Depreciation.** The residual value guide (`src/config.py`) follows two
studies. The pattern by age is from the Bureau of Labor Statistics [16]: cars lost
24% of their value in the first year, about 12% in each of the next six and about 8% a year
from then to age ten. So in my guide a car loses value twice as fast in year 1 as in years
2-7, and 40% more slowly after that. The level of each class follows iSeeCars
[17]:

| Vehicle class | Year 1 | Years 2-7, each | Later, each | First five years | Published, five years |
|---|---|---|---|---|---|
| Electric | 26.8% | 13.4% | 8.0% | 58.8% | 58.8% |
| Luxury | 23.0% | 11.5% | 6.9% | 52.8% | n/a |
| SUV | 20.8% | 10.4% | 6.2% | 49.0% | 48.9% |
| Sedan | 18.0% | 9.0% | 5.4% | 43.8% | n/a |
| Pickup | 16.2% | 8.1% | 4.9% | 40.2% | 40.4% |
| Compact | 15.0% | 7.5% | 4.5% | 37.8% | n/a |

iSeeCars has no figure for compacts, sedans or luxury cars. I chose those three so that
the average over my loans (46.4%) stays close to its
45.6% for all cars. Both studies adjust for inflation and my
simulation does not, so its cars lose dollars somewhat faster than real ones.

## References

All links accessed December 2026.

1. U.S. Securities and Exchange Commission, Regulation AB, Schedule AL, [17 CFR 229.1125](https://www.law.cornell.edu/cfr/text/17/229.1125).
2. Experian, "State of the Automotive Finance Market, Q4 2024," pages 9-11, 15-16, 19-20, 28, 32-33, 41, 43, 46-47, 53 and 54. [experian.com](https://experian.com/content/dam/noindex/na/us/automotive/finance-trends/2024/experian-safm-q4-2024.pdf)
3. Experian, "Bad Credit Car Loan Rates for November 2024" (average rates by credit tier, second quarter of 2024). [experian.com](https://www.experian.com/blogs/ask-experian/bad-credit-car-loan-interest-rates/)
4. Board of Governors of the Federal Reserve System, "A Note on Recent Dynamics of Consumer Delinquency Rates," FEDS Notes, November 24, 2025, data for Figure 1. [federalreserve.gov](https://www.federalreserve.gov/econres/notes/feds-notes/a-note-on-recent-dynamics-of-consumer-delinquency-rates-accessible-20251124.htm)
5. Cox Automotive, "Wholesale Used-Vehicle Prices Increase in December" (Manheim Used Vehicle Value Index), January 9, 2023. [coxautoinc.com](https://www.coxautoinc.com/market-insights/december-2022-muvvi/)
6. Consumer Financial Protection Bureau, Regulation B (Equal Credit Opportunity Act), [12 CFR 1002.6(b)(2)](https://www.law.cornell.edu/cfr/text/12/1002.6).
7. Uniform Guidelines on Employee Selection Procedures, [29 CFR 1607.4(D)](https://www.law.cornell.edu/cfr/text/29/1607.4).
8. Federal Deposit Insurance Corporation, "Quarterly Banking Profile, Fourth Quarter 2024," Table III-A, cost of funding earning assets. [fdic.gov](https://www.fdic.gov/quarterly-banking-profile/quarterly-banking-profile-fourth-quarter-2024.pdf)
9. Office of the Comptroller of the Currency, Federal Reserve, FDIC and NCUA, "Interagency Policy Statement on Allowances for Credit Losses." [federalreserve.gov](https://www.federalreserve.gov/frrs/guidance/interagency-policy-statement-on-allowances-for-credit-losses.htm)
10. Federal Reserve Bank of New York, "Household Debt Balances Continue Steady Increase; Delinquency Transition Rates Remain Elevated for Auto and Credit Cards," press release, February 13, 2025. [newyorkfed.org](https://www.newyorkfed.org/newsevents/news/research/2025/20250213)
11. Consumer Financial Protection Bureau, "Data Point: Subprime Auto Loan Outcomes by Lender Type," September 2021, page 24. [consumerfinance.gov](https://files.consumerfinance.gov/f/documents/cfpb_subprime-auto_data-point_2021-09.pdf)
12. Katcher, Li, Mezza and Ramos, "One Month Longer, One Month Later? Prepayments in the Auto Loan Market," Finance and Economics Discussion Series 2024-056, Federal Reserve Board, July 2024, table 4 and page 23. [doi.org](https://doi.org/10.17016/FEDS.2024.056)
13. KBRA, "Auto Loan ABS Indices: December 2023," January 18, 2024. [kbra.com](https://www.kbra.com/publications/GKbCmmMW)
14. Consumer Financial Protection Bureau, "Repossession in Auto Finance," January 2025, pages 4 and 14. [consumerfinance.gov](https://files.consumerfinance.gov/f/documents/cfpb_report-repossession-in-auto-finance_2025-01.pdf)
15. Ally Financial, "Ally Financial Reports Fourth Quarter and Full-Year 2024 Financial Results," press release (Form 8-K, Exhibit 99.1), January 2025. [sec.gov](https://www.sec.gov/Archives/edgar/data/40729/000119312525009950/d891549dex991.htm)
16. U.S. Bureau of Labor Statistics, "A Consumption Measure for Automobiles," Monthly Labor Review, January 2024, chart 1. [bls.gov](https://www.bls.gov/opub/mlr/2024/article/a-consumption-measure-for-automobiles.htm)
17. iSeeCars, "The Top 25 Cars That Hold Their Value Best - and the 25 Worst," 2025 figures. [iseecars.com](https://www.iseecars.com/cars-that-hold-their-value-study)
