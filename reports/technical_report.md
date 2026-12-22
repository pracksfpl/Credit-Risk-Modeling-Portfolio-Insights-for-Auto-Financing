# Credit Risk Modeling and Portfolio Insights for Auto Financing

*Predicting 24-month default on a simulated auto-loan portfolio*

## Summary

This project builds a model that estimates the chance an auto loan defaults
(90+ days past due) within 24 months, and uses those probabilities to find where a
lender takes more risk than it is paid for. The data is **simulated**:
15,000 loans worth $480.4M, originated 2022-2024 and
tuned to published US figures.

**Main findings**

- **The model beats the credit score alone.** On 2024 loans it never saw, the
  logistic regression reaches an AUC of 0.806, against
  0.775 for the score. The riskiest 20% of loans hold
  62% of all defaults. The strongest predictors
  are credit score, loan-to-value and recent delinquencies.
- **Vehicle class mostly shows who buys the car.** Compacts and sedans default almost
  twice as often as SUVs, but mainly because buyers with weaker credit choose them.
- **Losses are concentrated.** Expected loss is $11.4M
  (2.4% of dollars lent). Subprime and deep subprime are
  13% of lending and
  51% of that loss. A stress test sized on
  past shocks raises it by 42%.
- **Some loans are priced too low for their risk.** 4% of
  2024 loans carried an APR more than a point below the model's break-even rate. They
  returned -3.9% a year, against
  +3.5% for the loans above break-even. They lost
  $320K, equal to
  5% of the profit on all 2024 loans.
- **The APR ignores loan-to-value, but the risk does not.** Loans above 120% returned
  +1.2% a year, against
  +2.5% for all others. In
  39% of them the buyer had added debt from an old
  car.
- **The conclusions are not luck.** I repeated the analysis on 20 new random
  portfolios. The model beat the credit score in all 20.
  Loans priced more than a point too low lost money in
  all 20, although less than here: -2.2% a
  year on average (section 12).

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
732 loans that defaulted. `docs/data_dictionary.md` defines every
column, and `python run_pipeline.py` rebuilds the data and every result in this report.

**Portfolio at a glance:** 15,000 loans, average loan
$32K, average credit score 707, average APR
9.6%, 24-month default rate 4.9%.

**How the simulation works**

- Credit scores follow the published share of auto loans in each credit tier
  [2]. Borrowers with more income and a longer credit history tend to
  score higher.
- Every buyer has a type of car and a budget. The lender caps the new payment at
  20% and total debt at 55% of gross monthly
  income, and
  buyers who cannot afford the car they want settle for an older one. Weaker credit goes
  with smaller budgets, so these buyers choose used cars, compacts and sedans more often.
- Vehicle class has no effect of its own on default, but some classes lose value faster.
- The loan covers the price, sales tax, fees and any debt left on a traded-in car, less
  the down payment. The share of buyers who trade in a car, and how much they still owe
  on it, follow a study by the CFPB [3].
- APRs start from published averages by credit tier for new and used cars
  [4], then vary with loan length and origination year. Some
  new-car loans carry a 0% promotional rate, and the carmaker pays the lender the
  interest it gives up. Borrowers with thin credit files have no score, so they are
  priced as near prime.
- Each month a loan can stay current, fall 30, 60 or 90+ days behind, catch up, or be
  paid off early. Income shocks such as a job loss and negative equity push loans toward
  default, plus random noise that no model can see.
- Loans made in 2022, and to a lesser extent 2023, carry slightly more risk than
  2024 loans. Used-car buyers in 2022 also paid inflated prices that fell afterwards.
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
27% and 13%. These figures are
adjusted for inflation but loan balances are not, so I add 3% a
year back when I project what a car will be worth.

The final models use 14 numeric and
3 categorical features. I left some out on purpose:

- **Age**, because it is protected under the Equal Credit Opportunity Act.
- **Credit history length and first-time buyer**, because they move with age and did not
  make the model more accurate (section 11).
- **APR**, because the lender sets it from its own view of risk, so using it to
  predict risk would be circular.
- **Vehicle class and new or used**, because the depreciation rate is calculated from
  the class and age of the car. With all of them in the model, a regression could not
  tell their effects apart.
- **Mileage and trade-in**, because mileage follows the age of the car, and a trade-in
  matters through the loan-to-value.
- **Down payment %, loan amount and projected LTV at month 24**, because they
  duplicated other features. The largest variance inflation factor left is
  4.1.

## 4. Exploring the data

![Figure 1. Default rate by credit tier, borrower segment and vehicle class.](../outputs/figures/default_by_group.png)

Credit tier separates risk far better than borrower segment or vehicle class. But there
is a lot of variation inside each tier. Among prime borrowers, the default rate is
1.5% when the payment is under 8% of income and
6.3% when it is 16% or more. For subprime borrowers,
a loan-to-value of 120% or more goes with a
25% default rate, compared with
11% at 95-110%.

![Figure 2. Affordability and collateral matter within each tier.](../outputs/figures/risk_heatmaps.png)

**Vehicle class looks like a driver of default, but it mostly shows who buys
the car.** Compacts and sedans default almost twice as often as SUVs, but their buyers
have the lowest credit scores. To separate the two, I gave every loan the average default
rate of its credit tier (last column). The borrowers' tiers alone reproduce every class's
default rate to within 1.1 points:

| Vehicle class | Average credit score | Default rate | Rate expected from credit tier |
|---|---|---|---|
| Sedan | 670 | 7.8% | 6.9% |
| Compact | 666 | 7.6% | 6.9% |
| SUV | 717 | 4.2% | 4.3% |
| Pickup | 718 | 4.0% | 4.3% |
| Luxury | 722 | 3.5% | 4.1% |
| Electric | 745 | 2.2% | 3.3% |

What the vehicle does change is how much is lost after a default (section 8).

**Negative equity.** In the first years a car loses value faster than an ordinary loan
pays down. On average, electric loans are projected to be underwater for
19 months, against 9 months for
pickup loans.

Some buyers start out behind. 12% still owed
more on their old car than it was worth, and added the difference to the new loan.
8.7% of them defaulted, against 2.9% of
buyers whose old car was worth more than the debt on it. Weaker credit is only part of the
reason, because the gap is also there among prime borrowers alone
(4.3% against 1.6%). The old debt
also raises the loan-to-value, to 119% on average against
93%.

![Figure 3. The same loan is underwater far longer if the car loses value fast.](../outputs/figures/negative_equity.png)

**Loan length.** Longer loans default more often:
6.9% of 84-month loans against
1.6% of 36-month loans. Length is only part of the
reason, because borrowers with better credit choose shorter loans (average score
764 at 36 months, 693 at 84).

**Vintages.** The 2022, 2023 and 2024 vintages defaulted at
4.9%, 4.8% and 4.9%.
I simulated 2022 as slightly riskier, but a difference that small is lost in the noise of
one portfolio (chi-square test, p = 0.96). In section 12 I
redraw the portfolio 20 times, and 2022 is the worst year in
15 of 20.

![Figure 4. Cumulative default by months on book.](../outputs/figures/vintage_curves.png)

## 5. Modeling approach

**Out-of-time split.** I trained on 2022-2023 originations
(10,319 loans, 4.9% default) and
tested on 2024 originations (4,681 loans,
4.9% default). A random split would mix future loans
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
predicted 1.1% default for super prime loans when
0.8% defaulted. I gave the credit score, PTI, DTI and LTV a
smooth curve (a spline). That moved the super prime prediction to
1.0% and lowered cross-validated log loss from
0.1560 to 0.1552.

**Cross-validation results**

| Stage | Model | Best settings | CV AUC (± SD of folds) | CV log loss |
|---|---|---|---|---|
| origination | Logistic Regression | alpha = 100 | 0.836 (± 0.021) | 0.1552 |
| origination | Random Forest | features = sqrt, leaf = 25 | 0.830 (± 0.020) | 0.1566 |
| early warning | Logistic Regression | alpha = 300 | 0.859 (± 0.005) | 0.1482 |
| early warning | Random Forest | features = sqrt, leaf = 10 | 0.854 (± 0.008) | 0.1493 |

The champion (logistic regression) was chosen on cross-validation log
loss, not on its 2024 results.

## 6. Results on 2024 loans

| Model | AUC | 95% CI | KS | PR-AUC | Brier |
|---|---|---|---|---|---|
| Logistic Regression | 0.806 | 0.777-0.831 | 0.458 | 0.213 | 0.0423 |
| Random Forest | 0.795 | 0.766-0.821 | 0.447 | 0.185 | 0.0429 |
| Credit score only | 0.775 | 0.743-0.805 | 0.427 | 0.166 | 0.0436 |

The logistic regression's AUC is higher than the credit score's by 0.016 to 0.048 (95%
bootstrap interval), and higher than the random forest's by 0.002 to 0.020. The forest
was at a disadvantage, though: I simulated risk mostly as a sum of separate effects, which
suits a logistic regression. On real loans the order could reverse.

![Figure 5. ROC and precision-recall curves on the test vintage.](../outputs/figures/roc_pr_curves.png)

Precision looks low because only 4.9% of loans default:
even a good model flags many borrowers who end up paying.

**Calibration.** The average predicted probability is
5.0% against an actual rate of 4.9%. With
4,681 loans the margin of error is
0.6 points, so this vintage alone shows no problem.
In the redraws of section 12, though, the model predicts 0.5 points too much
on average. The score distribution barely moved (population stability index
0.003; under 0.10 is considered stable).

**Ranking power.** The riskiest 10% of loans default at
20.7% and contain
43% of all defaults. The safest half default at
1.1%.

**As a review flag.** Suppose loans with a predicted probability of at least
4.7% (the KS-optimal point on training data) go to manual
review. That flags 28% of loans, catches
69% of defaults, and is right 12% of
the time.

![Figure 6. Predicted against actual default rate, and share of defaults captured.](../outputs/figures/calibration.png)

## 7. What predicts default

Permutation importance measures how much AUC drops when one feature is shuffled. I
measured it on loans the model had not seen, the five held-out folds and the 2024
vintage, and averaged the six results. One group alone has too few defaults to rank
the smaller effects.

Credit score matters most by far in both models. Next come loan-to-value and recent delinquencies in
the logistic regression, and recent delinquencies and card utilization in the forest. The black lines
of the smaller effects overlap, so their exact order is uncertain.

![Figure 7. Permutation importance, top ten features.](../outputs/figures/feature_importance.png)

For direction and size I refit a plain straight-line logistic regression with
statsmodels, so each effect is a single number. Numeric features are
standardized, so each odds ratio is the effect of a one standard deviation
increase, holding the others fixed. Statistically significant effects (p < 0.05),
strongest first:

| Feature | Odds ratio | 95% CI | p-value | Average of 20 redraws |
|---|---|---|---|---|
| Gig/Contract (vs. Salaried) | 2.17 | 1.47-3.21 | <0.001 | 1.72 |
| Credit score | 0.47 | 0.40-0.57 | <0.001 | 0.49 |
| Loan-to-value | 1.58 | 1.23-2.04 | <0.001 | 1.42 |
| Self-Employed (vs. Salaried) | 1.44 | 1.06-1.97 | 0.019 | 1.32 |
| Hourly (vs. Salaried) | 1.36 | 1.08-1.72 | 0.009 | 1.30 |
| Recent delinquencies | 1.19 | 1.10-1.28 | <0.001 | 1.09 |
| Debt-to-income | 1.15 | 1.01-1.30 | 0.034 | 1.24 |

I tested 22 effects, so about 1 would pass p < 0.05 by luck
alone. The last column is a stronger check: it averages the same regression over
20 new random portfolios (section 12). Most effects fall within the range of those redraws, but not "Recent delinquencies" (1.19 here, 1.09 on average): a small p-value does not mean the size is right.

Of the features I engineered, LTV and DTI add to the credit score. PTI is not significant
here (p = 0.10), partly because it shares the monthly payment with DTI, but
its odds ratio was above 1 in 19 of 20 redraws. The
depreciation rate adds almost nothing: its odds ratio is 1.01
here and averages 1.05 in the redraws.
The car matters more after a default, when it decides how much the lender gets back
(section 8).

## 8. Expected loss

Expected loss = PD x LGD x EAD, estimated from training-vintage defaults only:

- **PD** (probability of default) comes from the model.
- **EAD** (exposure at default) is the scheduled balance after
  12 payments, the median number made before default.
- **LGD** (loss given default) is the share of that balance not recovered after the
  auction and $900 of repossession fees. It depends on what the
  car is worth by then, so a linear regression predicts it from the loan-to-value
  expected at the time of default. Every extra 10 points add
  4.6 points of LGD. If a car sells for more than the debt
  and fees, the surplus belongs to the borrower, not the lender.

| Vehicle class | LTV at origination | Expected LTV at default | Average LGD |
|---|---|---|---|
| Electric | 99% | 106% | 57% |
| Sedan | 106% | 100% | 54% |
| SUV | 101% | 100% | 54% |
| Compact | 106% | 99% | 53% |
| Luxury | 99% | 99% | 53% |
| Pickup | 99% | 93% | 51% |

Here the depreciation rate matters. Electric-car loans start with a low LTV, but the cars
lose value so fast that these loans end up with the highest one. So if a typical
electric-car loan defaults, the lender expects to lose 57% of the
balance, against 51% on a typical pickup loan.

Across the portfolio, expected loss is $11.4M
(2.37% of dollars lent).

**Back-test.** For the 2024 loans the method predicted
$3.6M of losses, and $3.3M actually
occurred. The prediction is within the margin of error (95% interval for the actual
figure: $2.9M to $3.8M). Section 12 shows that the method usually predicts
too much, because it learned from the riskier 2022-2023 loans.

| Credit tier | Loans | Predicted default | Actual default | Predicted loss | Actual loss |
|---|---|---|---|---|---|
| Deep Subprime | 92 | 30.2% | 32.6% | $324K | $317K |
| Subprime | 667 | 15.7% | 13.0% | $1.6M | $1.3M |
| Near Prime | 743 | 6.3% | 6.2% | $735K | $689K |
| Prime | 1,731 | 2.3% | 3.1% | $718K | $810K |
| Super Prime | 1,392 | 1.0% | 0.8% | $259K | $202K |
| No Score | 56 | 3.8% | 1.8% | $37K | $6,668 |

**Stress test.** I sized the stress case on two real shocks. Between the end of 2006 and
early 2009, the share of US auto-loan balances at least 30 days late rose from 3.42% to
4.57%, which is 35% higher odds [5]. During 2022, wholesale
used-car prices fell 14.9%, the largest yearly drop in the index's history up to then
[6]. So I raised every loan's odds of default by
35% and cut auction proceeds by
15%, both at once. Expected loss rises from
$11.4M to $16.2M
(+42%), and the subprime loss rate from
8.6% to 12.0%. This assumes that
defaults rise in step with late payments.

## 9. Pricing

Return here is realized 24-month profit (interest collected minus funding at
3.5%, servicing, fees and losses) per year of average
balance.

| Credit tier | Loans | Default rate | Share of dollars lent | Share of expected loss | Avg APR | Annual return |
|---|---|---|---|---|---|---|
| Deep Subprime | 299 | 32.1% | 1% | 10% | 21.0% | +0.8% |
| Subprime | 2,037 | 14.5% | 11% | 41% | 17.9% | +5.9% |
| Near Prime | 2,397 | 6.5% | 15% | 21% | 12.8% | +4.9% |
| Prime | 5,483 | 2.6% | 38% | 20% | 8.0% | +2.0% |
| Super Prime | 4,629 | 0.8% | 34% | 8% | 5.4% | +0.4% |
| No Score | 155 | 3.2% | 1% | 1% | 12.7% | +6.5% |

Subprime loans carry a large share of the loss but still returned
+5.9% a year, against +2.0% for prime
loans, because APRs averaging 17.9% more than cover it. That stops
working one tier down: 32% of deep subprime loans defaulted, and
an average APR of 21.0% left a return of only
+0.8%. Super prime loans earned
+0.4%: competitive rates leave almost no margin over the
cost of funds.

Tier alone hides risk, though. Within prime, loans in model band A (<3%)
returned +2.2% a year, while band C (7-15%)
returned +0.5%, although both were priced as "prime".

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
16% of the borrower's income, against 5%
for Loan A:

|  | Loan A | Loan B |
|---|---|---|
| Credit score | 681 | 682 |
| Loan | $30K SUV, 72 months | $69K Electric, 72 months |
| Loan-to-value | 85% | 128% |
| Payment-to-income | 5% | 16% |
| Debt-to-income | 45% | 45% |
| PD | 2.4% | 8.4% |
| LGD | 50.1% | 76.7% |
| EAD | $25,712 | $59,692 |
| Expected loss (PD x LGD x EAD) | $306 | $3,845 |
| Break-even APR | 5.7% | 8.3% |
| APR charged | 6.9% | 6.9% |
| APR minus break-even | +1.2% | -1.4% |

At 6.9%, a lender should expect to lose money on Loan B.
Loan B did default within 24 months. A break-even rate describes the average of many such
loans, not one borrower.

**Results.** The 2024 loans played no part in building the model:

| APR | Loans | Avg APR | Break-even APR | Default rate | Annual return (95% interval) |
|---|---|---|---|---|---|
| Above break-even | 4,142 | 10.7% | 6.9% | 4.3% | +3.5% (+3.3% to +3.8%) |
| Up to 1 point below | 360 | 5.9% | 6.4% | 3.3% | -0.4% (-1.2% to +0.2%) |
| More than 1 point below | 179 | 11.8% | 15.9% | 20.1% | -3.9% (-7.0% to -1.1%) |

12% of the loans were priced below break-even. As a group
they lost money: -1.4% a year (95% interval
-2.5% to -0.4%). But the size of the gap matters. Loans up to a
point short came out about even (-0.4%). The
179 loans that were more than a point short returned
-3.9%, and 20% of them
defaulted. They lost $320K, equal to
5% of the profit on all 2024 loans. They are
the ones to fix first.

**A higher rate is not always the answer.** At the break-even APR, the average payment on
those 179 loans goes from $650 to
$721 a month. That is harder to pay, so the model's average
PD rises from 21.8% to 24.8%, and
39 of the loans would break the lender's own limits on payments and
debt. Those borrowers need a bigger down payment or a smaller loan. If neither is
possible, the lender should decline.

**Can the break-even rate be trusted?** Realized returns rise steadily with the gap
between a loan's APR and its break-even APR, and land close to what the model expected.
But the model usually predicts a little too much loss (section 12), so a loan just below
break-even may be priced well enough. That is one more reason to act only on gaps of more
than a point.

![Figure 9. Expected and realized return by pricing margin.](../outputs/figures/return_by_margin.png)

**Most underpriced loans are for new cars.** New cars are
34% of the 2024 loans, but
69% of those below break-even. New-car rates are so
competitive that a little extra risk wipes out the margin:
41% of super prime new-car loans are below break-even, and
8% of prime ones.

**The APR ignores loan-to-value.** The simulated lender sets rates by
credit tier, term, year, and new or used. Loan-to-value is not on that list, and it
shows. The average APR rises a little with it, but only because more of the loans with a
high loan-to-value are for used cars:

![Figure 10. The APR barely moves as loan-to-value rises; break-even climbs.](../outputs/figures/ltv_pricing.png)

Across all tiers and years, the 2,184 loans above 120% returned
+1.2% a year, against
+2.5% for the rest. In
39% of them the buyer had added debt from an old car. I
built the lender this way, so the lesson is that the method can find such a gap, not that
real lenders leave one.

**Should the lender simply decline risky loans?** I picked the most
profitable cutoff on 2022-2023 loans (approve if PD is at most
28%) and applied it to 2024. It declines
126 loans but adds only $27K of profit,
because the high interest on them nearly covers their losses. Even the best cutoff picked
in hindsight adds less ($141K) than the
$320K that the badly priced loans lost, and that is also true in
16 of 20 redraws (section 12). So the main
lever is the price, not the approval. One caveat: every loan in this data was approved by
the original lender, so I cannot say how declined applicants would have performed (reject
inference).

## 10. After a loan is booked: early warning

**Monthly roll rates** show where a loan goes the next month:

| From | Current | 30 days late | 60 days late | 90+ (default) | Paid off |
|---|---|---|---|---|---|
| Current | 96.0% | 2.4% | 0.0% | 0.0% | 1.6% |
| 30 days late | 54.3% | 30.2% | 15.6% | 0.0% | 0.0% |
| 60 days late | 21.1% | 0.0% | 50.9% | 28.0% | 0.0% |

At 30 days late, 54% of borrowers catch up by the next month. At
60 days only 21% do, and 28%
default. So the time to act is the first missed payment.

**Early-warning model.** This second model (a
logistic regression, tuned the same way) adds three features from
months 1-6 (number of late months, worst delinquency and share of payments made) and
predicts default in months 7-24. It only uses loans still open after month 6, so no
outcome leaks into the features. On the 4,246 such loans from 2024, AUC
improves from 0.808 with the origination score to
0.829 (95% interval for the gain: 0.009 to 0.033).

**A simple rule works too.** 8% of these loans had at least one
late payment in the first six months. 19% of them went on
to default, against 3% of the others. They account for
33% of later defaults, which cost
$997K. If phone calls prevented one in ten of those defaults, they
would save about $280 for each of the
356 borrowers called.

## 11. Fair-lending check

Leaving age out of the model does not guarantee fair treatment, because other
features can move with age. Regulation B allows age in a sound scoring model but
does not allow it to count against applicants aged 62 or older [7].

**Features tied to age.** I removed credit history length (correlation
0.86 with age) and the first-time buyer flag
(-0.28). Cross-validated AUC was 0.8364
without them and 0.8364 with them, so nothing was lost. "Retired"
(0.62) stays as an employment type, because a lender needs to know how
steady the income is. The accuracy check below shows that it does not make the model
overstate the risk of older borrowers.

**Results by age**, on all 15,000 loans. The impact ratio in
parentheses is a band's share with the better outcome (not reviewed, not repriced)
divided by the best band's share:

| Age | Loans | Predicted default | Actual default | Approved | Sent to review | Repriced |
|---|---|---|---|---|---|---|
| Under 25 | 607 | 7.7% | 8.9% | 94.7% | 44.5% (0.64) | 7.2% (1.00) |
| 25-39 | 6,578 | 6.0% | 5.8% | 96.3% | 33.2% (0.76) | 8.1% (0.99) |
| 40-61 | 6,253 | 4.0% | 4.1% | 98.4% | 22.1% (0.89) | 8.3% (0.99) |
| 62+ | 1,562 | 2.8% | 2.6% | 99.1% | 12.6% (1.00) | 9.5% (0.98) |

- **Accuracy.** In every band the prediction is within the margin of error of the
  actual rate, so the model does not overstate risk for any age group.
- **Approval.** At the cutoff from section 9, at least
  94.7% of every band is approved.
- **Review.** The review flag from section 6 would catch
  44% of borrowers under 25 but
  13% of those 62 or older. The impact ratio for the
  Under 25 and 25-39 bands is below 0.80, the "four-fifths" line borrowed
  from employment law [8]. The gap reflects real differences in default
  rates in this data, but a lender would still have to show the rule is necessary and look
  for a less one-sided alternative.
- **Repricing.** Raising the APR on loans more than a point below break-even reaches
  7% to 10% of
  every band. Repricing every loan below break-even would be less even:
  24% of borrowers 62 or older against
  13% of those under 25, because older borrowers hold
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
| AUC | 0.806 | 0.824 | 0.800 to 0.851 |
| AUC lead over the credit score alone | +0.031 | +0.024 | +0.013 to +0.034 |
| AUC lead over the random forest | +0.011 | +0.008 | +0.000 to +0.014 |
| Predicted minus actual default rate (points) | +0.2 | +0.5 | +0.0 to +1.3 |
| Predicted loss as a share of actual loss | 109% | 114% | 99% to 129% |
| Loans priced below break-even | 11.5% | 11.7% | 9.8% to 13.0% |
| Return on loans above break-even | +3.5% | +3.4% | +3.0% to +3.6% |
| Return on all loans below break-even | -1.4% | -0.8% | -1.3% to +0.0% |
| Return on loans more than 1 point below | -3.9% | -2.2% | -3.8% to -0.2% |
| Same, with January 2024 knowledge only | -3.3% | -2.1% | -3.9% to -0.1% |
| Return above 120% loan-to-value | +1.2% | +0.9% | +0.3% to +1.5% |
| Return up to 120% loan-to-value | +2.5% | +2.5% | +2.3% to +2.6% |
| Default rate after an early late payment | 19% | 19% | 17% to 22% |
| Loss given default, electric minus pickup (points) | +6.1 | +6.0 | +4.0 to +7.0 |

**The conclusions hold.** The model ranked loans better than the credit score alone in
all 20 portfolios, and better than the random forest in
all 20. Loans priced more than a point below break-even
lost money in all 20, and loans above 120% loan-to-value
always earned less than the rest. The AUCs range from 0.800
to 0.851. That spread is about as wide as the bootstrap interval in
section 6, so the interval was a fair measure of luck.

![Figure 11. Pricing results in this portfolio and in the redraws.](../outputs/figures/redraw_returns.png)

**The size of the pricing loss was partly bad luck.** Loans more than a point below
break-even returned -3.9% a year here, a bigger loss than in any of the
redraws. Their average, -2.2%, is the better estimate. In dollars
that is $198K instead of $320K. At the break-even APR,
14% of those loans would break the payment limits, instead of
22%.

**The model leans high.** It predicted too much loss in
19 of 20 redraws,
by 14% on average. It learned from 2022-2023 loans, which I
simulated as slightly riskier than 2024. A real lender faces the same problem when the
economy improves. The error is on the safe side for reserves, but it also makes some loans
look more underpriced than they are.

### Only what a lender knew in January 2024

The tests above look ahead: the model learned from defaults that nobody could have seen
yet when the 2024 loans were made. In January 2024 only
211 of the 504 training defaults had happened. I
refit everything on that history, and scaled the probabilities up because young loans have
not had time to default. The AUC on 2024 loans is 0.805 instead of
0.806. This version puts 4% of the loans
more than a point below break-even. They returned
-3.3% a year, and lost money in
all 20 redraws. So the pricing
check does not depend on hindsight. The loss forecast does get a little worse: in the
redraws it is 15% too high on average, compared with
14%.

### Other funding costs

The 3.5% funding rate is my assumption. In 2024 US banks as a whole
paid 2.61% to fund their earning assets, and banks that focus on consumer loans paid 3.84%
[9]. I repeated the 2024 pricing test with rates on both sides:

| Funding cost | Loans below break-even | Of those, new cars | Return, below (95% interval) | Return, above |
|---|---|---|---|---|
| 2.5% | 3.8% | 53% | -2.9% (-6.0% to -0.1%) | +4.2% |
| 3.5% | 11.5% | 69% | -1.4% (-2.5% to -0.4%) | +3.5% |
| 4.5% | 24.6% | 70% | -1.2% (-1.7% to -0.7%) | +3.2% |
| 5.5% | 40.6% | 62% | -1.5% (-1.8% to -1.1%) | +2.9% |

The share of loans below break-even moves a lot, so it should never be quoted without its
assumption. The pattern is steadier: at every rate most of these loans are for new cars,
and as a group they lose money.

### Do the features I built help?

With only the fields on the application, the AUC on 2024 loans is
0.787. Adding raw dollar amounts (income, loan, payment, other debt and
car value) gives 0.807, and using my ratios and depreciation
features instead gives 0.806. My features beat the dollar amounts
in 16 of 20 redraws, but by only 0.003 on average.
Their real advantage is that a ratio is easier to explain, and to set a limit on, than five
dollar amounts.

## 13. Power BI dashboard

`dashboard/AutoLoanRisk.pbip` has three pages, each with vintage, condition and
vehicle class filters:

- **Portfolio Overview** - default rate by credit tier, borrower segment and vehicle
  class.
- **Risk Drivers** - default rate by payment-to-income and loan-to-value, and
  predicted versus actual defaults on the 2024 loans.
- **Loss and Pricing** - return by tier and risk band, expected loss, and how many loans
  are more than a point below break-even and what they earned.

![Figure 12. The Portfolio Overview page. A preview drawn in Python from the dashboard's layout and data, not a Power BI screenshot.](../outputs/figures/dashboard_overview.png)

The pages cover all three years until a vintage is chosen, so the pricing page counts
19% of loans as underpriced, against 12% for
2024 alone. I assume the same 3.5% funding cost in every year, and
APRs were lower in 2022, when 31% of loans fell short.

## 14. Recommendations

1. **Price on risk within tiers.** Compare every APR with the loan's break-even APR
   before booking. Where it is more than a point short, reprice the loan, require more
   money down or decline. In 2024 that was 179 loans, which lost
   $320K. Document the reason for each change (section 11).
2. **Charge for loan-to-value.** For prime loans the break-even APR rises from
   5.7% below 95% LTV to
   7.2% above 120%, but the lender does not
   charge for that. Raise the APR by a similar amount, or require more money down above
   120%. Start with buyers who add debt from an old car: they are
   39% of the loans above 120%. A lower cap would turn
   away good business: at 110-120% loans still returned +2.4% a
   year.
3. **Watch payment size.** Treat PTI of 16% or more as a manual review trigger,
   even for prime borrowers. Their default rate is 6.3%, against
   1.5% when the payment is under 8% of income.
4. **Act on the first late payment.** Call borrowers at 30 days, because at 60 days only
   21% catch up by the next month. Among the 2024 loans, borrowers
   who paid late in the first six months went on to cost $997K.
5. **Plan for stress.** Reserves cover expected losses. Hold enough capital on top
   to absorb the $4.8M that the stress case adds.
   Banks must reserve for the whole loan term [10], so a real reserve
   would be higher than my 24-month figure.
6. **Monitor the model.** It usually predicts too much loss, because it learned from
   riskier years. Check calibration and the population stability index on each new
   vintage, and refit when either one drifts.

## 15. Limitations and next steps

- The data is simulated. Effects such as the size of the gig-work penalty come
  from my assumptions, not from evidence.
- The 24-month window misses later defaults, especially on 72-84 month loans, and
  charges the whole booking cost to the first two years. Balances still open at
  month 24 count in full, even if late.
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
2024. In every credit tier with at least 50 loans, my average loan is within 9.3% of
Experian's. The published down payments are from Edmunds [11] and the rest is
from Experian [2]:

| 2024 loans | New, simulated | New, published | Used, simulated | Used, published |
|---|---|---|---|---|
| Average down payment | $7,477 | $6,856 | $4,427 | $4,219 |
| Average loan | $41,867 | $41,572 | $26,741 | $26,468 |
| Average loan / average car value | 97.4% | 97.0% | 101.9% | 102.6% |
| Average monthly payment | $742 | $742 | $542 | $525 |
| Average APR | 6.57% | 6.35% | 12.09% | 11.62% |
| Average term in months | 69.9 | 68.0 | 70.3 | 67.2 |
| Average credit score | 745 | 748 | 684 | 691 |
| Super prime share | 44.6% | 46.9% | 22.6% | 22.6% |
| Prime share | 39.8% | 36.6% | 36.2% | 37.0% |
| Near prime share | 9.2% | 10.9% | 19.6% | 18.8% |
| Subprime and deep subprime share | 6.4% | 5.7% | 21.6% | 21.7% |

**Car ages.** 66% of my 2024 loans are for cars
up to three model years old, the same as in Experian's data. My used-car loans average
$32,798, $23,437 and $16,649 for cars up to 3, 4-8 and 9 or more model years old, against Experian's
$32,381, $24,198 and $19,376 [12].

**Trade-ins and loan-to-value.** I tuned the down payments to the average loan-to-value
that the CFPB reports for each type of trade-in [3]:

| Trade-in | LTV, simulated | LTV, published | Default, simulated | Repossession, published |
|---|---|---|---|---|
| No trade-in | 103% | 102% | 2.9% | 3.0% |
| Positive equity | 93% | 89% | 1.4% | 1.3% |
| Negative equity | 119% | 119% | 5.3% | 4.3% |

The last two columns cover new-car loans only. I did not tune to them, so they are a check,
although repossession within two years is not quite the same as my definition of default.

Experian reports a higher average loan-to-value: 110% for new cars and 117% for used cars,
against my 98% and 103%. That does not fit with its own
average loan and car value in the first table, so it must measure car values differently
there. My overall average of 101% is close to the 100% in the
CFPB's data.

**What happens after booking**, for all my loans:

| Measure | Simulated | Published | Source |
|---|---|---|---|
| 30 days late in a typical month | 3.14% | 3.17% | [2] |
| 60 days late in a typical month | 0.92% | 0.99% | [2] |
| 60 days late, used cars / new cars | 2.5 times | 2.0 times | [2] |
| 60 days late, compacts and sedans / SUVs | 1.9 times | 1.8 times | [2] |
| 60 days late, pickups / SUVs | 1.0 times | 0.9 times | [2] |
| Reaching 90+ days late, per year | 2.97% | 2.96% | [13] |
| Ever 60+ days late, credit score up to 620 | 24% | 27% | [14] |
| Paid off early, first 12 months | 17% | 15% | [15] |
| Paid off early, months 13-24 of 72-month loans | 16% | 18% | [15] |
| Recovered after a default, credit score above 660 | 44% | 49% | [16] |
| Recovered after a default, credit score up to 600 | 40% | 36% | [16] |
| Average debt left after the car is sold | $13,773 | $11,340 | [17] |

- **Late payments.** Experian covers loans and leases of every age; mine are at most two
  years old. Its rates by type of car do not average to its total, so I compare only their
  ratios. The New York Fed measures balances; I count loans. The CFPB followed loans made
  in 2014-2016 for three years, mine run for two, and I did not tune to that row.
- **Early payoffs.** The Federal Reserve study also finds that new-car loans are paid off
  about half as often as comparable used-car loans, which I built in.
- **Recoveries.** KBRA reports on pools of prime and non-prime loans, and the credit score
  limits are my translation. More debt is left after a sale in my data, partly because all
  my defaults fall in the first two years, when borrowers owe the most.
- **Loss level.** My 2024 loans lost 1.5% of their average balance a year
  (new cars 1.0%, used cars 2.0%). Ally Financial, a large
  US auto lender, charged off 2.16% in 2024 [18], with more used cars in its mix:
  69% of its retail volume that year, against
  55% here.

**Depreciation.** The residual value guide (`src/config.py`) follows two
studies. The pattern by age is from the Bureau of Labor Statistics [19]: cars lost
24% of their value in the first year, about 12% in each of the next six and about 8% a year
from then to age ten. So in my guide a car loses value twice as fast in year 1 as in years
2-7, and 40% more slowly after that. The level of each class follows iSeeCars
[20]:

| Vehicle class | Year 1 | Years 2-7, each | Later, each | First five years | Published, five years |
|---|---|---|---|---|---|
| Electric | 26.8% | 13.4% | 8.0% | 58.8% | 58.8% |
| Luxury | 23.0% | 11.5% | 6.9% | 52.8% | n/a |
| SUV | 20.8% | 10.4% | 6.2% | 49.0% | 48.9% |
| Sedan | 18.0% | 9.0% | 5.4% | 43.8% | n/a |
| Pickup | 16.2% | 8.1% | 4.9% | 40.2% | 40.4% |
| Compact | 15.0% | 7.5% | 4.5% | 37.8% | n/a |

iSeeCars has no figure for compacts, sedans or luxury cars. I chose those three so that
the average over my loans (46.2%) stays close to its
45.6% for all cars. Both studies adjust for inflation. To turn the guide
into dollars I add 3% a year, the average rise in US consumer prices
from 2014 to 2024 [21].

## References

All links accessed December 2026.

1. U.S. Securities and Exchange Commission, Regulation AB, Schedule AL, [17 CFR 229.1125](https://www.law.cornell.edu/cfr/text/17/229.1125).
2. Experian, "State of the Automotive Finance Market, Q4 2024," pages 9-11, 15-16, 19-20, 28, 32-33, 41, 43, 46-47, 53 and 54. [experian.com](https://experian.com/content/dam/noindex/na/us/automotive/finance-trends/2024/experian-safm-q4-2024.pdf)
3. Consumer Financial Protection Bureau, "Negative Equity in Auto Lending," June 2024, pages 2, 13, 14 and 16. [consumerfinance.gov](https://files.consumerfinance.gov/f/documents/cfpb_negative-equity-in-auto-lending-report_2024-06.pdf)
4. Experian, "Bad Credit Car Loan Rates for November 2024" (average rates by credit tier, second quarter of 2024). [experian.com](https://www.experian.com/blogs/ask-experian/bad-credit-car-loan-interest-rates/)
5. Board of Governors of the Federal Reserve System, "A Note on Recent Dynamics of Consumer Delinquency Rates," FEDS Notes, November 24, 2025, data for Figure 1. [federalreserve.gov](https://www.federalreserve.gov/econres/notes/feds-notes/a-note-on-recent-dynamics-of-consumer-delinquency-rates-accessible-20251124.htm)
6. Cox Automotive, "Wholesale Used-Vehicle Prices Increase in December" (Manheim Used Vehicle Value Index), January 9, 2023. [coxautoinc.com](https://www.coxautoinc.com/market-insights/december-2022-muvvi/)
7. Consumer Financial Protection Bureau, Regulation B (Equal Credit Opportunity Act), [12 CFR 1002.6(b)(2)](https://www.law.cornell.edu/cfr/text/12/1002.6).
8. Uniform Guidelines on Employee Selection Procedures, [29 CFR 1607.4(D)](https://www.law.cornell.edu/cfr/text/29/1607.4).
9. Federal Deposit Insurance Corporation, "Quarterly Banking Profile, Fourth Quarter 2024," Table III-A, cost of funding earning assets. [fdic.gov](https://www.fdic.gov/quarterly-banking-profile/quarterly-banking-profile-fourth-quarter-2024.pdf)
10. Office of the Comptroller of the Currency, Federal Reserve, FDIC and NCUA, "Interagency Policy Statement on Allowances for Credit Losses." [federalreserve.gov](https://www.federalreserve.gov/frrs/guidance/interagency-policy-statement-on-allowances-for-credit-losses.htm)
11. Auto Remarketing, "Edmunds: Down Payments for Financed Used Cars Edge Higher in Q4," January 3, 2025. [autoremarketing.com](https://www.autoremarketing.com/subprime/edmunds-down-payments-for-financed-used-cars-edge-higher-in-q4/)
12. Experian, "Special Report: Inside the Used Vehicle Finance Market," January 21, 2025. [experian.com](https://www.experian.com/blogs/insights/auto-special-report-inside-the-used-vehicle-finance-market/)
13. Federal Reserve Bank of New York, "Household Debt Balances Continue Steady Increase; Delinquency Transition Rates Remain Elevated for Auto and Credit Cards," press release, February 13, 2025. [newyorkfed.org](https://www.newyorkfed.org/newsevents/news/research/2025/20250213)
14. Consumer Financial Protection Bureau, "Data Point: Subprime Auto Loan Outcomes by Lender Type," September 2021, page 24. [consumerfinance.gov](https://files.consumerfinance.gov/f/documents/cfpb_subprime-auto_data-point_2021-09.pdf)
15. Katcher, Li, Mezza and Ramos, "One Month Longer, One Month Later? Prepayments in the Auto Loan Market," Finance and Economics Discussion Series 2024-056, Federal Reserve Board, July 2024, table 4 and page 23. [doi.org](https://doi.org/10.17016/FEDS.2024.056)
16. KBRA, "Auto Loan ABS Indices: December 2023," January 18, 2024. [kbra.com](https://www.kbra.com/publications/GKbCmmMW)
17. Consumer Financial Protection Bureau, "Repossession in Auto Finance," January 2025, pages 4 and 14. [consumerfinance.gov](https://files.consumerfinance.gov/f/documents/cfpb_report-repossession-in-auto-finance_2025-01.pdf)
18. Ally Financial, "Ally Financial Reports Fourth Quarter and Full-Year 2024 Financial Results," press release (Form 8-K, Exhibit 99.1), January 2025. [sec.gov](https://www.sec.gov/Archives/edgar/data/40729/000119312525009950/d891549dex991.htm)
19. U.S. Bureau of Labor Statistics, "A Consumption Measure for Automobiles," Monthly Labor Review, January 2024, chart 1. [bls.gov](https://www.bls.gov/opub/mlr/2024/article/a-consumption-measure-for-automobiles.htm)
20. iSeeCars, "The Top 25 Cars That Hold Their Value Best - and the 25 Worst," 2025 figures. [iseecars.com](https://www.iseecars.com/cars-that-hold-their-value-study)
21. U.S. Bureau of Labor Statistics, Consumer Price Index for All Urban Consumers, series CPIAUCNS, December 2014 and December 2024. [fred.stlouisfed.org](https://fred.stlouisfed.org/data/CPIAUCNS.txt)
