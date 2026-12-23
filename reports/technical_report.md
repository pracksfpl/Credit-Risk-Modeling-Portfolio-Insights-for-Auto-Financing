# Credit Risk Modeling and Portfolio Insights for Auto Financing

*Predicting 24-month default on a simulated auto-loan portfolio*

## Summary

This project builds a model that estimates the chance an auto loan defaults
(90+ days past due) within 24 months, and uses those probabilities to find where a
lender takes more risk than it is paid for. The data is **simulated**:
15,000 loans worth $488.6M, originated 2022-2024 and
tuned to published US figures.

**Main findings**

- **The model beats the credit score alone.** On 2024 loans it never saw, the
  logistic regression reaches an AUC of 0.802, against
  0.783 for the score. The riskiest 20% of loans hold
  60% of all defaults. The strongest predictors
  are credit score, loan-to-value and debt-to-income.
- **Vehicle class mostly shows who buys the car.** Compacts and sedans default about
  twice as often as SUVs, but mainly because buyers with weaker credit choose them.
- **Losses are concentrated.** Expected loss is $11.7M
  (2.4% of dollars lent). Subprime and deep subprime are
  13% of lending and
  47% of that loss. A stress test sized on
  past shocks raises it by 43%.
- **Some loans are priced too low for their risk.** 5% of
  2024 loans carried an APR more than a point below the model's break-even rate. They
  returned -1.2% a year, against
  +3.5% for the loans above break-even, and lost
  $135K.
- **The APR ignores loan-to-value, but the risk does not.** Loans above 120% returned
  +0.5% a year, against
  +2.6% for all others. In
  40% of them the buyer had added debt from an old
  car.
- **Falling used-car prices leave a mark.** They fell 13% in the
  two years after the average 2022 loan. A model trained on 2022-2023 loans therefore
  expects too much loss on later ones, by 8% on average.
- **The conclusions are not luck.** I repeated the analysis on 20 new random
  portfolios. The model beat the credit score in all 20,
  loans priced more than a point too low lost money in
  all 20 (-2.6% a year on average), and loans
  above 120% loan-to-value always earned less than the rest (section 12).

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
739 loans that defaulted. `docs/data_dictionary.md` defines every
column, and `python run_pipeline.py` rebuilds the data and every result in this report.

**Portfolio at a glance:** 15,000 loans, average loan
$33K, average credit score 707, average APR
9.7%, 24-month default rate 4.9%.

**How the simulation works**

- Credit scores follow the published share of auto loans in each credit tier
  [2]. Borrowers with more income and a longer credit history tend to
  score higher.
- Every buyer has a type of car and a budget. The lender caps the new payment at
  20% and total debt at 55% of gross monthly
  income. Buyers who cannot afford the car they want settle for an older one. Weaker credit
  goes with smaller budgets, so these buyers choose used cars, compacts and sedans more
  often.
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
- Used-car prices follow the monthly index of the Bureau of Labor Statistics
  [5]. They peaked in 2022, so used-car buyers paid more that year and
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
  4.1.

## 4. Exploring the data

![Figure 1. Default rate by credit tier, borrower segment and vehicle class.](../outputs/figures/default_by_group.png)

Credit tier separates risk far better than borrower segment or vehicle class. But there
is a lot of variation inside each tier. Among prime borrowers, the default rate is
1.5% when the payment is under 8% of income and
6.9% when it is 16% or more. For subprime borrowers,
a loan-to-value of 120% or more goes with a
27% default rate, compared with
11% at 95-110%.

![Figure 2. Affordability and collateral matter within each tier.](../outputs/figures/risk_heatmaps.png)

**Vehicle class looks like a driver of default, but it mostly shows who buys
the car.** Compacts and sedans default about twice as often as SUVs, but their buyers
have the lowest credit scores. To separate the two, I gave every loan the average default
rate of its credit tier (last column). The borrowers' tiers alone reproduce every class's
default rate to within 1.8 points:

| Vehicle class | Average credit score | Default rate | Rate expected from credit tier |
|---|---|---|---|
| Sedan | 670 | 8.7% | 6.9% |
| Compact | 666 | 7.1% | 6.9% |
| Luxury | 722 | 4.4% | 4.2% |
| SUV | 717 | 4.0% | 4.4% |
| Pickup | 718 | 3.7% | 4.4% |
| Electric | 745 | 3.2% | 3.4% |

What the vehicle does change is how much is lost after a default (section 8).

**Negative equity.** In the first years a car loses value faster than an ordinary loan
pays down. On average, electric loans are projected to be underwater for
19 months, against 9 months for
pickup loans.

Some buyers start out behind. 12% still owed
more on their old car than it was worth, and added the difference to the new loan.
8.6% of them defaulted, against 3.0% of
buyers whose old car was worth more than the debt on it. Weaker credit is only part of the
reason, because the gap is also there among prime borrowers alone
(5.0% against 2.6%). The old debt
also raises the loan-to-value, to 119% on average against
92%.

![Figure 3. The same loan is underwater far longer if the car loses value fast.](../outputs/figures/negative_equity.png)

**Loan length.** Longer loans default more often:
6.9% of 84-month loans against
0.8% of 36-month loans. Length is only part of the
reason, because borrowers with better credit choose shorter loans (average score
768 at 36 months, 694 at 84).

**Vintages.** Two years after the average 2022 loan was made, used-car prices were
13% lower. After a 2023 loan they fell
3%, and after a 2024 loan they did not change
[5]. So people who bought a used car in 2022 more often ended up owing
more than it was worth, and that raises default. The 2022, 2023 and 2024 vintages defaulted
at 5.1%, 5.2% and 4.5%. In one
portfolio those differences could be chance (chi-square test, p =
0.23). Averaged over the 20 redraws of section 12,
they follow the prices: the earlier the loan, the more defaults (Figure 4).

![Figure 4. Used-car prices, and the default rate of loans made in each year.](../outputs/figures/vintage_curves.png)

## 5. Modeling approach

**Out-of-time split.** I trained on 2022-2023 originations
(10,319 loans, 5.1% default) and
tested on 2024 originations (4,681 loans,
4.5% default). A random split would mix future loans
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
and the forest on its smallest leaf (10 to 100 loans) and the
share of features each split can use.

**Why curved terms.** A plain logistic regression assumes every feature has a
straight-line effect on the log-odds of default. On held-out training folds it
predicted 1.3% default for super prime loans when
0.8% defaulted. I gave the credit score, PTI, DTI and LTV a
smooth curve (a spline). That moved the super prime prediction to
1.0% and lowered cross-validated log loss from
0.1612 to 0.1604.

**Cross-validation results**

| Stage | Model | Best settings | CV AUC (± SD of folds) | CV log loss |
|---|---|---|---|---|
| origination | Logistic Regression | alpha = 100 | 0.838 (± 0.021) | 0.1604 |
| origination | Random Forest | features = 0.3, leaf = 50 | 0.834 (± 0.020) | 0.1628 |
| early warning | Logistic Regression | alpha = 100 | 0.857 (± 0.013) | 0.1532 |
| early warning | Random Forest | features = sqrt, leaf = 10 | 0.850 (± 0.012) | 0.1563 |

The champion (logistic regression) was chosen on cross-validation log
loss, not on its 2024 results.

## 6. Results on 2024 loans

| Model | AUC | 95% CI | KS | PR-AUC | Brier |
|---|---|---|---|---|---|
| Logistic Regression | 0.802 | 0.773-0.829 | 0.466 | 0.177 | 0.0404 |
| Random Forest | 0.789 | 0.759-0.818 | 0.424 | 0.177 | 0.0402 |
| Credit score only | 0.783 | 0.755-0.812 | 0.430 | 0.150 | 0.0405 |

The logistic regression beats the credit score by 0.018 (95%
bootstrap interval -0.002 to 0.039). The interval just includes zero, so this test set alone
does not settle it, but the model also won in all 20 new
portfolios of section 12. It beats the random forest by 0.013
(0.002 to 0.023). The forest was at a disadvantage, though: I simulated risk mostly as a
sum of separate effects, which suits a logistic regression. On real loans the order could
reverse.

![Figure 5. ROC and precision-recall curves on the test vintage.](../outputs/figures/roc_pr_curves.png)

Precision looks low because only 4.5% of loans default:
even a good model flags many borrowers who end up paying.

**Calibration.** The average predicted probability is
5.4% against an actual rate of 4.5%. With
4,681 loans the margin of error is
0.6 points, so the model predicts too much default. It
learned from 2022-2023 loans, when falling used-car prices pushed defaults up. This test
set was also lucky: in the redraws of section 12 the model predicts only
0.4 points too much on average. The borrowers themselves did not change: the
score distribution barely moved (population stability index 0.004; under 0.10 is
considered stable).

**Ranking power.** The riskiest 10% of loans default at
18.6% and contain
41% of all defaults. The safest half default at
0.9%.

**As a review flag.** Suppose loans with a predicted probability of at least
6.1% (the KS-optimal point on training data) go to manual
review. That flags 25% of loans, catches
69% of defaults, and is right 12% of
the time.

![Figure 6. Predicted against actual default rate, and share of defaults captured.](../outputs/figures/calibration.png)

## 7. What predicts default

Permutation importance measures how much AUC drops when one feature is shuffled. I
measured it on loans the model had not seen, the five held-out folds and the 2024
vintage, and averaged the six results. One group alone has too few defaults to rank
the smaller effects.

Credit score matters most by far in both models. Next come loan-to-value and debt-to-income in both. The black
lines of the smaller effects overlap, so their exact order is uncertain.

![Figure 7. Permutation importance, top ten features.](../outputs/figures/feature_importance.png)

For direction and size I refit a plain straight-line logistic regression with
statsmodels, so each effect is a single number. Numeric features are
standardized, so each odds ratio is the effect of a one standard deviation
increase, holding the others fixed. Statistically significant effects (p < 0.05),
strongest first:

| Feature | Odds ratio | 95% CI | p-value | Average of 20 redraws |
|---|---|---|---|---|
| Retired (vs. Salaried) | 0.46 | 0.24-0.88 | 0.019 | 0.69 |
| Gig/Contract (vs. Salaried) | 1.82 | 1.23-2.69 | 0.003 | 1.79 |
| Loan-to-value | 1.75 | 1.36-2.25 | <0.001 | 1.46 |
| Credit score | 0.58 | 0.49-0.69 | <0.001 | 0.49 |
| Self-Employed (vs. Salaried) | 1.55 | 1.15-2.08 | 0.004 | 1.30 |
| Hourly (vs. Salaried) | 1.39 | 1.11-1.73 | 0.004 | 1.27 |
| Direct (vs. Dealer) | 0.74 | 0.59-0.93 | 0.010 | 0.94 |
| Debt-to-income | 1.30 | 1.15-1.48 | <0.001 | 1.28 |
| Card utilization | 1.21 | 1.07-1.37 | 0.002 | 1.12 |
| Recent delinquencies | 1.18 | 1.09-1.27 | <0.001 | 1.10 |

I tested 22 effects, so about 1 would pass p < 0.05 by luck
alone. The last column is a stronger check: it averages the same regression over
20 new random portfolios (section 12). Most effects fall within the range of those redraws, but not "Credit score" (0.58 here, 0.49 on average), "Direct" (0.74 here, 0.94 on average) and "Card utilization" (1.21 here, 1.12 on average): a small p-value does not mean the size is right.

Of the features I engineered, LTV and DTI add to the credit score. PTI is not significant
here (p = 0.26), partly because it shares the monthly payment with DTI, but
its odds ratio was above 1 in all 20 redraws. The
depreciation rate adds almost nothing: its odds ratio is 1.09
here and averages 0.97 in the redraws.
The car matters more after a default, when it decides how much the lender gets back
(section 8).

## 8. Expected loss

Expected loss = PD x LGD x EAD, estimated from training-vintage defaults only:

- **PD** (probability of default) comes from the model.
- **EAD** (exposure at default) is the scheduled balance after
  12 payments, the median number made before default.
- **LGD** (loss given default) is the share of that balance not recovered after the
  auction and $900 of repossession fees. In 2022-2023 the auctions
  brought in 51% of what the cars were worth that month,
  counting cars that were never found as zero. I apply that share to the value each car
  should have by the time of default. Comparing with the value in the same month keeps the
  fall in used-car prices out of the estimate. If a car sells for more than the debt and
  fees, the surplus belongs to the borrower, not the lender.

| Vehicle class | LTV at origination | Expected LTV at default | Average LGD |
|---|---|---|---|
| Electric | 99% | 106% | 52% |
| Sedan | 105% | 99% | 52% |
| Compact | 105% | 98% | 51% |
| SUV | 101% | 100% | 50% |
| Luxury | 99% | 98% | 48% |
| Pickup | 98% | 92% | 45% |

Here the depreciation rate matters. Electric-car loans start with a low LTV, but the cars
lose value so fast that these loans end up with the highest one. So if a typical
electric-car loan defaults, the lender expects to lose 52% of the
balance, against 45% on a typical pickup loan.

Across the portfolio, expected loss is $11.7M
(2.40% of dollars lent).

**Back-test.** For the 2024 loans the method predicted
$3.7M of losses, and $3.3M actually
occurred. The prediction is within the margin of error (95% interval for the actual
figure: $2.8M to $3.8M). Section 12 shows that the method usually predicts
too much, for the same reason as in section 6: it learned from riskier years.

| Credit tier | Loans | Predicted default | Actual default | Predicted loss | Actual loss |
|---|---|---|---|---|---|
| Deep Subprime | 92 | 28.1% | 25.0% | $294K | $295K |
| Subprime | 667 | 15.9% | 13.0% | $1.5M | $1.3M |
| Near Prime | 743 | 7.1% | 5.4% | $797K | $557K |
| Prime | 1,731 | 2.9% | 3.0% | $864K | $982K |
| Super Prime | 1,392 | 1.0% | 0.4% | $246K | $132K |
| No Score | 56 | 2.0% | 3.6% | $19K | $29K |

**Stress test.** I sized the stress case on two real shocks. Between the end of 2006 and
early 2009, the share of US auto-loan balances at least 30 days late rose from 3.42% to
4.57%, which is 35% higher odds [6]. During 2022, wholesale
used-car prices fell 14.9%, the largest yearly drop in the index's history up to then
[7]. So I raised every loan's odds of default by
35% and cut auction proceeds by
15%, both at once. Expected loss rises from
$11.7M to $16.8M
(+43%), and the subprime loss rate from
8.2% to 11.4%. This assumes that
defaults rise in step with late payments.

## 9. Pricing

Return here is realized 24-month profit (interest collected minus funding at
3.5%, servicing, fees and losses) per year of average
balance.

| Credit tier | Loans | Default rate | Share of dollars lent | Share of expected loss | Avg APR | Annual return |
|---|---|---|---|---|---|---|
| Deep Subprime | 299 | 28.1% | 1% | 9% | 21.0% | +2.5% |
| Subprime | 2,037 | 14.4% | 11% | 38% | 17.9% | +6.0% |
| Near Prime | 2,397 | 6.8% | 15% | 22% | 12.8% | +4.8% |
| Prime | 5,483 | 3.0% | 38% | 23% | 8.0% | +1.8% |
| Super Prime | 4,629 | 0.7% | 34% | 7% | 5.4% | +0.4% |
| No Score | 155 | 2.6% | 1% | 0% | 12.7% | +6.5% |

Subprime loans carry a large share of the loss but still returned
+6.0% a year, against +1.8% for prime
loans, because APRs averaging 17.9% more than cover it. That works less
well one tier down: 28% of deep subprime loans defaulted, so an
average APR of 21.0% left a return of only
+2.5%. Super prime loans earned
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
| PD | 2.4% | 10.1% |
| LGD | 48.3% | 67.7% |
| EAD | $25,712 | $59,692 |
| Expected loss (PD x LGD x EAD) | $300 | $4,077 |
| Break-even APR | 5.7% | 8.6% |
| APR charged | 6.9% | 6.9% |
| APR minus break-even | +1.2% | -1.6% |

At 6.9%, a lender should expect to lose money on Loan B.
Loan B did default within 24 months. A break-even rate describes the average of many such
loans, not one borrower.

**Results.** The 2024 loans played no part in building the model:

| APR | Loans | Avg APR | Break-even APR | Default rate | Annual return (95% interval) |
|---|---|---|---|---|---|
| Above break-even | 4,095 | 10.7% | 6.9% | 4.1% | +3.5% (+3.3% to +3.8%) |
| Up to 1 point below | 362 | 6.4% | 6.8% | 3.3% | -0.4% (-1.3% to +0.4%) |
| More than 1 point below | 224 | 11.2% | 15.3% | 13.8% | -1.2% (-3.5% to +0.9%) |

13% of the loans were priced below break-even, and as a group
they lost money. The size of the gap matters. Loans up to a point short came out about even
(-0.4% a year). The 224 loans
that were more than a point short returned -1.2%, and
14% of them defaulted. They lost
$135K, most of the money lost on underpriced loans, so they are the
ones to fix first.

**How sure is that?** Only 31 of these
loans defaulted, so luck plays a large part. The interval runs from -3.5% to
+0.9% a year. That is far below the +3.5% of the
loans above break-even, but this portfolio alone cannot prove a loss. The 20 new
portfolios of section 12 can: these loans lost money in
all 20.

**A higher rate is not always the answer.** At the break-even APR, the average payment on
those 224 loans goes from $635 to
$702 a month. That is harder to pay, so the model's average
PD rises from 21.1% to 23.1%, and
62 of the loans would break the lender's own limits on payments, debt
or rates (it charges at most 24.9%). Those borrowers need a bigger down
payment or a smaller loan. If neither is possible, the lender should decline. Some of the
others would find a cheaper offer elsewhere, which I do not model.

**Can the break-even rate be trusted?** Realized returns rise steadily with the gap
between a loan's APR and its break-even APR, and land close to what the model expected. The
exception is the lowest group, which did better than expected here
(-1.2% instead of -3.3%).
The model usually predicts a little too much loss (section 12), so a loan just below
break-even may be priced well enough. That is one more reason to act only on gaps of more
than a point.

![Figure 9. Expected and realized return by pricing margin.](../outputs/figures/return_by_margin.png)

**Most underpriced loans are for new cars.** New cars are
34% of the 2024 loans, but
64% of those below break-even. New-car rates are so
competitive that a little extra risk wipes out the margin:
40% of super prime new-car loans are below break-even, and
11% of prime ones.

**The APR ignores loan-to-value.** The simulated lender sets rates by
credit tier, term, year, and new or used. Loan-to-value is not on that list, and it
shows. The average APR rises a little with it, but only because more of the loans with a
high loan-to-value are for used cars:

![Figure 10. The APR barely moves as loan-to-value rises; break-even climbs.](../outputs/figures/ltv_pricing.png)

Across all tiers and years, the 2,043 loans above 120% returned
+0.5% a year, against
+2.6% for the rest. In
40% of them the buyer had added debt from an old car. I
built the lender this way, so the lesson is that the method can find such a gap, not that
real lenders leave one.

**Should the lender simply decline risky loans?** I picked the most
profitable cutoff on 2022-2023 loans (approve if PD is at most
30%) and applied it to 2024. It declines
122 loans and lowers profit by $31K, because
the high interest on those loans more than covers their losses. Even the best cutoff picked
in hindsight adds less ($65K) than the
$135K that the badly priced loans lost, and that is also true in
14 of 20 redraws. So the main lever is the
price, not the approval. One caveat: every loan in this data was approved by the original
lender, so I cannot say how declined applicants would have performed (reject inference).

## 10. After a loan is booked: early warning

**Monthly roll rates** show where a loan goes the next month:

| From | Current | 30 days late | 60 days late | 90+ (default) | Paid off |
|---|---|---|---|---|---|
| Current | 96.1% | 2.4% | 0.0% | 0.0% | 1.6% |
| 30 days late | 54.8% | 28.8% | 16.4% | 0.0% | 0.0% |
| 60 days late | 20.8% | 0.0% | 52.1% | 27.1% | 0.0% |

At 30 days late, 55% of borrowers catch up by the next month. At
60 days only 21% do, and 27%
default. So the time to act is the first missed payment.

**Early-warning model.** This second model (a
logistic regression, tuned the same way) adds three features from
months 1-6 (number of late months, worst delinquency and share of payments made) and
predicts default in months 7-24. It only uses loans still open after month 6, so no
outcome leaks into the features. On the 4,252 such loans from 2024, AUC
improves from 0.808 with the origination score to
0.830 (95% interval for the gain: 0.011 to 0.034). It also
improved in all 20 redraws of section 12.

**A simple rule works too.** 9% of these loans had at least one
late payment in the first six months. 19% of them went on
to default, against 3% of the others. They account for
39% of later defaults, which cost
$1.3M. If phone calls prevented one in ten of those defaults, they
would save about $328 for each of the
381 borrowers called.

## 11. Fair-lending check

Leaving age out of the model does not guarantee fair treatment, because other
features can move with age. Regulation B allows age in a sound scoring model but
does not allow it to count against applicants aged 62 or older [8].

**Features tied to age.** I removed credit history length (correlation
0.86 with age) and the first-time buyer flag
(-0.28). Cross-validated AUC was 0.838
without them and 0.839 with them, so almost nothing was lost. "Retired"
(0.62) stays as an employment type, because a lender needs to know how
steady the income is. The accuracy check below shows that it does not make the model
overstate the risk of older borrowers.

**Results by age**, on all 15,000 loans. The impact ratio in
parentheses is a band's share with the better outcome (not reviewed, not repriced)
divided by the best band's share:

| Age | Loans | Predicted default | Actual default | Approved | Sent to review | Repriced |
|---|---|---|---|---|---|---|
| Under 25 | 607 | 8.0% | 7.9% | 96.5% | 42.3% (0.63) | 8.1% (1.00) |
| 25-39 | 6,578 | 6.4% | 6.1% | 96.6% | 30.3% (0.77) | 8.7% (0.99) |
| 40-61 | 6,253 | 4.3% | 4.2% | 98.5% | 20.8% (0.87) | 8.7% (0.99) |
| 62+ | 1,562 | 2.4% | 1.8% | 99.4% | 8.9% (1.00) | 7.9% (1.00) |

- **Accuracy.** In every band the prediction is within the margin of error of the
  actual rate, so the model does not overstate risk for any age group.
- **Approval.** At the cutoff from section 9, at least
  96.5% of every band is approved.
- **Review.** The review flag from section 6 would catch
  42% of borrowers under 25 but
  9% of those 62 or older. The impact ratio for the
  Under 25 and 25-39 bands is below 0.80, the "four-fifths" line borrowed
  from employment law [9]. The gap reflects real differences in default
  rates in this data, but a lender would still have to show the rule is necessary and look
  for a less one-sided alternative.
- **Repricing.** Raising the APR on loans more than a point below break-even reaches
  8% to 9% of
  every band. Repricing every loan below break-even would be less even:
  22% of borrowers 62 or older against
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
| AUC | 0.802 | 0.822 | 0.798 to 0.855 |
| AUC lead over the credit score alone | +0.018 | +0.023 | +0.005 to +0.040 |
| AUC lead over the random forest | +0.013 | +0.007 | 0.000 to +0.013 |
| Predicted minus actual default rate (points) | +0.9 | +0.4 | -0.6 to +1.1 |
| Predicted loss as a share of actual loss | 113% | 108% | 86% to 123% |
| Loans priced below break-even | 12.5% | 10.9% | 9.2% to 12.5% |
| Return on loans above break-even | +3.5% | +3.4% | +3.1% to +3.7% |
| Return on all loans below break-even | -0.7% | -1.0% | -2.0% to -0.2% |
| Return on loans more than 1 point below | -1.2% | -2.6% | -6.3% to -0.4% |
| Same, with January 2024 knowledge only | -1.4% | -2.3% | -5.6% to -0.3% |
| Return above 120% loan-to-value | +0.5% | +0.9% | -0.2% to +1.3% |
| Return up to 120% loan-to-value | +2.6% | +2.5% | +2.3% to +2.7% |
| Default rate after an early late payment | 19% | 18% | 16% to 21% |
| AUC gain from six months of payments | +0.022 | +0.019 | +0.008 to +0.032 |
| Loss given default, electric minus pickup (points) | +7.0 | +7.3 | +6.3 to +8.5 |

**The conclusions hold.** The model ranked loans better than the credit score alone in
all 20 portfolios, and better than the random forest in
19 of 20. Loans priced more than a point below break-even
lost money in all 20, and loans above 120% loan-to-value
always earned less than the rest. The AUCs range from 0.798
to 0.855. That spread is about as wide as the bootstrap interval in
section 6, so the interval was a fair measure of luck.

![Figure 11. Pricing results in this portfolio and in the redraws.](../outputs/figures/redraw_returns.png)

**The pricing loss is probably larger than it looks here.** Loans more than a point below
break-even returned -1.2% a year in this portfolio. Their average in the
redraws, -2.6%, is the better estimate. In dollars that is
$192K instead of $135K. At the break-even APR,
23% of those loans would break the lender's limits, close to the
28% here.

**The model leans high, and falling used-car prices are the reason.** On average it
predicted 8% too much loss and
0.4 points too much default. It learned from 2022-2023 loans,
whose cars lost value faster than usual. To test that reason, I ran the same 20
redraws again with used-car prices that only rise with inflation. All three vintages then
defaulted at about 4.7%, and the average error shrank to
1% of the loss and
0.0 points of default. A real lender faces the
same problem whenever conditions change. The error is on the safe side for reserves, but it
also makes some loans look more underpriced than they are.

### Only what a lender knew in January 2024

The tests above look ahead: the model learned from defaults that nobody could have seen
yet when the 2024 loans were made. In January 2024 only
218 of the 529 training defaults had happened. I
refit everything on that history, and scaled the probabilities up because young loans have
not had time to default. The AUC on 2024 loans is 0.795 instead of
0.802. This version puts 4% of the loans
more than a point below break-even. They returned
-1.4% a year, and lost money in
all 20 redraws. So the pricing check does not depend on
hindsight. Nor does the loss forecast: in the redraws it is
8% too high on average, the same as with the full
history.

### Other funding costs

The 3.5% funding rate is my assumption. In 2024 US banks as a whole
paid 2.61% to fund their earning assets, and banks that focus on consumer loans paid 3.84%
[10]. I repeated the 2024 pricing test with rates on both sides:

| Funding cost | Loans below break-even | Of those, new cars | Return, below (95% interval) | Return, above |
|---|---|---|---|---|
| 2.5% | 4.8% | 48% | -0.2% (-2.5% to +1.9%) | +4.1% |
| 3.5% | 12.5% | 64% | -0.7% (-1.8% to +0.3%) | +3.5% |
| 4.5% | 26.0% | 66% | -1.1% (-1.7% to -0.6%) | +3.2% |
| 5.5% | 42.8% | 59% | -1.4% (-1.8% to -1.1%) | +3.1% |

The share of loans below break-even moves a lot, so it should never be quoted without its
assumption. The pattern is steadier. At every rate these loans lost money as a group, while
the others earned more than 3%. New cars are only
34% of the 2024 loans but at least
48% of the underpriced ones.

### Do the features I built help?

With only the fields on the application, the AUC on 2024 loans is
0.788. Adding raw dollar amounts (income, loan, payment, other debt and
car value) gives 0.800, and using my ratios and depreciation
features instead gives 0.802. My features beat the dollar amounts
in 16 of 20 redraws, but by only 0.003 on average.
Their real advantage is that a ratio is easier to explain, and to set a limit on, than five
dollar amounts.

## 13. Power BI dashboard

`dashboard/AutoLoanRisk.pbip` has three pages. Five filters (loan year, new or used,
credit tier, borrower segment and vehicle class) apply to all of them:

- **Portfolio Overview** - default rate by credit tier, borrower segment and vehicle
  class, and how fast defaults build up after a loan is made.
- **Risk Drivers** - the model's key predictors, the default rate by payment-to-income
  and loan-to-value within each tier, and predicted versus actual defaults on the 2024
  loans.
- **Loss and Pricing** - which tiers cause the losses, return by tier and risk band, and
  how many 2024 loans are more than a point below break-even and what they earned.

![Figure 12. The Portfolio Overview page in Power BI Desktop.](../dashboard/screenshots/overview.png)

A rate from fewer than 100 loans is mostly luck, so the dashboard leaves it blank or
shows it in grey. The test suite checks that the data inside the dashboard adds up to the
numbers in this report.

## 14. Recommendations

1. **Price on risk within tiers.** Compare every APR with the loan's break-even APR
   before booking. Where it is more than a point short, reprice the loan, require more
   money down or decline. In 2024 that was 224 loans, which lost
   $135K. Document the reason for each change (section 11).
2. **Charge for loan-to-value.** For prime loans the break-even APR rises from
   5.6% below 95% LTV to
   8.0% above 120%, but the lender does not
   charge for that. Raise the APR by a similar amount, or require more money down above
   120%. Start with buyers who add debt from an old car: they are
   40% of the loans above 120%. A lower cap would turn
   away good business: at 110-120% loans still returned +2.7% a
   year.
3. **Watch payment size.** Treat PTI of 16% or more as a manual review trigger,
   even for prime borrowers. Their default rate is 6.9%, against
   1.5% when the payment is under 8% of income.
4. **Act on the first late payment.** Call borrowers at 30 days, because at 60 days only
   21% catch up by the next month. Among the 2024 loans, borrowers
   who paid late in the first six months went on to cost $1.3M.
5. **Plan for stress.** Reserves cover expected losses. Hold enough capital on top
   to absorb the $5.1M that the stress case adds.
   Banks must reserve for the whole loan term [11], so a real reserve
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
  SEC [1], try gradient boosting, and add a survival model for the timing of
  default.

## Appendix A. How realistic is the simulation?

**The loans.** I tuned the 2024 loans to look like US auto loans in the fourth quarter of
2024. In every credit tier with at least 50 loans, my average loan is within 9.2% of
Experian's. The published down payments are from Edmunds [12] and the rest is
from Experian [2]:

| 2024 loans | New, simulated | New, published | Used, simulated | Used, published |
|---|---|---|---|---|
| Average down payment | $7,477 | $6,856 | $4,424 | $4,219 |
| Average loan | $41,867 | $41,572 | $26,734 | $26,468 |
| Average loan / average car value | 97.4% | 97.0% | 102.0% | 102.6% |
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
$32,815, $23,442 and $16,649 for cars up to 3, 4-8 and 9 or more model years old, against Experian's
$32,381, $24,198 and $19,376 [13].

**Trade-ins and loan-to-value.** I tuned the down payments to the average loan-to-value
that the CFPB reports for each type of trade-in [3]:

| Trade-in | LTV, simulated | LTV, published | Default, simulated | Repossession, published |
|---|---|---|---|---|
| No trade-in | 102% | 102% | 2.9% | 3.0% |
| Positive equity | 92% | 89% | 1.6% | 1.3% |
| Negative equity | 119% | 119% | 5.7% | 4.3% |

The last two columns cover new-car loans only. I did not tune to them, so they are a check.
The order is right, but my buyers with negative equity default more often than the CFPB's
lost their cars. Part of that is the definition: a loan can be 90 days late without a
repossession.

Experian reports a higher average loan-to-value: 110% for new cars and 117% for used cars,
against my 98% and 103%. That does not fit with its own
average loan and car value in the first table, so it must measure car values differently
there. My overall average of 101% is close to the 100% in the
CFPB's data.

**What happens after booking**, for all my loans:

| Measure | Simulated | Published | Source |
|---|---|---|---|
| 30 days late in a typical month | 3.10% | 3.17% | [2] |
| 60 days late in a typical month | 0.97% | 0.99% | [2] |
| 60 days late, used cars / new cars | 2.3 times | 2.0 times | [2] |
| 60 days late, compacts and sedans / SUVs | 2.0 times | 1.8 times | [2] |
| 60 days late, pickups / SUVs | 1.1 times | 0.9 times | [2] |
| Reaching 90+ days late, per year | 2.99% | 2.96% | [14] |
| Ever 60+ days late, credit score up to 620 | 24% | 27% | [15] |
| Paid off early, first 12 months | 17% | 15% | [16] |
| Paid off early, months 13-24 of 72-month loans | 15% | 18% | [16] |
| Recovered after a default, credit score above 660 | 41% | 49% | [17] |
| Recovered after a default, credit score up to 600 | 39% | 36% | [17] |
| Average debt left after the car is sold | $14,512 | $11,340 | [18] |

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
  (new cars 1.2%, used cars 1.8%). Ally Financial, a large
  US auto lender, charged off 2.16% in 2024 [19], with more used cars in its mix:
  69% of its retail volume that year, against
  55% here.

**Depreciation.** The residual value guide (`src/config.py`) follows two
studies. The pattern by age is from the Bureau of Labor Statistics [20]: cars lost
24% of their value in the first year, about 12% in each of the next six and about 8% a year
from then to age ten. So in my guide a car loses value twice as fast in year 1 as in years
2-7, and 40% more slowly after that. The level of each class follows iSeeCars
[21]:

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
from 2014 to 2024 [22]. That is what the lender expects a car to be worth. What a
used car really is worth in the simulation follows the price index
[5] instead.

## References

All links accessed December 2026.

1. U.S. Securities and Exchange Commission, Regulation AB, Schedule AL, [17 CFR 229.1125](https://www.law.cornell.edu/cfr/text/17/229.1125).
2. Experian, "State of the Automotive Finance Market, Q4 2024," pages 9-11, 15-16, 19-20, 28, 32-33, 41, 43, 46-47, 53 and 54. [experian.com](https://experian.com/content/dam/noindex/na/us/automotive/finance-trends/2024/experian-safm-q4-2024.pdf)
3. Consumer Financial Protection Bureau, "Negative Equity in Auto Lending," June 2024, pages 2, 13, 14 and 16. [consumerfinance.gov](https://files.consumerfinance.gov/f/documents/cfpb_negative-equity-in-auto-lending-report_2024-06.pdf)
4. Experian, "Bad Credit Car Loan Rates for November 2024" (average rates by credit tier, second quarter of 2024). [experian.com](https://www.experian.com/blogs/ask-experian/bad-credit-car-loan-interest-rates/)
5. U.S. Bureau of Labor Statistics, Consumer Price Index for All Urban Consumers: Used Cars and Trucks, series CUUR0000SETA02, January 2022 to November 2026. [fred.stlouisfed.org](https://fred.stlouisfed.org/data/CUUR0000SETA02.txt)
6. Board of Governors of the Federal Reserve System, "A Note on Recent Dynamics of Consumer Delinquency Rates," FEDS Notes, November 24, 2025, data for Figure 1. [federalreserve.gov](https://www.federalreserve.gov/econres/notes/feds-notes/a-note-on-recent-dynamics-of-consumer-delinquency-rates-accessible-20251124.htm)
7. Cox Automotive, "Wholesale Used-Vehicle Prices Increase in December" (Manheim Used Vehicle Value Index), January 9, 2023. [coxautoinc.com](https://www.coxautoinc.com/market-insights/december-2022-muvvi/)
8. Consumer Financial Protection Bureau, Regulation B (Equal Credit Opportunity Act), [12 CFR 1002.6(b)(2)](https://www.law.cornell.edu/cfr/text/12/1002.6).
9. Uniform Guidelines on Employee Selection Procedures, [29 CFR 1607.4(D)](https://www.law.cornell.edu/cfr/text/29/1607.4).
10. Federal Deposit Insurance Corporation, "Quarterly Banking Profile, Fourth Quarter 2024," Table III-A, cost of funding earning assets. [fdic.gov](https://www.fdic.gov/quarterly-banking-profile/quarterly-banking-profile-fourth-quarter-2024.pdf)
11. Office of the Comptroller of the Currency, Federal Reserve, FDIC and NCUA, "Interagency Policy Statement on Allowances for Credit Losses." [federalreserve.gov](https://www.federalreserve.gov/frrs/guidance/interagency-policy-statement-on-allowances-for-credit-losses.htm)
12. Auto Remarketing, "Edmunds: Down Payments for Financed Used Cars Edge Higher in Q4," January 3, 2025. [autoremarketing.com](https://www.autoremarketing.com/subprime/edmunds-down-payments-for-financed-used-cars-edge-higher-in-q4/)
13. Experian, "Special Report: Inside the Used Vehicle Finance Market," January 21, 2025. [experian.com](https://www.experian.com/blogs/insights/auto-special-report-inside-the-used-vehicle-finance-market/)
14. Federal Reserve Bank of New York, "Household Debt Balances Continue Steady Increase; Delinquency Transition Rates Remain Elevated for Auto and Credit Cards," press release, February 13, 2025. [newyorkfed.org](https://www.newyorkfed.org/newsevents/news/research/2025/20250213)
15. Consumer Financial Protection Bureau, "Data Point: Subprime Auto Loan Outcomes by Lender Type," September 2021, page 24. [consumerfinance.gov](https://files.consumerfinance.gov/f/documents/cfpb_subprime-auto_data-point_2021-09.pdf)
16. Katcher, Li, Mezza and Ramos, "One Month Longer, One Month Later? Prepayments in the Auto Loan Market," Finance and Economics Discussion Series 2024-056, Federal Reserve Board, July 2024, table 4 and page 23. [doi.org](https://doi.org/10.17016/FEDS.2024.056)
17. KBRA, "Auto Loan ABS Indices: December 2023," January 18, 2024. [kbra.com](https://www.kbra.com/publications/GKbCmmMW)
18. Consumer Financial Protection Bureau, "Repossession in Auto Finance," January 2025, pages 4 and 14. [consumerfinance.gov](https://files.consumerfinance.gov/f/documents/cfpb_report-repossession-in-auto-finance_2025-01.pdf)
19. Ally Financial, "Ally Financial Reports Fourth Quarter and Full-Year 2024 Financial Results," press release (Form 8-K, Exhibit 99.1), January 2025. [sec.gov](https://www.sec.gov/Archives/edgar/data/40729/000119312525009950/d891549dex991.htm)
20. U.S. Bureau of Labor Statistics, "A Consumption Measure for Automobiles," Monthly Labor Review, January 2024, chart 1. [bls.gov](https://www.bls.gov/opub/mlr/2024/article/a-consumption-measure-for-automobiles.htm)
21. iSeeCars, "The Top 25 Cars That Hold Their Value Best - and the 25 Worst," 2025 figures. [iseecars.com](https://www.iseecars.com/cars-that-hold-their-value-study)
22. U.S. Bureau of Labor Statistics, Consumer Price Index for All Urban Consumers, series CPIAUCNS, December 2014 and December 2024. [fred.stlouisfed.org](https://fred.stlouisfed.org/data/CPIAUCNS.txt)
