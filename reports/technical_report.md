# Credit Risk Modeling and Portfolio Insights for Auto Financing

*Predicting 24-month default on a simulated auto-loan portfolio*

## Summary

This project builds a model that estimates the chance an auto loan defaults
(90+ days past due) within 24 months, and uses those probabilities to look at
where a lender's portfolio is taking more risk than it is paid for. The data
is **simulated**: 15,000 loans worth $487.1M,
originated 2022-2024.

**Main findings**

- The logistic regression model reaches an AUC of **0.777** on
  2024 loans it never saw, compared with 0.761 using the
  credit score alone.
- The riskiest 20% of test loans (by model score) contain
  **57%** of all defaults.
- The strongest predictors are credit score, debt-to-income and loan-to-value.
- **12%** of 2024 loans carried an APR below the
  model's break-even rate, assuming the lender funds itself at
  3.5%. They returned -0.7% a
  year (95% interval -1.3% to -0.1%), against
  +3.1% for the rest.
  84% of them were for new cars.
- The APR does not rise with loan-to-value, although the risk does. Loans above 120%
  returned +0.2% a year, against
  +2.2% for all others.
- Subprime and deep subprime are 9.4% of
  dollars lent but 32.8% of expected loss.
- In a stress test sized on 2006-09 delinquency and 2022 used-car prices, expected
  loss rises
  53%.
- I repeated the analysis on 20 new random portfolios. The pricing results held
  in all of them, but a few smaller numbers here were partly luck (section 11).
- With only what a lender knew in January 2024, the underpriced loans still returned
  -0.4% a year (section 8).

**What I would recommend**

- Add a model-based break-even APR check to pricing, starting with new-car
  loans.
- Raise the APR with loan-to-value, or require more money down above 120%.
- Contact any borrower who pays late in the first six months.

## 1. Business question

An auto lender has to decide whom to approve and what APR to charge. I set out
to answer three questions:

1. Which loans are likely to default in their first 24 months?
2. What borrower and vehicle characteristics drive that risk?
3. Is the portfolio priced well enough to cover the risk it is taking?

## 2. Data

Lenders publish loan-level files for securitized auto loans through the SEC, but
those files leave out fields I wanted to study, such as total debt, employment
type and home ownership [5]. I therefore generated a synthetic portfolio
(`src/generate_data.py`, random seed 42). Running
`python run_pipeline.py` rebuilds the data, every table and figure, the dashboard,
this report and the slides. `docs/data_dictionary.md` defines every column.

| Table | Rows | Contents |
|---|---|---|
| borrowers | 15,000 | income, employment, credit score and history, existing debt |
| vehicles | 15,000 | class, new/used, age, mileage, value |
| loans | 15,000 | amount, term, APR, payment, origination date, channel |
| payments | one per loan per month | amount paid, days past due, balance, payoff |
| recoveries | 1,010 | balance at default, auction proceeds, fees |

**Portfolio at a glance:** average loan $32K, average credit
score 699, average APR 9.3%, 24-month
default rate 6.73%.

**How the simulation works**

- Credit scores are left-skewed (most borrowers are prime) and correlated with
  income and length of credit history.
- APRs start from published averages by credit tier for new and used cars [4],
  then vary with loan length and origination year. Some new-car loans carry a 0%
  promotional rate.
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
- Loans made in 2022, and to a lesser extent 2023, carry slightly more risk than
  2024 loans. Used-car buyers in 2022 also paid inflated prices that fell afterwards.
- Some application fields are missing, as they would be in real data.

Before modeling, `src/validate.py` checks keys, value ranges, the loan payment
formula, gaps in payment histories, that every payment reconciles with the balance
and that every default has a recovery record.

**Monthly roll rates** (where a loan goes the next month):

| From | Current | 30 DPD | 60 DPD | 90+ | Paid off |
|---|---|---|---|---|---|
| Current | 98.3% | 0.9% | 0.0% | 0.0% | 0.9% |
| 30 DPD | 38.0% | 18.8% | 43.2% | 0.0% | 0.0% |
| 60 DPD | 13.0% | 0.0% | 30.2% | 56.8% | 0.0% |

A loan that is 60 days late is 4.4 times as likely to
default the next month as to catch up, so the time to act is at 30 days.

**Is the simulation realistic?** I tuned it until the 2024 loans looked like
published US figures for late 2024:

| Measure | Simulated | Published | Source |
|---|---|---|---|
| Average new-car loan | $41,643 | $41,068 | [1] |
| Average used-car loan | $24,315 | $26,091 | [1] |
| Average new-car payment | $753 | $737 | [1] |
| Average used-car payment | $529 | $520 | [1] |
| Average new-car APR | 6.7% | 6.6% | [1] |
| Average used-car APR | 12.1% | 11.7% | [2] |
| Prime and super prime share | 71% | 71% | [1] |
| Reached 90+ days late, per year | 3.3% | 3.0% | [3] |

The last row is only a rough comparison: I halve the share of loans that default
within 24 months, while the New York Fed reports a share of balances.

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

The final models use 14 numeric and
5 categorical features. I left some out on purpose:

- **Age**, because it is protected under the Equal Credit Opportunity Act.
- **Credit history length and first-time buyer**, because they move with age and
  did not make the model more accurate (section 9).
- **APR**, because the lender sets it from its own view of risk, so using it to
  predict risk would be circular.
- **Down payment %, loan amount and projected LTV at month 24**, because they
  duplicated other features (correlation or variance inflation problems). The
  largest variance inflation factor left is 3.7.

## 4. Exploring the data

![Figure 1. Default rate rises steeply as credit tier falls.](../outputs/figures/default_by_tier.png)

Credit tier separates risk well, but there is a lot of variation inside each
tier. Among prime borrowers, the default rate is
3.1% when the payment is under 8% of income and
6.3% when it is 16% or more. For subprime borrowers,
a loan-to-value of 120% or more goes with a
32.7% default rate, compared with
17.0% at 95-110%.

![Figure 2. Affordability and collateral matter within each tier.](../outputs/figures/risk_heatmaps.png)

![Figure 3. Default rate by borrower segment and vehicle class.](../outputs/figures/segment_defaults.png)

Borrower segment matters more than vehicle class. Default rates by class only
run from 5.8% to
7.7%. What the vehicle changes is how much is
lost when a loan does default (section 8).

**Negative equity.** A car loses value faster than an ordinary loan pays down.
On average, electric loans are projected to be underwater for
29 months, against 10 months for
pickup loans.

![Figure 4. The same loan is underwater far longer if the car loses value fast.](../outputs/figures/negative_equity.png)

**Loan length.** Longer loans default more often:
7.9% of 84-month loans against
5.1% of 36-month loans, although this portfolio
overstates the effect of length itself (section 7). They also build equity more
slowly, so expected loss (section 8) rises from 1.7% to
3.0% of dollars lent.

**Vintages.** The 2022, 2023 and 2024 vintages defaulted at
7.2%, 6.5% and 6.6%.
The 2022 loans ran highest from month 14 on, as the simulation
intends. The differences are too small to prove with one portfolio (chi-square test,
p = 0.33), but 2022 was also the worst year in 16 of the
20 redraws in section 11.

![Figure 5. Cumulative default by months on book.](../outputs/figures/vintage_curves.png)

## 5. Modeling approach

**Out-of-time split.** I trained on 2022-2023 originations
(10,270 loans, 6.8% default) and
tested on 2024 originations (4,730 loans,
6.6% default). A random split would mix future loans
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
tuned on the strength of its penalty (`alpha`, 1 to 1,000),
and the forest on its smallest leaf (10 to 100 loans) and the
share of features each split can use.

**Why curved terms.** A plain logistic regression assumes every feature has a
straight-line effect on the log-odds of default. On held-out training folds it
predicted 2.5% default for super prime loans when
1.3% defaulted. I gave the credit score, PTI, DTI and LTV a
smooth curve (a spline). That moved the super prime prediction to
2.0% and lowered cross-validated log loss from
0.2160 to 0.2150.

**Cross-validation results**

| Stage | Model | Best settings | CV AUC (± SD of folds) | CV log loss |
|---|---|---|---|---|
| origination | Logistic Regression | alpha = 300 | 0.774 (± 0.018) | 0.2150 |
| origination | Random Forest | features = 0.3, leaf = 50 | 0.768 (± 0.020) | 0.2164 |
| early warning | Logistic Regression | alpha = 100 | 0.792 (± 0.011) | 0.1976 |
| early warning | Random Forest | features = 0.3, leaf = 25 | 0.787 (± 0.012) | 0.1997 |

The champion (logistic regression) was chosen on cross-validation log
loss, not on its 2024 results.

## 6. Results on 2024 loans

| Model | AUC | 95% CI | KS | PR-AUC | Brier |
|---|---|---|---|---|---|
| Logistic Regression | 0.777 | 0.748-0.804 | 0.434 | 0.239 | 0.0556 |
| Random Forest | 0.774 | 0.745-0.801 | 0.440 | 0.231 | 0.0560 |
| Credit score only | 0.761 | 0.732-0.789 | 0.403 | 0.222 | 0.0562 |

The logistic regression's AUC minus the random forest's has a 95% bootstrap interval of -0.0050 to +0.0118. It includes zero, so this test alone cannot separate them. That favors the model that is easier to explain to a credit committee or a regulator. Compared with the credit score alone, the champion's AUC is
higher by 0.002 to 0.030 (95% bootstrap interval).

![Figure 6. ROC and precision-recall curves on the test vintage.](../outputs/figures/roc_pr_curves.png)

Precision looks low because only 6.6% of loans default:
even a good model flags many borrowers who end up paying.

**Calibration.** The average predicted probability is
6.8% against an actual rate of 6.6%. With
4,730 loans the margin of error is
0.7 points, so this vintage alone shows no problem.
Section 11 finds a small lean toward predicting too much. The score distribution
barely moved (population stability index 0.006; under 0.10 is considered
stable).

**Ranking power.** The riskiest 10% of loans default at
25.4% and contain
39% of all defaults. The safest half default at
2.2%.

**As a review flag.** Suppose loans with a predicted probability of at least
7.0% (the KS-optimal point on training data) go to manual
review. That flags 30% of loans, catches
70% of defaults, and is right 15% of
the time:

|  | Flagged | Not flagged |
|---|---|---|
| Actually defaulted | 217 | 93 |
| Actually repaid | 1,209 | 3,211 |

![Figure 7. Predicted against actual default rate, and share of defaults captured.](../outputs/figures/calibration.png)

**Would a simpler or earlier model do as well?** I refit the logistic
regression with other inputs, and with fewer known defaults. The last column repeats
the test on 20 new random portfolios (section 11).

| Logistic regression with | AUC in this report | Average of 20 redraws |
|---|---|---|
| Application fields only | 0.773 | 0.769 |
| Application fields and dollar amounts | 0.778 | 0.774 |
| Application fields and my features (final model) | 0.777 | 0.778 |
| Final model, trained on defaults known in January 2024 | 0.771 | 0.775 |

- **My features help a little.** Here the dollar amounts they are built from (income,
  loan, payment, other debt and car value) rank loans just as well. In the redraws
  PTI, DTI, LTV and the depreciation features did better in
  16 of 20, by 0.004 on average.
  The credit score does most of the work.
- **A lender could have built it in time.** In January 2024 the 2023 loans had at most
  a year of history, so only 315 of the
  700 training defaults were known. Trained on those, the model ranks
  loans nearly as well. Section 8 repeats the pricing test the same way.

## 7. What predicts default

Permutation importance measures how much AUC drops when one feature is shuffled. I
measured it on loans the model had not seen, the five held-out folds and the 2024
vintage, and averaged the six results. One group alone has too few defaults to rank
the smaller effects.

Credit score matters most by far in both models, followed by
debt-to-income. After that they disagree: the logistic regression puts
loan-to-value third, and the forest card utilization. The black lines overlap from there
on, so the exact order is uncertain.

![Figure 8. Permutation importance, top ten features.](../outputs/figures/feature_importance.png)

For direction and size I refit a plain straight-line logistic regression with
statsmodels, so each effect is a single number. Numeric features are
standardized, so each odds ratio is the effect of a one standard deviation
increase, holding the others fixed. Statistically significant effects (p < 0.05),
strongest first:

| Feature | Odds ratio | 95% CI | p-value | Average of 20 redraws |
|---|---|---|---|---|
| Gig/Contract (vs. Salaried) | 1.77 | 1.26-2.48 | <0.001 | 1.77 |
| Credit score | 0.59 | 0.52-0.67 | <0.001 | 0.57 |
| Loan-to-value | 1.48 | 1.25-1.73 | <0.001 | 1.28 |
| Direct (vs. Dealer) | 0.68 | 0.55-0.84 | <0.001 | 0.92 |
| Debt-to-income | 1.32 | 1.19-1.46 | <0.001 | 1.27 |
| Hourly (vs. Salaried) | 1.32 | 1.08-1.61 | 0.007 | 1.33 |
| Self-Employed (vs. Salaried) | 1.31 | 1.00-1.72 | 0.047 | 1.28 |
| Loan term | 1.21 | 1.05-1.40 | 0.010 | 1.07 |
| Payment-to-income | 1.15 | 1.02-1.29 | 0.017 | 1.17 |
| Card utilization | 1.12 | 1.01-1.24 | 0.037 | 1.11 |

I tested 28 effects, so about 1 would pass p < 0.05 by luck
alone. The last column is a stronger check: it averages the same regression over
20 new random portfolios (section 11). Most effects keep their size, but two were
mostly luck: the direct channel (0.68 here,
0.92 on average) and loan term (1.21 here,
1.07 on average). A small p-value does not mean the size is right.

Three of the features I engineered (LTV, DTI and PTI) add to the credit score. The
depreciation rate has no clear effect of its own on whether a borrower defaults (odds
ratio 0.94, not significant). It matters after a
default: electric cars, which lose value fastest, cost the
lender 56% of the balance (49% on average in the
redraws), against 40% for pickups.

## 8. Portfolio insights

### Expected loss

Expected loss = PD x LGD x EAD, estimated from training-vintage defaults only:

- **PD** (probability of default) comes from the model.
- **LGD** (loss given default) is the share of the balance not recovered after
  the auction and $900 of repossession fees. A linear
  regression on vehicle class and loan-to-value predicts it: each extra 10 points
  of LTV adds
  4.9 points of LGD. If a car sells for more than
  the debt and fees, the surplus belongs to the borrower, not the lender.
- **EAD** (exposure at default) is the scheduled balance after
  12 payments, the median number made before default.

| Vehicle class | Average LGD | Default rate |
|---|---|---|
| Electric | 56.1% | 5.8% |
| Compact | 47.3% | 7.7% |
| Luxury | 46.6% | 6.8% |
| Sedan | 43.7% | 6.7% |
| SUV | 43.1% | 6.4% |
| Pickup | 40.1% | 7.1% |

Across the portfolio expected loss is $12.1M
(2.49% of dollars lent). As a back-test, the method predicted
$3.7M of losses for the 2024 vintage and
$3.4M actually occurred. The difference is within the margin
of error (95% interval for the actual figure: $3.0M to $3.8M), but
section 11 shows that the method does lean high.

| Credit tier | Loans | Predicted default | Actual default | Predicted loss | Actual loss |
|---|---|---|---|---|---|
| Deep Subprime | 159 | 31.2% | 30.8% | $426K | $484K |
| Subprime | 464 | 16.7% | 18.5% | $803K | $966K |
| Near Prime | 691 | 9.9% | 8.8% | $801K | $651K |
| Prime | 2,596 | 4.2% | 3.7% | $1.4M | $1.1M |
| Super Prime | 778 | 1.9% | 1.8% | $228K | $162K |
| No Score | 42 | 6.4% | 9.5% | $34K | $42K |

**Are losses this size realistic?** The 2024 loans lost 1.5% of their
average balance a year (new cars 1.0%, used cars
2.1%). Ally Financial, a large US auto lender, charged off 2.16% in
2024 [9], with more used cars in its mix: 69% of its retail volume that year, against
44% here.

### Where the risk and the profit are

Return here is realized 24-month profit (interest collected minus funding at
3.5%, servicing, fees and losses) per year of average
balance.

| Credit tier | Loans | Default rate | Avg APR | EL rate | Annual return |
|---|---|---|---|---|---|
| Deep Subprime | 476 | 31.7% | 20.7% | 13.93% | +3.1% |
| Subprime | 1,419 | 18.6% | 17.6% | 7.26% | +6.1% |
| Near Prime | 2,229 | 9.3% | 12.5% | 3.96% | +4.5% |
| Prime | 8,253 | 4.1% | 7.6% | 1.70% | +1.5% |
| Super Prime | 2,470 | 1.5% | 5.0% | 0.79% | +0.2% |
| No Score | 153 | 7.8% | 12.0% | 2.62% | +4.2% |

Subprime loans earn +6.1% a year here because
APRs averaging 17.6% more than cover their losses. Super
prime earns only +0.2%: competitive rates
leave almost no margin over the cost of funds.

![Figure 9. Share of dollars lent versus share of expected loss.](../outputs/figures/loss_concentration.png)

Tier alone hides risk. Within prime, loans in model band A (<3%)
returned +1.9% a year, while band
C (7-15%) returned +0.2%, although both
were priced as "prime".

![Figure 10. Risk-adjusted return by credit tier and model risk band.](../outputs/figures/return_by_tier_band.png)

### Is each loan priced for its risk?

For every loan I solved for the APR at which expected profit is zero:

```
break-even APR = funding + servicing + (expected loss + origination cost) / balance
```

My cost assumptions are 3.5% a year for funding,
0.75% of the balance a year for servicing and
$350 to book a loan. The balance is measured in
dollar-years ($1 owed for one year). It allows for defaults that stop paying partway
through and for early payoffs, which cut the average balance by
9%.

On the 2024 vintage, which played no part in building the model:

| Group | Loans | Avg APR | Break-even APR | Annual return (95% interval) | Profit |
|---|---|---|---|---|---|
| Priced above break-even | 4,180 | 10.5% | 7.1% | +3.1% (+2.8% to +3.3%) | $6.1M |
| Priced below break-even | 550 | 6.3% | 7.3% | -0.7% (-1.3% to -0.1%) | -$202K |

On average the first group pays
3.4 points more than it needs
to, and the second 0.9 points
less.

**Can the break-even rate be trusted?** I sorted the 2024 loans by the gap between
their APR and their break-even APR. Realized returns rise with the gap and land close
to what the model expected: in all 6 groups the expected return is
inside the 95% interval. Loans less than a point short roughly broke even, so the
money was lost on the 177 loans that were further below.

![Figure 11. Expected and realized return by pricing margin.](../outputs/figures/return_by_margin.png)

**Would it have worked at the time?** The test above looks ahead: the
model learned from defaults that nobody could have seen yet when the 2024 loans were
made. I repeated it with only the history known on 1 January 2024, and scaled the
probabilities up because young loans have not had time to default. That version flags
13% of the 2024 loans. They returned
-0.4% a year, against
+3.1% for the rest. In the redraws of section 11 the
flagged loans lost money in 18 of 20 portfolios. So the check still
works, but less sharply, and it overstates losses more: by
19%, compared with 9%.

**Most underpriced loans are for new cars.** New cars are
43% of the 2024 loans, but
84% of the underpriced ones. Raising every
underpriced loan to its break-even APR would have brought in $255K
more interest over 24 months, 89% of it from new
cars. New-car rates are so competitive that a little extra risk wipes out the
margin: 50% of super prime new-car loans are below
break-even, and 15% of prime ones.

**How much depends on the funding cost?** The 3.5%
rate is my assumption. In 2024 US banks as a whole paid 2.61% to fund their earning
assets, and banks that focus on consumer loans paid 3.84% [10]. I repeated the 2024
test with rates on both sides:

| Funding cost | Loans below break-even | Of those, new cars | Return, below (95% interval) | Return, above |
|---|---|---|---|---|
| 2.5% | 3.7% | 78% | -1.3% (-2.9% to +0.1%) | +3.8% |
| 3.5% | 11.6% | 84% | -0.7% (-1.3% to -0.1%) | +3.1% |
| 4.5% | 26.9% | 80% | -0.9% (-1.3% to -0.6%) | +2.7% |
| 5.5% | 46.0% | 72% | -1.3% (-1.6% to -1.1%) | +2.7% |

The share of underpriced loans moves a lot, so the
12% should never be quoted without its assumption.
The pattern is steadier: at every rate most of these loans are for new cars, and as a
group they return less than zero. The evidence is weakest at
2.5%, where only 177 loans qualify and
the interval includes zero. The table also covers my other yearly cost: a point more
for servicing has the same effect as a point more for funding.

The 399 loans with a 0% promotional APR are judged at the
rate the lender actually earns after the carmaker's subsidy, so none is flagged
just for being a promotion.

**The APR ignores loan-to-value.** The simulated lender sets rates by
credit tier, term, year, and new or used. Loan-to-value is not on that list, and it
shows:

![Figure 12. The APR stays flat as loan-to-value rises; break-even does not.](../outputs/figures/ltv_pricing.png)

Across all tiers and years, the 766 loans above 120% returned
+0.2% a year, against
+2.2% for the rest. I built the lender this way, so the
lesson is that the method can find such a gap, not that real lenders leave one.

**Example.** Two prime borrowers financed new cars at the same rate,
but the model sees very different risk:

|  | Loan A | Loan B |
|---|---|---|
| Credit score | 717 | 662 |
| Loan | $57K Pickup, 60 months | $69K SUV, 72 months |
| Loan-to-value | 93% | 127% |
| APR | 7.0% | 7.0% |
| PD | 1.5% | 9.6% |
| LGD | 36.1% | 55.9% |
| EAD | $47,437 | $59,020 |
| Expected loss (PD x LGD x EAD) | $262 | $3,155 |
| Break-even APR | 5.0% | 7.7% |
| APR minus break-even | +2.0% | -0.7% |

At 7.0%, a lender should expect to lose money on Loan B.
Neither borrower actually defaulted within 24 months. A break-even rate describes the average of many such
loans, not one borrower.

### Should the lender simply decline risky loans?

![Figure 13. Approval rate, default rate and profit by maximum PD approved.](../outputs/figures/cutoff_tradeoff.png)

I picked the profit-maximizing cutoff on 2022-2023 loans (approve if PD is at
most 42%) and applied it to 2024. It approves
99.6% of loans and
adds only $95K of profit compared with
approving all of them. Profit is almost flat at high cutoffs, so a blunt decline
rule is not the main lever: **pricing is**. One caveat: every loan in this data was
approved by the original lender, so I cannot say how declined applicants would
have performed (reject inference).

### Stress test

I sized the stress case on two real shocks. Between the end of 2006 and early 2009,
the share of US auto-loan balances at least 30 days late rose from 3.42% to 4.57%,
which is 35% higher odds [11]. During 2022, wholesale used-car prices fell 14.9%, the
largest yearly drop in the index's history up to then [12]. So I raised every loan's
odds of default by 35% and cut auction
proceeds by 15%, both at once. This assumes that
defaults rise in step with late payments.

Expected loss rises from $12.1M to
$18.5M (+53%). The subprime expected
loss rate goes from 7.3% to
10.8%.

![Figure 14. Expected loss rate by tier, base versus stress.](../outputs/figures/stress_test.png)

## 9. Fair-lending check

Leaving age out of the model does not guarantee fair treatment, because other
features can move with age. Regulation B allows age in a sound scoring model but
does not allow it to count against applicants aged 62 or older [6].

**Features tied to age.** I removed credit history length (correlation
0.86 with age) and the first-time buyer flag
(-0.28). Cross-validated AUC was 0.7738
without them and 0.7734 with them, so nothing was lost. "Retired"
(0.62) stays as an employment type because it does not count
against older borrowers: its odds ratio against salaried workers is
0.86 (not significant).

**Results by age**, on all 15,000 loans. The impact ratio in
parentheses is a band's share with the better outcome (not reviewed, not repriced)
divided by the best band's share:

| Age | Loans | Predicted default | Actual default | Approved | Sent to review | Repriced |
|---|---|---|---|---|---|---|
| Under 25 | 607 | 10.0% | 11.5% | 98.8% | 48.1% (0.61) | 16.1% (1.00) |
| 25-39 | 6,578 | 7.8% | 7.9% | 99.3% | 35.6% (0.75) | 17.7% (0.98) |
| 40-61 | 6,253 | 6.1% | 5.8% | 99.6% | 25.7% (0.87) | 21.0% (0.94) |
| 62+ | 1,562 | 4.3% | 3.9% | 99.9% | 14.7% (1.00) | 25.9% (0.88) |

- **Accuracy.** In every band the prediction is within the margin of error of the
  actual rate, so the model does not overstate risk for any age group.
- **Approval.** At the cutoff from section 8, at least
  98.8% of every band is approved.
- **Review.** The review flag from section 6 would catch
  48% of borrowers under 25 but
  15% of those 62 or older. The impact ratio for the
  Under 25 and 25-39 bands is below 0.80, the "four-fifths" line borrowed
  from employment law [7].
- **Repricing.** My main recommendation would reach older borrowers most.
  26% of loans to the 62+ band were priced below
  break-even, because that group holds more super prime loans with thin margins.
  The impact ratio of 0.88 is above 0.80, but the lender
  should document the cost behind every rate change.

The review gap reflects real differences in default rates in this data. A lender
would still have to show the rule is necessary and look for a less one-sided
alternative. Age is the only protected trait in the data, so race and sex could
not be tested.

## 10. Early-warning model

After a loan is on the books, payment behavior adds information. This second
model (a logistic regression, tuned the same way) adds
three features from months 1-6 (number of late months, worst delinquency and share
of payments made) and predicts default in months 7-24. It only uses loans still
open after month 6, so no outcome leaks into the features.

On the 4,446 still-open 2024 loans, AUC improves from
0.773 with the origination score to
0.798 (95% interval for the gain: 0.013 to 0.038). The most
important features are credit score, share of payments made in months 1-6 and loan-to-value.

**A simple rule works too.** 106 of these loans
(2.4%) had at least one late payment in the first six months.
45% of them went on to default, against
5.4% of loans with no late payments. They account for
17% of later defaults. With so few loans the
45% is uncertain: the redraws in section 11 average
37%.

## 11. Would another random draw tell the same story?

Everything above comes from one random portfolio, so some of it could be luck. A real
lender cannot rerun history, but a simulation can. I created 20 more portfolios
with new random seeds, refit both models with the same settings and recomputed the
main results:

| Result | This report | Average of 20 redraws | Lowest to highest |
|---|---|---|---|
| AUC | 0.777 | 0.778 | 0.752 to 0.805 |
| AUC lead over the credit score alone | +0.017 | +0.015 | +0.000 to +0.028 |
| AUC lead over the random forest | +0.003 | +0.006 | -0.004 to +0.016 |
| Predicted minus actual default rate (points) | +0.3 | +0.5 | -0.3 to +1.1 |
| Predicted loss as a share of actual loss | 109% | 114% | 105% to 125% |
| Loans priced below break-even | 11.6% | 12.5% | 11.1% to 13.7% |
| Return on loans below break-even | -0.7% | -0.8% | -1.6% to -0.1% |
| Same, with January 2024 knowledge only | -0.4% | -0.5% | -1.2% to +0.0% |
| Return on loans above break-even | +3.1% | +3.2% | +2.9% to +3.5% |
| Return above 120% loan-to-value | +0.2% | +0.1% | -0.9% to +1.0% |
| Return up to 120% loan-to-value | +2.2% | +2.2% | +2.1% to +2.3% |
| Default rate after an early late payment | 45% | 37% | 30% to 44% |
| Loss given default, electric cars | 56% | 49% | 46% to 53% |

**What holds.** The model ranked loans better than the credit score alone in all
20 portfolios, and better than the random forest in 17. Loans priced below
break-even never made money, and loans above 120% loan-to-value always earned much less
than the rest. The AUCs range from 0.752 to 0.805, close to
the bootstrap interval in section 6, so that interval was a fair measure of luck.

![Figure 15. Pricing results in this portfolio and in the redraws.](../outputs/figures/redraw_returns.png)

**What was partly luck.** Four numbers fall outside the range of all 20 redraws:
the 45% default rate after an early late payment, the
56% loss on electric cars, and the effects of direct loans and loan
length (section 7). The averages are better estimates.

**What one vintage could not show.** The method predicted too much loss in all 20
redraws, by 14% on average. It learned from 2022-2023 loans,
which I simulated as slightly riskier than 2024. A real lender faces the same problem
when the economy improves. The error is on the safe side for reserves, but it also makes
some loans look more underpriced than they are.

## 12. Power BI dashboard

`dashboard/AutoLoanRisk.pbip` has three pages, each with vintage, condition and
vehicle class filters:

- **Portfolio Overview** - default rate by credit tier, borrower segment and vehicle
  class.
- **Risk Drivers** - default rate by payment-to-income and loan-to-value, and
  predicted versus actual defaults on the 2024 loans.
- **Loss and Pricing** - return by tier and risk band, expected loss, and pricing by
  tier.

The pages cover all three years until a vintage is chosen, so the pricing page counts
20% of loans as underpriced, against 12% for
2024 alone. I assume the same 3.5% funding cost in every year, and APRs were lower in
2022, when 34% of loans fell short.

![Figure 16. The Portfolio Overview page. A preview drawn in Python from the dashboard's layout and data, not a Power BI screenshot.](../outputs/figures/dashboard_overview.png)

## 13. Recommendations

1. **Price on risk within tiers.** Flag applications whose APR is below the
   break-even APR, starting with new-car loans to prime and super prime borrowers,
   and either reprice them or require more money down. For the 2024 loans this was
   worth at most $255K over 24 months
   (4% of their profit), if every borrower accepted.
   Document the reason, because it would reach older borrowers most (section 9).
2. **Charge for loan-to-value.** Raise the APR as LTV rises, or require more money
   down above 120%, where loans returned +0.2% a year. A lower cap
   would turn away good business: at 110-120% they still returned
   +1.8%.
3. **Watch payment size.** Treat PTI of 16% or more as a manual review trigger,
   even for prime borrowers. Their default rate is 6.3%, against
   3.1% when the payment is under 8% of income.
4. **Act on early delinquency.** Call borrowers at the first late payment in
   months 1-6, before loans reach 60 days.
5. **Plan for stress.** Reserves cover expected losses. Hold enough capital on top
   to absorb the $6.4M
   (53%) that the stress case adds. Banks must reserve
   for the whole loan term [8], so a real reserve would be higher than my 24-month
   figure.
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
  SEC [5], try gradient boosting, and add a survival model for the timing of
  default.

## References

All links accessed December 2026.

1. Experian, "New electric vehicle financing grows more than 30% year-over-year, according to Experian report," press release, December 5, 2024. [experianplc.com](https://www.experianplc.com/newsroom/press-releases/2024/new-electric-vehicle-financing-grows-more-than-30--year-over-yea)
2. Experian, "Electric Vehicle Registrations Experience Resurgence as Adoption Grows Year-Over-Year," December 5, 2024. [experian.com](https://www.experian.com/blogs/insights/electric-vehicle-registrations-experience-resurgence-as-adoption-grows-year-over-year)
3. Federal Reserve Bank of New York, "Household Debt Balances Continue Steady Increase; Delinquency Transition Rates Remain Elevated for Auto and Credit Cards," press release, February 13, 2025. [newyorkfed.org](https://www.newyorkfed.org/newsevents/news/research/2025/20250213)
4. Experian, "Bad Credit Car Loan Rates for November 2024" (average rates by credit tier, second quarter of 2024). [experian.com](https://www.experian.com/blogs/ask-experian/bad-credit-car-loan-interest-rates/)
5. U.S. Securities and Exchange Commission, Regulation AB, Schedule AL, [17 CFR 229.1125](https://www.law.cornell.edu/cfr/text/17/229.1125).
6. Consumer Financial Protection Bureau, Regulation B (Equal Credit Opportunity Act), [12 CFR 1002.6(b)(2)](https://www.law.cornell.edu/cfr/text/12/1002.6).
7. Uniform Guidelines on Employee Selection Procedures, [29 CFR 1607.4(D)](https://www.law.cornell.edu/cfr/text/29/1607.4).
8. Office of the Comptroller of the Currency, Federal Reserve, FDIC and NCUA, "Interagency Policy Statement on Allowances for Credit Losses." [federalreserve.gov](https://www.federalreserve.gov/frrs/guidance/interagency-policy-statement-on-allowances-for-credit-losses.htm)
9. Ally Financial, "Ally Financial Reports Fourth Quarter and Full-Year 2024 Financial Results," press release (Form 8-K, Exhibit 99.1), January 2025. [sec.gov](https://www.sec.gov/Archives/edgar/data/40729/000119312525009950/d891549dex991.htm)
10. Federal Deposit Insurance Corporation, "Quarterly Banking Profile, Fourth Quarter 2024," Table III-A, cost of funding earning assets. [fdic.gov](https://www.fdic.gov/quarterly-banking-profile/quarterly-banking-profile-fourth-quarter-2024.pdf)
11. Board of Governors of the Federal Reserve System, "A Note on Recent Dynamics of Consumer Delinquency Rates," FEDS Notes, November 24, 2025, data for Figure 1. [federalreserve.gov](https://www.federalreserve.gov/econres/notes/feds-notes/a-note-on-recent-dynamics-of-consumer-delinquency-rates-accessible-20251124.htm)
12. Cox Automotive, "Wholesale Used-Vehicle Prices Increase in December" (Manheim Used Vehicle Value Index), January 9, 2023. [coxautoinc.com](https://www.coxautoinc.com/market-insights/december-2022-muvvi/)
