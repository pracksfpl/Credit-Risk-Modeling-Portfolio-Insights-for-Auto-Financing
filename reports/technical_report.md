# Credit Risk Modeling and Portfolio Insights for Auto Financing

*Predicting 24-month default on a simulated auto-loan portfolio*

## Summary

This project builds a model that estimates the chance an auto loan defaults
(90+ days past due) within 24 months, and uses those probabilities to look at
where a lender's portfolio is taking more risk than it is paid for. The data
is **simulated**: 15,000 loans worth $486.6M,
originated 2022-2024.

**Main findings**

- The logistic regression model reaches an AUC of **0.793** on
  2024 loans it never saw, compared with 0.763 using the
  credit score alone. In 20 new random portfolios it won every time, but by
  less (0.017 on average).
- The riskiest 20% of test loans (by model score) contain
  **58%** of all defaults.
- The strongest predictors are credit score, debt-to-income and loan-to-value.
- **11%** of 2024 loans carried an APR below the
  model's break-even rate, assuming the lender funds itself at
  3.5%. They returned -0.9% a
  year (95% interval -1.6% to -0.2%), against
  +3.5% for the rest.
  88% of them were for new cars.
- The APR does not rise with loan-to-value, although the risk does. Loans above 120%
  returned +0.4% a year, against
  +2.7% for all others.
- Compacts and sedans default almost twice as often as SUVs, but mainly because buyers
  with weaker credit choose them.
- Subprime and deep subprime are 11.7% of
  dollars lent but 43.5% of expected loss.
- In a stress test sized on 2006-09 delinquency and 2022 used-car prices, expected
  loss rises 52%.
- The pricing result passed two checks. The underpriced loans lost money in
  19 of 20 new random portfolios (section 11). And with only
  what a lender knew in January 2024, they still returned
  -0.8% a year (section 8).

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
type and home ownership [1]. I therefore generated a synthetic portfolio
(`src/generate_data.py`, random seed 42). Running
`python run_pipeline.py` rebuilds the data, every table and figure, the dashboard,
this report and the slides. `docs/data_dictionary.md` defines every column.

| Table | Rows | Contents |
|---|---|---|
| borrowers | 15,000 | income, employment, credit score and history, existing debt |
| vehicles | 15,000 | class, new/used, age, mileage, value |
| loans | 15,000 | amount, term, APR, payment, origination date, channel |
| payments | one per loan per month | amount paid, days past due, balance, payoff |
| recoveries | 882 | balance at default, auction proceeds, fees |

**Portfolio at a glance:** average loan $32K, average credit
score 707, average APR 9.5%, 24-month
default rate 5.88%.

**How the simulation works**

- Credit scores follow the published share of auto loans in each credit tier
  [2]. Borrowers with more income and a longer credit history tend to
  score higher.
- APRs start from published averages by credit tier for new and used cars
  [3], then vary with loan length and origination year. Some
  new-car loans carry a 0% promotional rate.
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
- Vehicle class has no effect of its own on default. But buyers with weaker credit
  choose compacts and sedans more often, and some classes lose value faster.
- Loans made in 2022, and to a lesser extent 2023, carry slightly more risk than
  2024 loans. Used-car buyers in 2022 also paid inflated prices that fell afterwards.
- Some application fields are missing, as they would be in real data.

Before modeling, `src/validate.py` checks keys, value ranges, the loan payment
formula, gaps in payment histories, that every payment reconciles with the balance
and that every default has a recovery record.

**Monthly roll rates** (where a loan goes the next month):

| From | Current | 30 DPD | 60 DPD | 90+ | Paid off |
|---|---|---|---|---|---|
| Current | 97.2% | 1.9% | 0.0% | 0.0% | 0.9% |
| 30 DPD | 54.0% | 28.2% | 17.9% | 0.0% | 0.0% |
| 60 DPD | 17.8% | 0.0% | 41.1% | 41.1% | 0.0% |

A loan that is 60 days late is 2.3 times as likely to
default the next month as to catch up, so the time to act is at 30 days.

**Is the simulation realistic?** I tuned it until the 2024 loans looked like US auto
loans in the fourth quarter of 2024, as Experian reports them [2]:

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

Experian also reports an average loan-to-value of 110% for new cars and 117% for used
cars, above my 98% and 102%. I did not match it,
because it is also above Experian's own average loan divided by its average car value
(the second row).

| Late payments, all my loans | Simulated | Published |
|---|---|---|
| 30 days late in a typical month | 2.49% | 3.17% |
| 60 days late in a typical month | 0.70% | 0.99% |
| 60 days late, used cars / new cars | 1.9 times | 2.0 times |
| 60 days late, compacts and sedans / SUVs | 1.6 times | 1.8 times |
| 60 days late, pickups / SUVs | 0.8 times | 0.9 times |
| Reaching 90+ days late, per year | 2.94% | 2.96% |
| Ever 60+ days late, credit score up to 620 | 23% | 27% |

- **30 and 60 days late** are from Experian, for loans and leases of every age. Mine
  are at most two years old, so fewer of them are late. Its rates by type of car do not
  average to its total, so I compare only the ratios between them.
- **90+ days late** is from the New York Fed [4] and is a rough
  comparison: I halve the share of loans that default within 24 months, while the Fed
  reports a share of balances.
- **Credit score up to 620** is a check I did not tune to. The Consumer Financial
  Protection Bureau followed subprime loans made in 2014-2016 for three years
  [5]; mine run for two.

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

**Where the depreciation rates come from.** The depreciation features combine
each loan's amortization schedule with a small residual value guide (`src/config.py`),
which I built from two published studies. The pattern by age follows the Bureau of Labor
Statistics [6]: cars lost 24% of their value in the first year, about 12% in
each of the next six and about 8% a year from then to age ten. In my guide a car
therefore loses value twice as fast in year 1 as in years 2-7, and 40% more slowly after
that. The level of each class follows iSeeCars [7]:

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

The final models use 14 numeric and
5 categorical features. I left some out on purpose:

- **Age**, because it is protected under the Equal Credit Opportunity Act.
- **Credit history length and first-time buyer**, because they move with age and
  hardly made the model more accurate (section 9).
- **APR**, because the lender sets it from its own view of risk, so using it to
  predict risk would be circular.
- **Down payment %, loan amount and projected LTV at month 24**, because they
  duplicated other features (correlation or variance inflation problems). The
  largest variance inflation factor left is 3.7.

## 4. Exploring the data

![Figure 1. Default rate rises steeply as credit tier falls.](../outputs/figures/default_by_tier.png)

Credit tier separates risk well, but there is a lot of variation inside each
tier. Among prime borrowers, the default rate is
2.6% when the payment is under 8% of income and
6.7% when it is 16% or more. For subprime borrowers,
a loan-to-value of 120% or more goes with a
32.8% default rate, compared with
13.8% at 95-110%.

![Figure 2. Affordability and collateral matter within each tier.](../outputs/figures/risk_heatmaps.png)

![Figure 3. Default rate by borrower segment and vehicle class.](../outputs/figures/segment_defaults.png)

**Vehicle class looks like a driver of default, but it mostly shows who buys
the car.** Compacts and sedans default almost twice as often as SUVs, and their buyers
have the lowest credit scores. To separate the two, I gave every loan the average default
rate of its credit tier (last column). The borrowers' tiers alone reproduce every class's
default rate to within 0.5 points:

| Vehicle class | Average credit score | Default rate | Rate expected from credit tier |
|---|---|---|---|
| Compact | 651 | 9.4% | 9.1% |
| Sedan | 653 | 9.1% | 9.0% |
| Luxury | 724 | 5.3% | 4.9% |
| SUV | 719 | 5.2% | 5.1% |
| Pickup | 732 | 4.0% | 4.5% |
| Electric | 772 | 2.5% | 2.6% |

What the vehicle does change is how much is lost after a default (section 8).

**Negative equity.** In the first years a car loses value faster than an ordinary loan
pays down. On average, electric loans are projected to be underwater for
21 months, against 10 months for
pickup loans.

![Figure 4. The same loan is underwater far longer if the car loses value fast.](../outputs/figures/negative_equity.png)

**Loan length.** Longer loans default more often:
6.3% of 84-month loans against
3.0% of 36-month loans. Length is only part of the
reason, because borrowers with better credit choose shorter loans (average score
757 at 36 months, 697 at 84).
Longer loans also build equity more slowly, so expected loss (section 8) rises from
0.6% to 2.7% of dollars lent.

**Vintages.** The 2022, 2023 and 2024 vintages defaulted at
6.1%, 5.6% and 5.9%.
The 2022 loans ran highest from month 19 on, as the simulation
intends. The differences are too small to prove with one portfolio (chi-square test,
p = 0.52), but 2022 was also the worst year in 18 of the
20 redraws in section 11.

![Figure 5. Cumulative default by months on book.](../outputs/figures/vintage_curves.png)

## 5. Modeling approach

**Out-of-time split.** I trained on 2022-2023 originations
(10,292 loans, 5.9% default) and
tested on 2024 originations (4,708 loans,
5.9% default). A random split would mix future loans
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
and the forest on its smallest leaf (5 to 100 loans) and the
share of features each split can use.

**Why curved terms.** A plain logistic regression assumes every feature has a
straight-line effect on the log-odds of default. On held-out training folds it
predicted 1.3% default for super prime loans when
0.9% defaulted. I gave the credit score, PTI, DTI and LTV a
smooth curve (a spline). That moved the super prime prediction to
1.1% and lowered cross-validated log loss from
0.1855 to 0.1848.

**Cross-validation results**

| Stage | Model | Best settings | CV AUC (± SD of folds) | CV log loss |
|---|---|---|---|---|
| origination | Logistic Regression | alpha = 100 | 0.814 (± 0.016) | 0.1848 |
| origination | Random Forest | features = 0.5, leaf = 100 | 0.814 (± 0.018) | 0.1858 |
| early warning | Logistic Regression | alpha = 300 | 0.835 (± 0.011) | 0.1742 |
| early warning | Random Forest | features = 0.3, leaf = 25 | 0.831 (± 0.014) | 0.1746 |

The champion (logistic regression) was chosen on cross-validation log
loss, not on its 2024 results.

## 6. Results on 2024 loans

| Model | AUC | 95% CI | KS | PR-AUC | Brier |
|---|---|---|---|---|---|
| Logistic Regression | 0.793 | 0.767-0.819 | 0.450 | 0.225 | 0.0506 |
| Random Forest | 0.790 | 0.761-0.815 | 0.457 | 0.214 | 0.0511 |
| Credit score only | 0.763 | 0.735-0.789 | 0.425 | 0.175 | 0.0524 |

The logistic regression's AUC is higher than the credit score's by 0.020 to 0.041 (95%
bootstrap interval). Its lead over the random forest is too small to be sure of
(-0.003 to 0.011). The forest was at a disadvantage anyway: I simulated risk mostly as a
sum of separate effects, which suits a logistic regression. On real loans the order could
reverse.

![Figure 6. ROC and precision-recall curves on the test vintage.](../outputs/figures/roc_pr_curves.png)

Precision looks low because only 5.9% of loans default:
even a good model flags many borrowers who end up paying.

**Calibration.** The average predicted probability is
5.7% against an actual rate of 5.9%. With
4,708 loans the margin of error is
0.7 points, so this vintage alone shows no problem.
In the redraws of section 11, though, the model predicts 0.6 points too much
on average. The score distribution barely moved (population stability index
0.004; under 0.10 is considered stable).

**Ranking power.** The riskiest 10% of loans default at
21.0% and contain
36% of all defaults. The safest half default at
1.4%.

**As a review flag.** Suppose loans with a predicted probability of at least
5.8% (the KS-optimal point on training data) go to manual
review. That flags 30% of loans, catches
71% of defaults, and is right 14% of
the time:

|  | Flagged | Not flagged |
|---|---|---|
| Actually defaulted | 197 | 81 |
| Actually repaid | 1,212 | 3,218 |

![Figure 7. Predicted against actual default rate, and share of defaults captured.](../outputs/figures/calibration.png)

**Would a simpler or earlier model do as well?** I refit the logistic
regression with other inputs, and with fewer known defaults. The last column repeats
the test on 20 new random portfolios (section 11).

| Logistic regression with | AUC in this report | Average of 20 redraws |
|---|---|---|
| Application fields only | 0.777 | 0.802 |
| Application fields and dollar amounts | 0.786 | 0.808 |
| Application fields and my features (final model) | 0.793 | 0.811 |
| Final model, trained on defaults known in January 2024 | 0.788 | 0.808 |

- **My features help a little.** PTI, DTI, LTV and the depreciation features rank
  loans better than the dollar amounts they are built from (income, loan, payment,
  other debt and car value), here and in 18 of
  the 20 redraws. The gain there averages only 0.004, because the credit
  score does most of the work.
- **A lender could have built it in time.** In January 2024 the 2023 loans had at most
  a year of history, so only 257 of the
  604 training defaults were known. Trained on those, the model ranks
  loans nearly as well. Section 8 repeats the pricing test the same way.

## 7. What predicts default

Permutation importance measures how much AUC drops when one feature is shuffled. I
measured it on loans the model had not seen, the five held-out folds and the 2024
vintage, and averaged the six results. One group alone has too few defaults to rank
the smaller effects.

Credit score matters most by far in both models. Next come
debt-to-income and loan-to-value in the logistic regression, and debt-to-income and
delinquencies, last 2 years in the forest. The black lines overlap from there on, so the exact order is
uncertain.

![Figure 8. Permutation importance, top ten features.](../outputs/figures/feature_importance.png)

For direction and size I refit a plain straight-line logistic regression with
statsmodels, so each effect is a single number. Numeric features are
standardized, so each odds ratio is the effect of a one standard deviation
increase, holding the others fixed. Statistically significant effects (p < 0.05),
strongest first:

| Feature | Odds ratio | 95% CI | p-value | Average of 20 redraws |
|---|---|---|---|---|
| Credit score | 0.48 | 0.40-0.57 | <0.001 | 0.51 |
| Retired (vs. Salaried) | 0.59 | 0.34-1.00 | 0.049 | 0.76 |
| Loan-to-value | 1.55 | 1.26-1.91 | <0.001 | 1.45 |
| Debt-to-income | 1.36 | 1.21-1.54 | <0.001 | 1.29 |
| Payment-to-income | 1.22 | 1.07-1.38 | 0.002 | 1.18 |

I tested 28 effects, so about 1 would pass p < 0.05 by luck
alone. The last column is a stronger check: it averages the same regression over
20 new random portfolios (section 11). Every effect here falls within the range of those redraws.

Three of the features I engineered (LTV, DTI and PTI) add to the credit score. The
depreciation rate does not: its odds ratio of 1.27 is not
significant, and no vehicle class differs significantly from an SUV either. The car
matters after a default, when it decides how much the lender gets back (section 8).

## 8. Portfolio insights

### Expected loss

Expected loss = PD x LGD x EAD, estimated from training-vintage defaults only:

- **PD** (probability of default) comes from the model.
- **EAD** (exposure at default) is the scheduled balance after
  12 payments, the median number made before default.
- **LGD** (loss given default) is the share of that balance not recovered after the
  auction and $900 of repossession fees. It depends on what the
  car is worth by then, so a linear regression predicts it from the loan-to-value
  expected at the time of default. Every extra 10 points add
  4.8 points of LGD. If a car sells for more than the debt
  and fees, the surplus belongs to the borrower, not the lender.

| Vehicle class | LTV at origination | Expected LTV at default | Average LGD |
|---|---|---|---|
| Electric | 97% | 109% | 45.8% |
| Luxury | 99% | 104% | 43.2% |
| SUV | 100% | 102% | 42.5% |
| Sedan | 104% | 102% | 42.5% |
| Compact | 104% | 100% | 41.3% |
| Pickup | 99% | 97% | 40.1% |

Here the depreciation rate matters. Electric cars start with the lowest LTV
(97%), but lose value so fast that it reaches
109% by the time of a typical default. On pickups it
falls to 97%. So if a typical electric-car loan
defaults, the lender expects to lose 46% of the balance, against
40% on a typical pickup loan. The table averages all loans. The ones
that did default lost 46% across all classes, because they started
with higher LTVs (108% on average, against
100% for all loans).

Across the portfolio expected loss is $10.4M
(2.14% of dollars lent). As a back-test, the method predicted
$3.2M of losses for the 2024 vintage and
$3.1M actually occurred. The difference is within the margin
of error (95% interval for the actual figure: $2.7M to $3.5M), but
section 11 shows that the method does lean high.

| Credit tier | Loans | Predicted default | Actual default | Predicted loss | Actual loss |
|---|---|---|---|---|---|
| Deep Subprime | 89 | 32.2% | 32.6% | $234K | $330K |
| Subprime | 608 | 17.1% | 14.3% | $1.1M | $826K |
| Near Prime | 751 | 8.5% | 9.1% | $848K | $748K |
| Prime | 1,756 | 3.2% | 4.3% | $767K | $956K |
| Super Prime | 1,446 | 1.0% | 1.0% | $213K | $136K |
| No Score | 58 | 4.6% | 6.9% | $39K | $68K |

**Are losses this size realistic?** The 2024 loans lost 1.3% of their
average balance a year (new cars 1.1%, used cars
1.6%). Ally Financial, a large US auto lender, charged off 2.16% in
2024 [8], with more used cars in its mix: 69% of its retail volume that
year, against 50% here.

### Where the risk and the profit are

Return here is realized 24-month profit (interest collected minus funding at
3.5%, servicing, fees and losses) per year of average
balance.

| Credit tier | Loans | Default rate | Avg APR | EL rate | Annual return |
|---|---|---|---|---|---|
| Deep Subprime | 291 | 31.6% | 20.9% | 12.82% | +4.1% |
| Subprime | 2,033 | 16.1% | 17.8% | 7.40% | +7.3% |
| Near Prime | 2,413 | 8.9% | 12.7% | 3.65% | +4.9% |
| Prime | 5,527 | 3.5% | 8.0% | 1.30% | +2.0% |
| Super Prime | 4,578 | 0.9% | 5.3% | 0.41% | +0.4% |
| No Score | 158 | 5.7% | 12.1% | 2.07% | +5.0% |

Subprime loans earn +7.3% a year here because
APRs averaging 17.8% more than cover their losses. Super
prime earns only +0.4%: competitive rates
leave almost no margin over the cost of funds.

![Figure 9. Share of dollars lent versus share of expected loss.](../outputs/figures/loss_concentration.png)

Tier alone hides risk. Within prime, loans in model band A (<3%)
returned +2.4% a year, while band
C (7-15%) returned +0.4%, although both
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
10%.

On the 2024 vintage, which played no part in building the model:

| Group | Loans | Avg APR | Break-even APR | Annual return (95% interval) | Profit |
|---|---|---|---|---|---|
| Priced above break-even | 4,208 | 10.6% | 6.7% | +3.5% (+3.3% to +3.8%) | $7.2M |
| Priced below break-even | 500 | 6.3% | 7.3% | -0.9% (-1.6% to -0.2%) | -$246K |

On average the first group pays
3.9 points more than it needs
to, and the second 1.0 points
less. The second group lost money: its whole interval is below zero. In section 11 such
loans also lost money in 19 of 20 new random portfolios.

**Can the break-even rate be trusted?** I sorted the 2024 loans by the gap between
their APR and their break-even APR. Realized returns rise with the gap and land close
to what the model expected: in all 6 groups the expected return is
inside the 95% interval. Loans up to a point short returned
-0.7% a year, and those further below
-1.2%.

![Figure 11. Expected and realized return by pricing margin.](../outputs/figures/return_by_margin.png)

**Would it have worked at the time?** The test above looks ahead: the
model learned from defaults that nobody could have seen yet when the 2024 loans were
made. I repeated it with only the history known on 1 January 2024, and scaled the
probabilities up because young loans have not had time to default. That version flags
11% of the 2024 loans. They returned
-0.8% a year, against
+3.6% for the rest. In the redraws of section 11 the
flagged loans lost money in 19 of 20 portfolios, so the check does not
depend on hindsight. The loss forecast does get a little worse: in the redraws it is
23% too high on average, compared with
17%.

**Most underpriced loans are for new cars.** New cars are
38% of the 2024 loans, but
88% of the underpriced ones. Raising every
underpriced loan to its break-even APR would have brought in $280K
more interest over 24 months, 88% of it from new
cars. New-car rates are so competitive that a little extra risk wipes out the
margin: 41% of super prime new-car loans are below
break-even, and 9% of prime ones.

**How much depends on the funding cost?** The 3.5%
rate is my assumption. In 2024 US banks as a whole paid 2.61% to fund their earning
assets, and banks that focus on consumer loans paid 3.84% [9]. I repeated
the 2024 test with rates on both sides:

| Funding cost | Loans below break-even | Of those, new cars | Return, below (95% interval) | Return, above |
|---|---|---|---|---|
| 2.5% | 3.2% | 82% | -0.2% (-2.0% to +1.3%) | +4.1% |
| 3.5% | 10.6% | 88% | -0.9% (-1.6% to -0.2%) | +3.5% |
| 4.5% | 24.2% | 84% | -1.1% (-1.5% to -0.8%) | +3.2% |
| 5.5% | 40.1% | 73% | -1.6% (-1.9% to -1.3%) | +3.2% |

The share of underpriced loans moves a lot, so the
11% should never be quoted without its assumption.
The pattern is steadier: at every rate most of these loans are for new cars, and as a
group they return less than zero. At the lowest rate, where few loans qualify, the
interval includes zero. The table also covers my other yearly cost: a point more
for servicing has the same effect as a point more for funding.

The 430 loans with a 0% promotional APR are judged at the
rate the lender actually earns after the carmaker's subsidy, so none is flagged
just for being a promotion.

**The APR ignores loan-to-value.** The simulated lender sets rates by
credit tier, term, year, and new or used. Loan-to-value is not on that list, and it
shows:

![Figure 12. The APR stays flat as loan-to-value rises; break-even does not.](../outputs/figures/ltv_pricing.png)

Across all tiers and years, the 787 loans above 120% returned
+0.4% a year, against
+2.7% for the rest. I built the lender this way, so the
lesson is that the method can find such a gap, not that real lenders leave one.

**Example.** These two 2024 loans look alike to the lender: prime borrowers
with nearly the same credit score, a new car and the same rate. The model also sees Loan
B's larger debts and the money it borrows beyond the car's value:

|  | Loan A | Loan B |
|---|---|---|
| Credit score | 770 | 771 |
| Loan | $41K Sedan, 72 months | $37K SUV, 72 months |
| Loan-to-value | 108% | 130% |
| Debt-to-income | 30% | 52% |
| APR | 7.1% | 7.1% |
| PD | 2.4% | 7.9% |
| LGD | 49.2% | 63.2% |
| EAD | $35,659 | $31,970 |
| Expected loss (PD x LGD x EAD) | $419 | $1,599 |
| Break-even APR | 5.5% | 7.7% |
| APR minus break-even | +1.7% | -0.6% |

At 7.1%, a lender should expect to lose money on Loan B.
Neither borrower actually defaulted within 24 months. A break-even rate describes the average of many such
loans, not one borrower.

### Should the lender simply decline risky loans?

![Figure 13. Approval rate, default rate and profit by maximum PD approved.](../outputs/figures/cutoff_tradeoff.png)

I picked the profit-maximizing cutoff on 2022-2023 loans (approve if PD is at
most 37%) and applied it to 2024. It approves
99.0% of loans and
adds only $98K of profit compared with
approving all of them. Profit is almost flat at high cutoffs, so a blunt decline
rule is not the main lever: **pricing is**. One caveat: every loan in this data was
approved by the original lender, so I cannot say how declined applicants would
have performed (reject inference).

### Stress test

I sized the stress case on two real shocks. Between the end of 2006 and early 2009,
the share of US auto-loan balances at least 30 days late rose from 3.42% to 4.57%,
which is 35% higher odds [10]. During 2022, wholesale used-car
prices fell 14.9%, the largest yearly drop in the index's history up to then
[11]. So I raised every loan's odds of default by
35% and cut auction proceeds by
15%, both at once. This assumes that defaults rise in
step with late payments.

Expected loss rises from $10.4M to
$15.8M (+52%). The subprime expected
loss rate goes from 7.4% to
10.9%.

![Figure 14. Expected loss rate by tier, base versus stress.](../outputs/figures/stress_test.png)

## 9. Fair-lending check

Leaving age out of the model does not guarantee fair treatment, because other
features can move with age. Regulation B allows age in a sound scoring model but
does not allow it to count against applicants aged 62 or older [12].

**Features tied to age.** I removed credit history length (correlation
0.86 with age) and the first-time buyer flag
(-0.28). Cross-validated AUC was 0.8142
without them and 0.8151 with them, so little was lost. "Retired"
(0.62) stays as an employment type because it works in favor of older
borrowers: its odds ratio against salaried workers is 0.59.

**Results by age**, on all 15,000 loans. The impact ratio in
parentheses is a band's share with the better outcome (not reviewed, not repriced)
divided by the best band's share:

| Age | Loans | Predicted default | Actual default | Approved | Sent to review | Repriced |
|---|---|---|---|---|---|---|
| Under 25 | 607 | 9.2% | 10.2% | 97.7% | 47.9% (0.61) | 12.7% (1.00) |
| 25-39 | 6,578 | 6.9% | 6.8% | 98.9% | 37.1% (0.74) | 14.1% (0.98) |
| 40-61 | 6,253 | 5.0% | 5.1% | 99.4% | 26.0% (0.87) | 19.3% (0.92) |
| 62+ | 1,562 | 3.2% | 3.3% | 99.7% | 14.7% (1.00) | 24.0% (0.87) |

- **Accuracy.** In every band the prediction is within the margin of error of the
  actual rate, so the model does not overstate risk for any age group.
- **Approval.** At the cutoff from section 8, at least
  97.7% of every band is approved.
- **Review.** The review flag from section 6 would catch
  48% of borrowers under 25 but
  15% of those 62 or older. The impact ratio for the
  Under 25 and 25-39 bands is below 0.80, the "four-fifths" line borrowed
  from employment law [13].
- **Repricing.** My main recommendation would reach older borrowers most.
  24% of loans to the 62+ band were priced below
  break-even, because that group holds more super prime loans with thin margins.
  The impact ratio of 0.87 is above 0.80, but the lender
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

On the 4,444 still-open 2024 loans, AUC improves from
0.790 with the origination score to
0.810 (95% interval for the gain: 0.009 to 0.031). The most
important features are credit score, share of payments made in months 1-6 and debt-to-income.

**A simple rule works too.** 271 of these loans
(6.1%) had at least one late payment in the first six months.
21% of them went on to default, against
4.8% of loans with no late payments. They account for
22% of later defaults. With so few loans the
21% is uncertain: the redraws in section 11 average
22%.

## 11. Would another random draw tell the same story?

Everything above comes from one random portfolio, so some of it could be luck. A real
lender cannot rerun history, but a simulation can. I created 20 more portfolios
with new random seeds, refit both models with the same settings and recomputed the
main results:

| Result | This report | Average of 20 redraws | Lowest to highest |
|---|---|---|---|
| AUC | 0.793 | 0.811 | 0.789 to 0.835 |
| AUC lead over the credit score alone | +0.030 | +0.017 | +0.005 to +0.029 |
| AUC lead over the random forest | +0.004 | +0.005 | -0.003 to +0.014 |
| Predicted minus actual default rate (points) | -0.2 | +0.6 | -0.2 to +1.2 |
| Predicted loss as a share of actual loss | 104% | 117% | 94% to 136% |
| Loans priced below break-even | 10.6% | 11.2% | 9.4% to 12.6% |
| Return on loans below break-even | -0.9% | -0.7% | -1.3% to +0.0% |
| Same, with January 2024 knowledge only | -0.8% | -0.6% | -1.2% to +0.2% |
| Return on loans above break-even | +3.5% | +3.7% | +3.5% to +3.9% |
| Return above 120% loan-to-value | +0.4% | +0.5% | -0.4% to +1.6% |
| Return up to 120% loan-to-value | +2.7% | +2.6% | +2.6% to +2.8% |
| Default rate after an early late payment | 21% | 22% | 18% to 25% |
| Loss given default, electric minus pickup (points) | +5.7 | +5.2 | +3.8 to +6.3 |

**What holds.** The model ranked loans better than the credit score alone in all
20 portfolios, and better than the random forest in 18. Loans priced below
break-even lost money in 19, and loans above 120% loan-to-value
always earned less than the rest. The AUCs range from 0.789 to
0.835. That spread is about as wide as the bootstrap interval in section
6, so the interval was a fair measure of luck.

![Figure 15. Pricing results in this portfolio and in the redraws.](../outputs/figures/redraw_returns.png)

**What was partly luck.** I compared 18 numbers with the redraws: the table above
and the odds ratios in section 7. About 2 should fall outside the range of
all 20 by chance alone. Here 1 did, and the average is the better
estimate:

- AUC lead over the credit score alone: +0.030 here, +0.017 on average

**What one vintage could not show.** The method predicted too much loss in 19 of
20 redraws, by 17% on average. It learned from
2022-2023 loans, which I simulated as slightly riskier than 2024. A real lender faces
the same problem when the economy improves. The error is on the safe side for reserves,
but it also makes some loans look more underpriced than they are.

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
17% of loans as underpriced, against 11% for
2024 alone. I assume the same 3.5% funding cost in every year, and APRs were lower in
2022, when 29% of loans fell short.

![Figure 16. The Portfolio Overview page. A preview drawn in Python from the dashboard's layout and data, not a Power BI screenshot.](../outputs/figures/dashboard_overview.png)

## 13. Recommendations

1. **Price on risk within tiers.** Flag applications whose APR is below the
   break-even APR, starting with new-car loans to prime and super prime borrowers,
   and either reprice them or require more money down. For the 2024 loans this was
   worth at most $280K over 24 months
   (4% of their profit), if every borrower accepted.
   Document the reason, because it would reach older borrowers most (section 9).
2. **Charge for loan-to-value.** For prime loans the break-even APR rises from
   5.5% below 95% LTV to
   7.6% above 120%, but the rate charged
   barely moves. Raise the APR by a similar amount, or require more money down above
   120%. A lower cap would turn away good business: at 110-120% loans still returned
   +1.5% a year.
3. **Watch payment size.** Treat PTI of 16% or more as a manual review trigger,
   even for prime borrowers. Their default rate is 6.7%, against
   2.6% when the payment is under 8% of income.
4. **Act on early delinquency.** Call borrowers at the first late payment in
   months 1-6, before loans reach 60 days.
5. **Plan for stress.** Reserves cover expected losses. Hold enough capital on top
   to absorb the $5.4M
   (52%) that the stress case adds. Banks must reserve
   for the whole loan term [14], so a real reserve would be higher than
   my 24-month figure.
6. **Monitor the model.** In the redraws it usually predicted too much loss, because it
   learned from riskier years. Check calibration and the population stability index on
   each new vintage, and refit when either one drifts.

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
  SEC [1], try gradient boosting, and add a survival model for the timing of
  default.

## References

All links accessed December 2026.

1. U.S. Securities and Exchange Commission, Regulation AB, Schedule AL, [17 CFR 229.1125](https://www.law.cornell.edu/cfr/text/17/229.1125).
2. Experian, "State of the Automotive Finance Market, Q4 2024," pages 9-11, 15-16, 19-20, 28, 33, 41, 43, 47, 53 and 54. [experian.com](https://experian.com/content/dam/noindex/na/us/automotive/finance-trends/2024/experian-safm-q4-2024.pdf)
3. Experian, "Bad Credit Car Loan Rates for November 2024" (average rates by credit tier, second quarter of 2024). [experian.com](https://www.experian.com/blogs/ask-experian/bad-credit-car-loan-interest-rates/)
4. Federal Reserve Bank of New York, "Household Debt Balances Continue Steady Increase; Delinquency Transition Rates Remain Elevated for Auto and Credit Cards," press release, February 13, 2025. [newyorkfed.org](https://www.newyorkfed.org/newsevents/news/research/2025/20250213)
5. Consumer Financial Protection Bureau, "Data Point: Subprime Auto Loan Outcomes by Lender Type," September 2021, page 24. [consumerfinance.gov](https://files.consumerfinance.gov/f/documents/cfpb_subprime-auto_data-point_2021-09.pdf)
6. U.S. Bureau of Labor Statistics, "A Consumption Measure for Automobiles," Monthly Labor Review, January 2024, chart 1. [bls.gov](https://www.bls.gov/opub/mlr/2024/article/a-consumption-measure-for-automobiles.htm)
7. iSeeCars, "The Top 25 Cars That Hold Their Value Best - and the 25 Worst," 2025 figures. [iseecars.com](https://www.iseecars.com/cars-that-hold-their-value-study)
8. Ally Financial, "Ally Financial Reports Fourth Quarter and Full-Year 2024 Financial Results," press release (Form 8-K, Exhibit 99.1), January 2025. [sec.gov](https://www.sec.gov/Archives/edgar/data/40729/000119312525009950/d891549dex991.htm)
9. Federal Deposit Insurance Corporation, "Quarterly Banking Profile, Fourth Quarter 2024," Table III-A, cost of funding earning assets. [fdic.gov](https://www.fdic.gov/quarterly-banking-profile/quarterly-banking-profile-fourth-quarter-2024.pdf)
10. Board of Governors of the Federal Reserve System, "A Note on Recent Dynamics of Consumer Delinquency Rates," FEDS Notes, November 24, 2025, data for Figure 1. [federalreserve.gov](https://www.federalreserve.gov/econres/notes/feds-notes/a-note-on-recent-dynamics-of-consumer-delinquency-rates-accessible-20251124.htm)
11. Cox Automotive, "Wholesale Used-Vehicle Prices Increase in December" (Manheim Used Vehicle Value Index), January 9, 2023. [coxautoinc.com](https://www.coxautoinc.com/market-insights/december-2022-muvvi/)
12. Consumer Financial Protection Bureau, Regulation B (Equal Credit Opportunity Act), [12 CFR 1002.6(b)(2)](https://www.law.cornell.edu/cfr/text/12/1002.6).
13. Uniform Guidelines on Employee Selection Procedures, [29 CFR 1607.4(D)](https://www.law.cornell.edu/cfr/text/29/1607.4).
14. Office of the Comptroller of the Currency, Federal Reserve, FDIC and NCUA, "Interagency Policy Statement on Allowances for Credit Losses." [federalreserve.gov](https://www.federalreserve.gov/frrs/guidance/interagency-policy-statement-on-allowances-for-credit-losses.htm)
