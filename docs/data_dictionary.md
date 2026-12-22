# Data dictionary

All loan data is synthetic. Raw tables are written to `data/raw/` by
`src/generate_data.py`; engineered columns are added by `src/features.py`.

The only real data is `data/external/used_car_prices.csv`: the consumer price index for
used cars and trucks, by `month` (`index`, 1982-1984 = 100, not seasonally adjusted). It is
series [CUUR0000SETA02](https://fred.stlouisfed.org/series/CUUR0000SETA02) of the U.S.
Bureau of Labor Statistics. The simulation uses it for the price of a used car and for what
the car is worth later.

## borrowers.csv

| Column | Description |
|---|---|
| borrower_id | Unique borrower key |
| age | Age in years (kept for reference, **not** used by the models) |
| employment_type | Salaried, Hourly, Self-Employed, Gig/Contract or Retired |
| employment_length_years | Years at current job (some missing) |
| annual_income | Gross annual income, $ |
| home_ownership | Rent, Mortgage or Own |
| credit_score | Bureau score, 300-850 (missing for thin files, which also show almost no credit history) |
| credit_history_years | Age of oldest credit account (**not** a model input: it moves with age) |
| num_delinquencies_2y | Late payments on other accounts, last 2 years |
| num_open_accounts | Open credit accounts |
| recent_inquiries | Recent hard credit inquiries |
| revolving_utilization | Card balances / card limits (some missing) |
| existing_monthly_debt | Monthly debt payments before this loan, $ |
| first_time_buyer | 1 if this is the borrower's first car loan (**not** a model input: it moves with age) |

## vehicles.csv

| Column | Description |
|---|---|
| vehicle_id | Unique vehicle key |
| vehicle_class | Compact, Sedan, SUV, Pickup, Luxury or Electric |
| condition | New or Used |
| model_year | Model year |
| vehicle_age_years | Age at origination |
| mileage | Odometer at origination (**not** a model input: it moves with vehicle age) |
| msrp | Sticker price when new, in dollars of the origination year |
| market_value | Value at origination, $ (collateral) |

## loans.csv

| Column | Description |
|---|---|
| loan_id, borrower_id, vehicle_id | Keys |
| origination_date | First day of the origination month |
| channel | Dealer or Direct |
| trade_in | No trade-in, Positive equity (the old car was worth more than the debt on it) or Negative equity (the difference was added to this loan). **Not** a model input: it works through ltv |
| loan_amount | Amount financed, $ |
| down_payment | Paid up front: cash plus any equity in the traded-in car, $ |
| term_months | 36, 48, 60, 72 or 84 |
| apr | Annual percentage rate the borrower pays (decimal; 0 for promotional loans) |
| lender_apr | Rate the lender earns. Equal to apr, except on 0% loans, where the carmaker pays the difference |
| monthly_payment | Level amortizing payment, $ |

## payments.csv

| Column | Description |
|---|---|
| loan_id | Loan key |
| month_on_book | 1 to 24 |
| scheduled_payment | Payment due, $ |
| amount_paid | Cash received, $ (part payments, catch-up and payoff included) |
| days_past_due | 0, 30, 60 or 90 (90 = default, history stops) |
| balance | Principal still owed after the month, $ (missed payments add no late fees or extra interest) |
| paid_off | 1 if the loan was paid off early this month |

## recoveries.csv

| Column | Description |
|---|---|
| loan_id | Defaulted loan |
| default_month | Month on book of default |
| balance_at_default | Balance owed, $ |
| vehicle_value | What the car was worth that month according to a price guide, $ |
| auction_proceeds | Sale price of repossessed vehicle, $ (0 if not recovered). Any surplus over the debt and fees goes back to the borrower |
| collection_costs | Repossession and auction fees, $ |

## Engineered columns (data/processed/)

| Column | Definition |
|---|---|
| vintage | Year of origination |
| monthly_income, log_income | annual_income / 12, and the log of annual_income |
| pti_ratio | monthly_payment / monthly income |
| dti_ratio | (existing_monthly_debt + monthly_payment) / monthly income |
| ltv | loan_amount / market_value |
| down_payment_pct | down_payment / (loan_amount + down_payment) |
| depreciation_rate | Expected share of value lost over the next year, in dollars |
| projected_ltv_24m | Scheduled balance / projected value at month 24 |
| months_underwater | Months where scheduled balance exceeds projected value |
| default_24m | **Target**: 90+ days past due within 24 months |
| payoff_month | Month the loan was paid off early, if it was |
| open_after_early_window | 1 if the loan was still open and not in default after month 6 |
| early_late_months, early_max_dpd, early_paid_ratio | Behavior in months 1-6 |
| credit_tier | Deep Subprime (<=500), Subprime (501-600), Near Prime (601-660), Prime (661-780), Super Prime (781+), No Score |
| borrower_segment | First-Time Buyer, Retired, Self-Employed / Gig, Hourly Wage, High-Income Salaried ($100k+), Core Salaried |
| pd_logistic, pd_forest | Each model's probability of default (out-of-fold for training vintages) |
| pd | The chosen model's probability of default |
| pd_early | Early-warning model's probability of default in months 7-24 (blank if no longer open) |
| ltv_at_default | Scheduled balance / projected value in the month a default typically happens |
| lgd | Predicted share of the balance lost on a default: (ead + fees - expected auction price) / ead |
| ead | Scheduled balance after the typical number of payments made before default, $ |
| expected_loss | pd x lgd x ead |
| net_loss | Realized loss on a default after auction and fees, $ (0 if no default) |
| profit | Realized 24-month profit after funding, servicing, fees and losses, $ |
| avg_balance_years | Balance outstanding over the window, in dollar-years |
| break_even_apr | APR at which expected 24-month profit is zero |
| margin | lender_apr minus break_even_apr |
| underpriced | True if margin is negative |
| reprice | True if margin is below -1 point |
| risk_band | A (<3%), B (3-7%), C (7-15%), D (15-30%), E (30%+) |
| ltv_band | under 95%, 95-110%, 110-120%, 120%+ |
| margin_band | margin in percentage points, from "-1 or less" to "4 or more" |
