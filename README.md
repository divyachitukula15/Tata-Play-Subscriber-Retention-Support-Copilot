# Tata Play — Data Analytics and LLM Support Copilot

## Overview

This project analyzes a fictional Tata Play subscriber dataset to understand customer churn, subscriber segments, and retention opportunities. It also develops an LLM-powered support copilot for ticket classification, information extraction, policy-based question answering, and retention briefs.

All monetary values are represented in INR. The analysis uses data up to 31 March 2026.

## Reproduce

### Environment Setup

- Python: 3.11 / 3.12
- A virtual environment is used to isolate project dependencies.
- Dependencies are recorded in `requirements.txt` using `pip freeze`.
- The supplied `generate_data.py` and `mock_llm.py` files are retained unmodified.

### Install Dependencies

```bash
python -m venv venv
source venv/Scripts/activate
pip install -r requirements.txt
```

### Generate Data

```bash
python generate_data.py
```

## Part A — Data Foundation

### 1. Environment Setup and Data Generation

Created the project environment, installed the required dependencies, and generated the synthetic Tata Play datasets using the supplied data generator.

Generator output:

```text
generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5
```

### 2. Raw Data Audit

The raw datasets were inspected before cleaning to understand their dimensions, data types, missing values, duplicates, and data-quality issues.

#### 2.1 Subscribers Dataset

- Shape: **2,415 rows × 17 columns**

| Data type | Columns |
|---|---|
| object/string | subscriber_id, city, plan_id, payment_mode, auto_renew, closure_request_logged |
| int64 | tenure_months, add_on_count, monthly_recharge_inr, channels_watched, support_calls_90d, churned |
| float64 | age, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, next_cycle_recharge_inr |

**Missing values**

| Column | Missing count | Missing % |
|---|---:|---:|
| age | 99 | 4.10% |
| payment_mode | 116 | 4.80% |
| next_cycle_recharge_inr | 516 | 21.37% |
| All remaining columns | 0 | 0.00% |

#### 2.2 Recharges Dataset

- Shape: **13,055 rows × 6 columns**
- All six columns were initially stored as object/string data types.

| Column | Data type | Missing count | Missing % |
|---|---|---:|---:|
| recharge_id | object | 0 | 0.00% |
| subscriber_id | object | 0 | 0.00% |
| recharge_date | object | 0 | 0.00% |
| amount_inr | object | 0 | 0.00% |
| status | object | 0 | 0.00% |
| channel | object | 0 | 0.00% |

#### 2.3 Additional Data Quality Findings

| Issue | Finding |
|---|---:|
| Duplicate subscriber rows | 15 |
| Unique subscriber IDs | 2,400 |
| Duplicate recharge rows | 60 |
| Unique recharge IDs | 12,995 |
| Invalid age values | 6 |
| Distinct city representations | 22 |
| Non-numeric recharge amounts | 366 |
| Recharge records with unknown subscribers | 10 |
| Blank next-cycle recharge values | 516 |

The audit identified inconsistent city names, inconsistent auto-renew and recharge status values, invalid ages, duplicate records, non-numeric recharge amounts, and missing values. These findings were used to define the cleaning steps.

### 3. Data Cleaning

Cleaning was performed on the raw datasets using explicit rules. Missing values were not filled during Part A.

#### 3.1 Subscribers Cleaning

| Cleaning rule | Action / Result |
|---|---|
| Exact duplicate rows | Removed 15 duplicate rows |
| City standardization | Normalized 22 city representations into 7 cities |
| Bombay | Mapped to Mumbai |
| New Delhi | Mapped to Delhi |
| Madras | Mapped to Chennai |
| Bangalore | Mapped to Bengaluru |
| Hyd | Mapped to Hyderabad |
| Calcutta | Mapped to Kolkata |
| Auto-renew standardization | Converted Yes/Y/yes to Yes and No/N/no to No |
| Invalid ages | Set 6 invalid age values outside the 10–100 range to missing |
| Missing age | Preserved as missing |
| Missing payment_mode | Preserved as missing |
| Missing next_cycle_recharge_inr | Preserved as missing |

**Final subscriber dataset**

- Rows: **2,400**
- Unique cities: **7**
- Auto-renew values: Yes and No only.
- Missing age values: 104
- Missing payment_mode values: 114
- Churned subscribers: 514 (**21.42%**)

**Final city distribution**

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |
| **Total** | **2,400** |

**Auto-renew distribution**

| Auto-renew | Subscribers |
|---|---:|
| No | 1,355 |
| Yes | 1,045 |
| **Total** | **2,400** |

#### 3.2 Recharges Cleaning

| Cleaning rule | Action / Result |
|---|---|
| Exact duplicate rows | Removed 60 duplicate rows |
| Unknown subscriber IDs | Removed 10 orphan recharge records |
| Non-numeric recharge amounts | Rebuilt 364 remaining invalid amounts using the subscriber's monthly_recharge_inr |
| Recharge status | Converted status values to lowercase |
| Recharge date | Parsed recharge_date into a date format |
| Plans dataset | Copied unchanged; no cleaning was required |

There were 366 non-numeric recharge amounts in the raw audit. After duplicate and orphan-record removal, 364 remaining invalid amounts were rebuilt.

**Final recharge dataset**

| Metric | Result |
|---|---:|
| Final recharge rows | 12,985 |
| Successful recharges | 11,442 |
| Failed recharges | 1,422 |
| Pending recharges | 121 |
| Rebuilt recharge amounts | 364 |
| Total successful recharge amount | ₹6,457,573 |

#### 3.3 Missing Value Handling

No missing values were filled during Part A.

Missing subscriber values were preserved in the cleaned dataset.

#### 3.4 Cleaned Output Files

- `data/clean/subscribers.csv`
- `data/clean/recharges.csv`
- `data/clean/plans.csv`


### 4. SQLite Database and SQL Queries

The cleaned CSV datasets were loaded into a SQLite database named `data/tataplay.db`.

#### 4.1 Database Tables

| Table | Rows |
|---|---:|
| subscribers | 2,400 |
| recharges | 12,985 |
| plans | 6 |

All three tables were successfully created and verified.

#### 4.2 SQL Q1 — Revenue by Plan

Calculated successful recharge revenue, average recharge amount, and unique subscribers for each plan.

| Plan | Total Revenue (₹) | Average Recharge (₹) | Unique Subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

**Observation:** Premium generated the highest total successful recharge revenue.

#### 4.3 SQL Q2 — Subscribers Without Successful Recharges

Used a LEFT JOIN to identify subscribers who had no successful recharge records.

- Subscribers without successful recharges: **76**
- Among them, subscribers with zero tenure: **68**

**Why LEFT JOIN?**

LEFT JOIN preserves all subscriber records, including subscribers without matching successful recharge records. An INNER JOIN would exclude those subscribers.

#### 4.4 SQL Q3 — City-wise Ranking of Successful Recharge Spend

Used SQL window functions:

- `RANK()`
- `DENSE_RANK()`
- `ROW_NUMBER()`

**Number of top-ranked subscribers by city using RANK() = 1**

| City | Top-ranked subscribers |
|---|---:|
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

Kolkata demonstrates why ranking functions behave differently when ties occur.

| Subscriber ID | Total Spend (₹) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

- `RANK()` gives tied records the same rank and leaves gaps.
- `DENSE_RANK()` gives tied records the same rank without gaps.
- `ROW_NUMBER()` assigns a unique sequential number to every row.

**Observation:** RANK() is useful when all subscribers sharing the highest spend should be identified, including ties.

#### 4.5 SQL Q4 — Running Total for a Subscriber

Calculated the running total of successful recharge amounts for subscriber `TP00010`, ordered by recharge date and recharge ID.

- Subscriber ID: **TP00010**
- Successful recharge records: **5**
- Final cumulative recharge amount: **₹2,490**

A window function with `SUM()` and an explicit `ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW` frame was used to calculate the cumulative total.

#### 4.6 SQL Source File

All four SQL queries are maintained in:

`sql/queries.sql`

The queries cover revenue aggregation, subscribers without successful recharges, ranking functions, and running totals.