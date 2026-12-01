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

## Part B – Churn Prediction
### 1. Frame the Problem

| Question | Answer |
|---|---|
| What decision does the prediction drive? | It helps identify subscribers who are likely to cancel their subscription in April 2026, so the company can take action to retain them. |
| Who acts on the prediction and what do they do? | The Subscriber Retention team uses the predictions to identify high-risk subscribers and provide suitable retention offers. |
| What is the exact target column? | `churned` |
| Is the target a number, category or absent? | It is a binary category: `1` means the subscriber cancelled, and `0` means the subscriber did not cancel. |
| What are the wrong prediction costs? | Missing a subscriber who actually leaves costs INR 1,200. Offering a deal to someone who would have stayed costs INR 300. |

### 2. Modelling Table and Data Split

I combined subscriber information with recharge history to create the modelling table.

I created these three features from the recharge data:
- `n_success_6m`: Number of successful recharges in the last 6 months.
- `n_failed_6m`: Number of failed recharges in the last 6 months.
- `recency_days`: Number of days since the last successful recharge.

I used `churned` as the target column. I excluded `closure_request_logged` and `next_cycle_recharge_inr` because they could cause data leakage.

I split the data into training, validation, and testing sets using stratified sampling with `random_state=42`.

| Dataset | Rows |
|---|---:|
| Training | 1,440 |
| Validation | 480 |
| Testing | 480 |
| **Total** | **2,400** |

Stratified splitting maintained the churn class distribution across all three datasets. I kept subscriber IDs separate from the model features.

### 2(b). Data Leakage Experiment

I trained two Random Forest models using the same training and validation data.

- **Clean Model:** Used only the permitted modelling features.
- **Leaky Model:** Included `closure_request_logged` and `next_cycle_recharge_inr`, which contain information that could reveal the target.

I compared both models using validation accuracy and F1-score.

| Model | Validation Accuracy | Validation F1 |
|---|---:|---:|
| Clean Model | 0.82 | 0.51 |
| Leaky Model | 0.983 | 0.961 |

The leaky model achieved unusually high scores because it used information related to the target. This shows why leakage columns must be excluded from the actual prediction model.

### 3. Data Preprocessing

I used separate preprocessing methods for numerical and categorical columns.

- Numerical columns: Missing values were filled using the median, followed by StandardScaler.
- Categorical columns: Missing values were filled using the most frequent value, followed by OneHotEncoder with `handle_unknown="ignore"`.

I fitted the preprocessing pipeline only on the training data and used the same fitted pipeline to transform validation and test data. This helped prevent data leakage.

**Preprocessing Results:**

| Dataset | Rows | Processed Features |
|---|---:|---:|
| Training | 1,440 | 31 |
| Validation | 480 | 31 |
| Testing | 480 | 31 |

- Age median used for imputation: 38
- Training tenure mean used by the scaler: 22.65
- Full dataset tenure mean: 22.46
- Missing values after preprocessing: 0

All preprocessing checks passed successfully.

### 4. Baselines, Simple Models and Overfitting

I evaluated a majority-class baseline and three machine learning models using the training and validation datasets.

#### 4.1 Majority-Class Baseline

I used `DummyClassifier(strategy="most_frequent")` as the baseline model. It always predicts the majority class (customers who do not churn).

- Validation Accuracy: **0.7854**
- Churn-class F1-score: **0.0000**

The baseline has a reasonable accuracy because most customers do not churn, but it fails to identify churn customers.

#### 4.2 Model Comparison

I trained Logistic Regression, Decision Tree and Random Forest models and evaluated their validation performance.

| Model | Training Accuracy | Validation F1-score |
|---|---:|---:|
| Logistic Regression | — | 0.5604 |
| Decision Tree | 1.0000 | 0.4595 |
| Random Forest | 1.0000 | 0.5143 |

#### 4.3 Logistic Regression Evaluation

Logistic Regression achieved the following validation results:

| Metric | Score |
|---|---:|
| Accuracy | 0.8333 |
| Precision | 0.6456 |
| Recall | 0.4951 |
| F1-score | 0.5604 |

#### 4.4 Decision Tree Depth Experiment

I tested Decision Tree models with maximum depths from 1 to 10 to understand how tree complexity affects training and validation performance.

| Max Depth | Training Accuracy | Validation F1-score |
|---:|---:|---:|
| 1 | 0.814583 | 0.433862 |
| 2 | 0.831944 | 0.412903 |
| 3 | 0.838889 | 0.407643 |
| 4 | 0.843750 | 0.421687 |
| 5 | 0.862500 | 0.528846 |
| 6 | 0.882639 | 0.544601 |
| 7 | 0.907639 | 0.488038 |
| 8 | 0.924306 | 0.489270 |
| 9 | 0.943750 | 0.467890 |
| 10 | 0.956944 | 0.440367 |

The Decision Tree achieved its highest validation F1-score of **0.5446 at max_depth=6**.

#### 4.5 Overfitting Observation

As the maximum depth increases, training accuracy increases, reaching 0.9569 at depth 10. However, validation F1-score decreases after depth 6, indicating that deeper trees start overfitting the training data.

The unrestricted Decision Tree and Random Forest both achieved 1.0000 training accuracy, but their validation F1-scores were lower. This shows that high training accuracy does not always mean better performance on unseen data.

### 5. Hyperparameter Tuning with Cross-Validation

I used `GridSearchCV` with `StratifiedKFold` cross-validation to find the best hyperparameters for Logistic Regression and Random Forest.

I configured 5-fold stratified cross-validation with shuffling and `random_state=42`. I used F1-score as the evaluation metric because identifying churn customers is important for this problem.

**Logistic Regression**

I tested the following C values:

`[0.01, 0.1, 1, 10, 100]`

This resulted in 5 parameter combinations and 25 cross-validation fits.

**Random Forest**

I tested the following parameters:

- `n_estimators`: [50, 100, 150]
- `max_depth`: [3, 4, 5, 6, 8]
- `max_features`: [3, 4, 5]

This resulted in 45 parameter combinations and 225 cross-validation fits.

**Cross-Validation Results**

| Model | Best Parameters | Mean CV F1 | Standard Deviation |
|---|---|---:|---:|
| Logistic Regression | C = 100 | 0.507 | 0.035 |
| Random Forest | max_depth = 8, max_features = 5, n_estimators = 100 | 0.434 | 0.060 |

**Consistency Across Folds**

Logistic Regression is more consistent across folds because its standard deviation (0.035) is lower than Random Forest's (0.060).

A lower standard deviation means the model's performance varies less across different folds. This matters because a more consistent model is more stable and less dependent on a particular training subset.

I used only the training data for hyperparameter tuning. Validation and test datasets were not used during cross-validation.


### 6. Threshold Selection Based on Business Cost

I tested classification thresholds from 0.10 to 0.90 with an interval of 0.05 using the validation dataset.

I calculated business cost using the following formula:

- Missed churn customer (False Negative): ₹1,200
- Unnecessary retention offer (False Positive): ₹300

**Logistic Regression – Validation Results**

| Threshold | Business Cost (₹) |
|---:|---:|
| 0.10 | 65,400 |
| 0.15 | 61,200 |
| 0.20 | 56,400 |
| 0.25 | 60,600 |
| 0.30 | 61,500 |
| 0.35 | 62,400 |
| 0.40 | 63,900 |
| 0.45 | 66,600 |
| 0.50 | 72,300 |
| 0.55 | 75,300 |
| 0.60 | 79,500 |
| 0.65 | 80,400 |
| 0.70 | 85,800 |
| 0.75 | 88,500 |
| 0.80 | 91,800 |
| 0.85 | 98,400 |
| 0.90 | 1,09,200 |

Best threshold: **0.20**

Minimum validation cost: **₹56,400**

**Random Forest – Validation Results**

| Threshold | Business Cost (₹) |
|---:|---:|
| 0.10 | 76,800 |
| 0.15 | 63,600 |
| 0.20 | 55,800 |
| 0.25 | 54,300 |
| 0.30 | 53,100 |
| 0.35 | 58,800 |
| 0.40 | 58,200 |
| 0.45 | 66,000 |
| 0.50 | 75,600 |
| 0.55 | 89,700 |
| 0.60 | 1,00,500 |
| 0.65 | 1,07,100 |
| 0.70 | 1,09,200 |
| 0.75 | 1,18,800 |
| 0.80 | 1,22,400 |
| 0.85 | 1,22,400 |
| 0.90 | 1,23,600 |

Best threshold: **0.30**

Minimum validation cost: **₹53,100**

**Model Selection**

| Model | Best Threshold | Minimum Validation Cost |
|---|---:|---:|
| Logistic Regression | 0.20 | ₹56,400 |
| Random Forest | 0.30 | ₹53,100 |

Random Forest achieved the lowest validation business cost of ₹53,100. Therefore, I selected Random Forest as the final model based on validation cost.

### 6B. Final Evaluation on the Test Set

After selecting Random Forest based on the lowest validation business cost, I evaluated the selected model on the test dataset using a threshold of 0.30.

**Final Test Results**

| Model | Threshold | TN | FP | FN | TP | Precision | Recall | F1-score | Business Cost (₹) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.30 | 310 | 67 | 29 | 74 | 0.5248 | 0.7184 | 0.6066 | 54,900 |

**Business Cost Baselines**

| Strategy | Business Cost |
|---|---:|
| No Action | ₹1,23,600 |
| Offer Everybody | ₹1,13,100 |
| Selected Random Forest | ₹54,900 |

**Business Justification**

Random Forest was selected because it achieved the lowest validation business cost of ₹53,100. On the test dataset, it achieved a business cost of ₹54,900, recall of 0.7184 and F1-score of 0.6066.

The selected model passed all three required test performance conditions: business cost below ₹74,160, recall above 0.55 and F1-score above 0.50.

The test dataset was used only for final evaluation and was not used for model selection or threshold selection.

### 7. Model Explainability, Saving and Scoring

#### 7.1 Top 5 Random Forest Features

I extracted feature importance scores from the selected Random Forest model to identify the features that contribute most to churn prediction.

| Feature | Importance |
|---|---:|
| support_calls_90d | 0.196122 |
| recency_days | 0.090646 |
| tenure_months | 0.081846 |
| n_success_6m | 0.078591 |
| hd_hours_per_week | 0.066802 |

The number of support calls has the highest feature importance, indicating that customer support activity plays an important role in predicting churn.

#### 7.2 Logistic Regression Coefficients

I examined Logistic Regression coefficients to understand how different features influence churn predictions.

| Feature | Coefficient | Direction | Business Reading |
|---|---:|---|---|
| auto_renew_Yes | -1.323716 | Negative | Customers with auto-renew enabled have a lower predicted tendency to churn. |
| support_calls_90d | +1.074682 | Positive | More support calls are associated with a higher predicted tendency to churn. |
| city_Kolkata | -0.567716 | Negative | Customers in Kolkata have a lower predicted tendency to churn compared with the reference city category. |
| payment_mode_NetBanking | -0.527773 | Negative | Customers using NetBanking have a lower predicted tendency to churn compared with the reference payment category. |
| tenure_months | -0.511159 | Negative | Customers with longer tenure have a lower predicted tendency to churn. |

Positive coefficients increase the predicted tendency to churn, while negative coefficients decrease it.

#### 7.3 Save and Reload the Model

I saved the selected Random Forest pipeline using Joblib.

- Model: Random Forest
- Selected threshold: 0.30
- Saved file: `outputs/churn_model.joblib`

I reloaded the saved model and compared its predictions and probabilities with the original model.

**Reload Verification Results**

| Check | Result |
|---|---|
| Predictions Match | True |
| Probabilities Match | True |

Both predictions and probabilities matched after reloading, confirming that the saved model works correctly.

#### 7.4 Generate Test Scores

I generated the final test predictions and saved them as `outputs/test_scores.csv`.

The CSV contains the following columns:

| Column | Description |
|---|---|
| subscriber_id | Unique subscriber identifier |
| churn_probability | Predicted probability of churn |
| churned | Final churn prediction (0 or 1) |

- Total rows: **480**
- Total columns: **3**
- File location: `outputs/test_scores.csv`

The model was successfully saved, reloaded and verified. The test scores CSV was also generated with all 480 test records.