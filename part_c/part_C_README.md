# Part C – Subscriber Segmentation, Regression Analysis and Revenue at Risk

## Overview

Part C analyzes Tata Play subscribers using K-Means clustering, regression models, and revenue-at-risk prioritization.

The objective is to identify meaningful subscriber segments, understand relationships between viewing features, compare regression models, and prioritize subscribers for retention outreach.

---

# Part C1 – K-Means Subscriber Clustering

## Objective

Apply K-Means clustering to group 2,400 Tata Play subscribers based on subscription tenure, weekly viewing hours, and monthly recharge amount.

## 1. Input Dataset

`data/clean/subscribers.csv`

- Total subscribers: 2,400
- Unique subscribers: 2,400

## 2. Feature Selection

Three numerical features are selected:

| Feature | Description |
|---|---|
| `tenure_months` | Subscription duration in months |
| `hours_watched_per_week` | Average weekly viewing hours |
| `monthly_recharge_inr` | Monthly recharge amount in INR |

Subscriber IDs and churn labels are excluded from clustering.

## 3. Data Validation

- Confirmed 2,400 subscribers.
- Verified subscriber ID uniqueness.
- Converted selected features into numeric values.
- Checked for missing and infinite values.
- No missing values are silently filled.

## 4. Feature Scaling

Applied `StandardScaler` to all three features.

The scaled data has approximately zero mean and unit standard deviation for each feature.

## 5. K-Means Configuration

- Algorithm: K-Means
- Random state: 42
- Initializations: 10
- Evaluated K values from 2 to 8.

## 6. Evaluation Metrics

**Inertia:** Measures the sum of squared distances between observations and their assigned cluster centers. Lower inertia indicates more compact clusters.

**Silhouette Score:** Measures how well observations fit within their assigned clusters compared with other clusters. Higher values generally indicate better-separated clusters.

### Clustering Results

| K | Inertia | Silhouette Score |
|---:|---:|---:|
| 2 | 3728.219 | 0.420 |
| 3 | 2812.958 | 0.346 |
| 4 | 2193.933 | 0.340 |
| 5 | 1781.092 | 0.343 |
| 6 | 1502.476 | 0.344 |
| 7 | 1292.830 | 0.364 |
| 8 | 1191.417 | 0.336 |

## 7. Selection of K

Special attention was given to K=3, K=4, and K=5.

**Elbow method:** Inertia decreases as K increases, but the improvement becomes smaller after K=3.

**Silhouette score:** Among the selected candidates, K=3 has the highest silhouette score of 0.346.

**Business interpretability:** Three clusters provide meaningful business segments that can be profiled as Premium, Core, and At-Risk in Part C2.

Therefore, K=3 was selected.

## 8. Generated Outputs

| File | Purpose |
|---|---|
| `outputs/kmeans_metrics.csv` | Inertia and silhouette scores for K=2 to K=8 |
| `outputs/kmeans_evaluation.png` | Elbow and silhouette evaluation graphs |

---

# Part C2 – Subscriber Segment Profiling and Assignment

## Objective

Profile the three K-Means clusters and identify meaningful business segments.

## 1. Configuration

- Algorithm: K-Means
- Number of clusters: 3
- Random state: 42
- Initializations: 10
- Scaling: StandardScaler

The same three features and scaling approach used in Part C1 are retained.

## 2. Segment Profiling

Each cluster is evaluated using:

- Subscriber count
- Mean tenure
- Mean weekly viewing hours
- Mean monthly recharge
- Churn rate

Churn rate is calculated as:

`Churn Rate = (Churned Subscribers / Total Subscribers) × 100`

### Segment Results

| Segment | Subscribers | Mean Tenure | Mean Viewing Hours | Mean Recharge (INR) | Churn Rate |
|---|---:|---:|---:|---:|---:|
| Premium | 651 | 34.19 | 31.73 | 872.60 | 11.06% |
| Core | 717 | 32.42 | 13.36 | 404.24 | 16.04% |
| At-Risk | 1,032 | 8.15 | 13.40 | 464.75 | 31.69% |

## 3. Business Segment Identification

**Premium:** The cluster with the highest mean monthly recharge is labelled Premium.

**At-Risk:** The cluster with the highest churn rate is labelled At-Risk.

**Core:** The remaining cluster receives the Core label.

Separate boolean indicators preserve Premium and At-Risk characteristics.

## 4. New Subscriber Assignment

A hypothetical subscriber is assigned using:

| Feature | Value |
|---|---:|
| Tenure | 4 months |
| Weekly viewing hours | 15 |
| Monthly recharge | ₹520 |

The subscriber is transformed using the fitted StandardScaler.

Euclidean distances to the cluster centroids are calculated. The nearest centroid determines the manual assignment.

The result is independently verified using:

`kmeans.predict(new_subscriber_scaled)`

### Assignment Result

- Manual cluster assignment: 2
- `predict()` assignment: 2
- Assigned segment: At-Risk

Both assignments matched successfully.

## 5. Output

`outputs/segments.csv`

- 2,400 subscriber rows.
- Original subscriber information preserved.
- `cluster_id` added.
- `segment_name` added.
- `is_premium` added.
- `is_at_risk` added.

---

# Part C3 – Correlation Analysis, Regression Models and Stability

## Objective

Analyze multicollinearity among subscriber features, compare Linear Regression, Ridge and Lasso models, and evaluate coefficient stability.

## 1. Dataset and Split

- Input: `data/clean/subscribers.csv`
- Target: `next_cycle_recharge_inr`
- Training rows: 1,508
- Testing rows: 378
- Random state: 42
- Feature scaling: StandardScaler

## 2. Correlation Analysis

Analyzed correlations among:

- `hours_watched_per_week`
- `hd_hours_per_week`
- `sports_hours_per_week`
- `channels_watched`

Pairs with absolute correlation above 0.9 are considered highly correlated.

### Highly Correlated Pairs

| Feature Pair | Correlation |
|---|---:|
| Hours watched – HD hours | 0.980 |
| Hours watched – Sports hours | 0.949 |
| Hours watched – Channels watched | 0.941 |
| HD hours – Sports hours | 0.929 |
| HD hours – Channels watched | 0.925 |

These strong correlations indicate multicollinearity among viewing-related features.

## 3. Regression Model Comparison

Compared three models:

- Linear Regression
- Ridge Regression (`alpha=10.0`)
- Lasso Regression (`alpha=1.0`)

### Test Results

| Model | Test R² | Test MAE |
|---|---:|---:|
| Linear Regression | 0.9930 | 20.11 |
| Ridge | 0.9932 | 19.88 |
| Lasso | 0.9931 | 19.99 |

All three models achieved similar predictive performance. Ridge achieved the highest test R² and lowest test MAE.

## 4. Lasso Feature Selection

Lasso reduced the following coefficients to zero:

- `tenure_months`
- `hours_watched_per_week`
- `channels_watched`

Lasso uses L1 regularization, which can shrink less influential coefficients to exactly zero.

Because some viewing features are highly correlated, Lasso may retain certain correlated features while removing others.

A zero coefficient means the feature does not contribute directly to predictions in the fitted Lasso model. It does not necessarily mean the feature has no business relevance.

## 5. Coefficient Stability Test

Used five different 80% subsamples of the training dataset.

Compared the `hours_watched_per_week` coefficient from Linear Regression and Ridge Regression.

Population standard deviation (`ddof=0`) was used.

| Model | Coefficient SD |
|---|---:|
| Linear Regression | 1.4518 |
| Ridge | 0.8590 |

Ridge produced a lower coefficient standard deviation, indicating greater coefficient stability across the five sampled training datasets.

## 6. Output Files

- `outputs/correlation_analysis.csv`
- `outputs/model_comparison.csv`
- `outputs/model_coefficients.csv`
- `outputs/stability_results.csv`

---

# Part C4 – Revenue at Risk

## Objective

Identify the 15 subscribers with the highest estimated next-cycle revenue at risk so the retention team can prioritize outreach.

## 1. Methodology

1. Loaded churn probabilities for the 480 Part B test subscribers.
2. Used the selected Part B Random Forest model.
3. Reported the selected classification threshold of 0.30.
4. Trained a Ridge Regression model to estimate next-cycle recharge:
   - Training rows: 1,886
   - Alpha: 10.0
5. Calculated revenue at risk:

   `Revenue at Risk = Churn Probability × Predicted Next Recharge`

6. Ranked all 480 subscribers in descending order of revenue at risk.
7. Selected the top 15 subscribers and included their actual churn status and business reason.

The ranking uses the predicted churn probabilities, not binary churn predictions from the 0.30 threshold.

## 2. Results

| Metric | Result |
|---|---:|
| Subscribers ranked | 480 |
| Top priorities selected | 15 |
| Actual churners in top 15 | 12 |
| Total revenue at risk in top 15 | ₹8,703.89 |

**Validation:** Passed. 12 of the top 15 subscribers were actual churners, exceeding the requirement of at least 9.

## 3. Output

`outputs/retention_priority.csv`

The CSV contains:

- Priority rank
- Subscriber ID
- Churn probability
- Predicted next recharge
- Revenue at risk
- Actual churn status
- Business reason

---

# Part C – Final Conclusion

Part C successfully completed subscriber clustering, segment profiling, regression comparison, coefficient stability analysis, and revenue-at-risk prioritization.

K-Means identified three business segments: Premium, Core, and At-Risk.

Ridge achieved the best test performance among the regression models and demonstrated greater coefficient stability than Linear Regression.

The retention prioritization identified 15 high-priority subscribers, of whom 12 were actual churners.

The required Part C output files were generated and validated.

## Execution

From the project root, run all Part C scripts in sequence:

`python part_c/run_part_c.py`

The runner executes:

1. `part_c/kmeans.py`
2. `part_c/profile.py`
3. `part_c/models.py`
4. `part_c/revenue.py`
