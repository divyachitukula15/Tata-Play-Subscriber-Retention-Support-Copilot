
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "clean"
OUTPUT_DIR = BASE_DIR / "outputs"

SUBSCRIBERS_FILE = DATA_DIR / "subscribers.csv"
TEST_SCORES_FILE = OUTPUT_DIR / "test_scores.csv"
CHURN_MODEL_FILE = OUTPUT_DIR / "churn_model.joblib"

OUTPUT_FILE = OUTPUT_DIR / "retention_priority.csv"

RANDOM_STATE = 42


# 1. Load existing Part B outputs and subscriber data


subscribers = pd.read_csv(SUBSCRIBERS_FILE)
test_scores = pd.read_csv(TEST_SCORES_FILE)
churn_artifact = joblib.load(CHURN_MODEL_FILE)

assert len(test_scores) == 480
assert test_scores["subscriber_id"].is_unique
assert test_scores["churn_probability"].between(0, 1).all()

assert "model" in churn_artifact
assert "threshold" in churn_artifact

print("Part B selected model:", churn_artifact["model_name"])
print("Part B threshold:", churn_artifact["threshold"])
print("Test subscribers:", len(test_scores))


# 2. Prepare the recharge prediction dataset


features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]

target = "next_cycle_recharge_inr"

required_columns = features + [target]

regression_data = subscribers[required_columns].copy()

for column in required_columns:
    regression_data[column] = pd.to_numeric(
        regression_data[column],
        errors="coerce"
    )

regression_data = regression_data.dropna(
    subset=required_columns
)

assert len(regression_data) == 1886
assert np.isfinite(regression_data.to_numpy()).all()


# 3. Train the final Ridge recharge model


X_train = regression_data[features]
y_train = regression_data[target]

recharge_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge(alpha=10.0))
])

recharge_model.fit(X_train, y_train)

print("\nRECHARGE MODEL")
print("Training rows:", len(X_train))
print("Model: Ridge Regression")
print("Alpha: 10.0")


# 4. Get the 480 Part B test subscribers


test_data = test_scores.merge(
    subscribers,
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

assert len(test_data) == 480
assert test_data["churned"].notna().all() if "churned" in test_data.columns else test_data["churned_y"].notna().all()

X_test = test_data[features].apply(
    pd.to_numeric,
    errors="coerce"
)

assert X_test.notna().all().all()
assert np.isfinite(X_test.to_numpy()).all()


# 5. Predict next-cycle recharge


predicted_recharge = recharge_model.predict(X_test)

test_data["predicted_next_recharge_inr"] = (
    predicted_recharge
)


# 6. Calculate revenue at risk


test_data["revenue_at_risk_inr"] = (
    test_data["churn_probability"]
    * test_data["predicted_next_recharge_inr"]
)

# Keep actual churn label for evaluation only.
churn_column = (
    "churned" if "churned" in test_data.columns else "churned_y"
)
test_data["actual_churned"] = test_data[churn_column].astype(int)

# 7. Generate business reasons


test_data["business_reason"] = test_data.apply(
    lambda row: (
        f"High churn probability of "
        f"{row['churn_probability']:.1%} puts an estimated "
        f"INR {row['predicted_next_recharge_inr']:.2f} "
        f"of next-cycle recharge at risk."
    ),
    axis=1
)


# 8. Rank subscribers and select top 15


priority = (
    test_data
    .sort_values(
        by="revenue_at_risk_inr",
        ascending=False
    )
    .head(15)
    .copy()
)

priority.insert(
    0,
    "priority_rank",
    range(1, len(priority) + 1)
)

output_columns = [
    "priority_rank",
    "subscriber_id",
    "churn_probability",
    "predicted_next_recharge_inr",
    "revenue_at_risk_inr",
    "actual_churned",
    "business_reason",
]

priority = priority[output_columns]


# 9. Save and validate output


priority.to_csv(OUTPUT_FILE, index=False)

actual_churners = int(priority["actual_churned"].sum())

print("\nTOP 15 RETENTION PRIORITIES")
print(priority.to_string(index=False))

print("\nREVENUE AT RISK SUMMARY")
print("Subscribers ranked:", len(test_data))
print("Top priority subscribers:", len(priority))
print("Actual churners in top 15:", actual_churners)
print(
    "Total revenue at risk (INR):",
    round(priority["revenue_at_risk_inr"].sum(), 2)
)

print("\nVALIDATION")
assert len(priority) == 15
assert priority["subscriber_id"].is_unique
assert priority["revenue_at_risk_inr"].is_monotonic_decreasing
assert priority["business_reason"].notna().all()

if actual_churners >= 9:
    print("PASS: At least 9 of the top 15 are actual churners.")
else:
    print(
        "CHECK: Only",
        actual_churners,
        "of the top 15 are actual churners; rubric target is 9."
    )

print("\nSaved:", OUTPUT_FILE)
