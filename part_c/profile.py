
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# 1. PROJECT PATHS AND CONFIGURATION


BASE_DIR = Path(__file__).resolve().parent

ROOT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = ROOT_DIR / "data" / "clean" / "subscribers.csv"
OUTPUT_DIR = ROOT_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

K = 3
RANDOM_STATE = 42

FEATURES = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]



# 2. LOAD AND VALIDATE DATA


subscribers = pd.read_csv(INPUT_FILE)

assert len(subscribers) == 2400, (
    f"Expected 2400 subscribers, found {len(subscribers)}"
)

assert subscribers["subscriber_id"].is_unique, (
    "Duplicate subscriber IDs found."
)

assert "churned" in subscribers.columns, (
    "Required churned column is missing."
)

X = subscribers[FEATURES].apply(
    pd.to_numeric,
    errors="coerce"
)

assert X.notna().all().all(), (
    "Missing or invalid clustering feature values found."
)

assert np.isfinite(X.to_numpy()).all(), (
    "Infinite feature values found."
)

assert subscribers["churned"].isin([0, 1]).all(), (
    "Churn column must contain only 0 and 1."
)



# 3. SCALE THE THREE FEATURES


scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)



# 4. TRAIN K-MEANS WITH K=3


kmeans = KMeans(
    n_clusters=K,
    random_state=RANDOM_STATE,
    n_init=10
)

cluster_ids = kmeans.fit_predict(X_scaled)

segmented = subscribers.copy()

segmented["cluster_id"] = cluster_ids



# 5. CREATE SEGMENT PROFILES


profile = (
    segmented
    .groupby("cluster_id")
    .agg(
        subscriber_count=("subscriber_id", "count"),
        mean_tenure_months=("tenure_months", "mean"),
        mean_hours_watched_per_week=(
            "hours_watched_per_week", "mean"
        ),
        mean_monthly_recharge_inr=(
            "monthly_recharge_inr", "mean"
        ),
        churn_rate=("churned", "mean")
    )
    .reset_index()
)

# Convert churn rate into percentage
profile["churn_rate"] = profile["churn_rate"] * 100

# Round profile values for reporting
profile = profile.round({
    "mean_tenure_months": 2,
    "mean_hours_watched_per_week": 2,
    "mean_monthly_recharge_inr": 2,
    "churn_rate": 2
})



# 6. IDENTIFY PREMIUM AND AT-RISK SEGMENTS


premium_cluster = int(
    profile.loc[
        profile["mean_monthly_recharge_inr"].idxmax(),
        "cluster_id"
    ]
)

at_risk_cluster = int(
    profile.loc[
        profile["churn_rate"].idxmax(),
        "cluster_id"
    ]
)

# Default label for all segments
profile["segment_name"] = "Core"

# Assign business labels
profile.loc[
    profile["cluster_id"] == premium_cluster,
    "segment_name"
] = "Premium"

profile.loc[
    profile["cluster_id"] == at_risk_cluster,
    "segment_name"
] = "At-Risk"

# Keep separate flags so overlapping business characteristics
# are not lost if the same cluster ranks highest in both metrics.
profile["is_premium"] = (
    profile["cluster_id"] == premium_cluster
)

profile["is_at_risk"] = (
    profile["cluster_id"] == at_risk_cluster
)

# Add labels to every subscriber
label_map = profile.set_index(
    "cluster_id"
)["segment_name"]

premium_map = profile.set_index(
    "cluster_id"
)["is_premium"]

risk_map = profile.set_index(
    "cluster_id"
)["is_at_risk"]

segmented["segment_name"] = (
    segmented["cluster_id"].map(label_map)
)

segmented["is_premium"] = (
    segmented["cluster_id"].map(premium_map)
)

segmented["is_at_risk"] = (
    segmented["cluster_id"].map(risk_map)
)



# 7. DISPLAY SEGMENT PROFILES


print("\nSEGMENT PROFILES")
print("=" * 75)

print(
    profile.to_string(index=False)
)

print("\nBUSINESS SEGMENT IDENTIFICATION")
print("=" * 75)

print(f"Premium cluster: {premium_cluster}")
print(f"At-Risk cluster: {at_risk_cluster}")



# 8. MANUALLY ASSIGN A NEW SUBSCRIBER


new_subscriber = pd.DataFrame([{
    "tenure_months": 4,
    "hours_watched_per_week": 15,
    "monthly_recharge_inr": 520
}])

# Scale using the same fitted scaler
new_subscriber_scaled = scaler.transform(
    new_subscriber[FEATURES]
)

# Manually calculate distance from each centroid
distances = np.linalg.norm(
    kmeans.cluster_centers_ - new_subscriber_scaled,
    axis=1
)

manual_cluster = int(
    np.argmin(distances)
)

# Confirm assignment using predict()
predicted_cluster = int(
    kmeans.predict(new_subscriber_scaled)[0]
)

assert manual_cluster == predicted_cluster, (
    "Manual assignment does not match K-Means predict()."
)

assigned_segment = label_map.loc[predicted_cluster]

print("\nNEW SUBSCRIBER ASSIGNMENT")
print("=" * 75)

print("Tenure:", 4, "months")
print("Weekly viewing hours:", 15)
print("Monthly recharge: ₹520")
print("Distance to each cluster:", distances.round(4))
print("Manual cluster assignment:", manual_cluster)
print("K-Means predict() assignment:", predicted_cluster)
print("Assigned segment:", assigned_segment)

print("\nManual assignment and predict() MATCHED.")



# 9. SAVE SEGMENTED SUBSCRIBERS


OUTPUT_FILE = OUTPUT_DIR / "segments.csv"

assert len(segmented) == 2400
assert segmented["cluster_id"].nunique() == K
assert segmented["segment_name"].notna().all()

segmented.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nOUTPUT VALIDATION")
print("=" * 75)

print("Total subscribers:", len(segmented))
print("Unique subscribers:",
      segmented["subscriber_id"].nunique())

print("\nSegment distribution:")
print(
    segmented["segment_name"].value_counts().to_string()
)

print("\nSaved:", OUTPUT_FILE)
