
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score



# 1. PROJECT PATHS


ROOT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = ROOT_DIR / "data" / "clean" / "subscribers.csv"
OUTPUT_DIR = ROOT_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# 2. LOAD CLEANED SUBSCRIBER DATA

subscribers = pd.read_csv(INPUT_FILE)

print("\nSUBSCRIBER DATA")
print("------------------------------")
print("Dataset shape:", subscribers.shape)
print("Unique subscribers:", subscribers["subscriber_id"].nunique())


# 3. SELECT REQUIRED FEATURES


features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = subscribers[features].copy()

# Ensure selected features are numeric
X = X.apply(pd.to_numeric, errors="coerce")

# Check missing values
assert X.notna().all().all(), (
    "Missing or invalid values found in clustering features."
)

# Check infinite values
assert X.map(lambda value: abs(value) != float("inf")).all().all(), (
    "Infinite values found in clustering features."
)

# Check subscriber count
assert len(subscribers) == 2400, (
    f"Expected 2400 subscribers, found {len(subscribers)}."
)

assert subscribers["subscriber_id"].is_unique, (
    "Duplicate subscriber IDs found."
)

print("\nSELECTED FEATURES")
print("----------------------")
print(X.describe().round(2))


# 4. STANDARD SCALING

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nSTANDARD SCALING")
print("------------------------------")
print("Scaled data shape:", X_scaled.shape)
print("Scaled feature means:", X_scaled.mean(axis=0).round(4))
print("Scaled feature standard deviations:",
      X_scaled.std(axis=0).round(4))


# 5. K-MEANS FOR K = 2 TO 8

results = []

for k in range(2, 9):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    cluster_labels = model.fit_predict(X_scaled)

    inertia = model.inertia_

    silhouette = silhouette_score(
        X_scaled,
        cluster_labels
    )

    results.append({
        "k": k,
        "inertia": inertia,
        "silhouette_score": silhouette
    })

    print(
        f"K={k} | "
        f"Inertia={inertia:.1f} | "
        f"Silhouette={silhouette:.3f}"
    )


# 6. SAVE CLUSTERING METRICS

metrics_df = pd.DataFrame(results)

metrics_file = OUTPUT_DIR / "kmeans_metrics.csv"

metrics_df.to_csv(metrics_file, index=False)

print("\nCLUSTERING METRICS")
print("------------------------------")
print(metrics_df.round(3).to_string(index=False))


# 7. COMPARE K = 3, 4 AND 5

candidates = metrics_df[
    metrics_df["k"].isin([3, 4, 5])
].copy()

print("\nK CANDIDATE COMPARISON")
print("------------------------------")
print(candidates.round(3).to_string(index=False))

best_silhouette = candidates.loc[
    candidates["silhouette_score"].idxmax()
]

print(
    f"\nHighest silhouette among K=3,4,5: "
    f"K={int(best_silhouette['k'])}"
)


# 8. ELBOW AND SILHOUETTE PLOTS

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Elbow plot
axes[0].plot(
    metrics_df["k"],
    metrics_df["inertia"],
    marker="o"
)

axes[0].set_title("K-Means Elbow Method")
axes[0].set_xlabel("Number of Clusters (K)")
axes[0].set_ylabel("Inertia")
axes[0].set_xticks(range(2, 9))
axes[0].grid(True)

# Silhouette plot
axes[1].plot(
    metrics_df["k"],
    metrics_df["silhouette_score"],
    marker="o"
)

axes[1].set_title("Silhouette Score Comparison")
axes[1].set_xlabel("Number of Clusters (K)")
axes[1].set_ylabel("Silhouette Score")
axes[1].set_xticks(range(2, 9))
axes[1].grid(True)

plt.tight_layout()

plot_file = OUTPUT_DIR / "kmeans_evaluation.png"

plt.savefig(plot_file, dpi=300, bbox_inches="tight")

plt.close()

print("\nOUTPUT FILES")
print("------------------------------")
print("Metrics:", metrics_file)
print("Evaluation graph:", plot_file)

