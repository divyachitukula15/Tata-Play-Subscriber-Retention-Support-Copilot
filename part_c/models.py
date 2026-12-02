
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error

ROOT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = ROOT_DIR / "data" / "clean" / "subscribers.csv"
OUTPUT_DIR = ROOT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TARGET = "next_cycle_recharge_inr"

FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]

# --------------------------------------------------
# 1. Load and prepare data
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

data = df[FEATURES + [TARGET]].copy()

for column in FEATURES + [TARGET]:
    data[column] = pd.to_numeric(data[column], errors="coerce")

data = data.dropna(subset=FEATURES + [TARGET])

assert len(data) == 1886, f"Expected 1886 rows, found {len(data)}"
assert np.isfinite(data.to_numpy()).all()

X = data[FEATURES]
y = data[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE
)

assert len(X_train) == 1508
assert len(X_test) == 378

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

# --------------------------------------------------
# 2. Correlation analysis
# --------------------------------------------------

CORRELATION_FEATURES = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]

correlation_matrix = data[CORRELATION_FEATURES].corr()

print("\nCORRELATION MATRIX")
print(correlation_matrix.round(3).to_string())

pairs = []

for i in range(len(CORRELATION_FEATURES)):
    for j in range(i + 1, len(CORRELATION_FEATURES)):
        first = CORRELATION_FEATURES[i]
        second = CORRELATION_FEATURES[j]
        value = correlation_matrix.loc[first, second]

        pairs.append({
            "feature_1": first,
            "feature_2": second,
            "correlation": round(value, 3),
            "highly_correlated": abs(value) > 0.9
        })

correlation_df = pd.DataFrame(pairs)

correlation_df.to_csv(
    OUTPUT_DIR / "correlation_analysis.csv",
    index=False
)

print("\nHIGHLY CORRELATED PAIRS (|correlation| > 0.9)")
print(
    correlation_df[correlation_df["highly_correlated"]]
    .to_string(index=False)
)

# --------------------------------------------------
# 3. Compare Linear, Ridge and Lasso
# --------------------------------------------------

models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=10.0),
    "Lasso": Lasso(alpha=1.0, max_iter=100000)
}

results = []
coefficient_results = {}

for model_name, estimator in models.items():

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", estimator)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    results.append({
        "model": model_name,
        "alpha": getattr(estimator, "alpha", "Not applicable"),
        "test_r2": round(r2_score(y_test, predictions), 4),
        "test_mae": round(mean_absolute_error(y_test, predictions), 2)
    })

    coefficient_results[model_name] = (
        pipeline.named_steps["model"].coef_
    )

results_df = pd.DataFrame(results)
results_df.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

coefficient_rows = []

for model_name, coefficients in coefficient_results.items():
    for feature, coefficient in zip(FEATURES, coefficients):
        coefficient_rows.append({
            "model": model_name,
            "feature": feature,
            "coefficient": coefficient
        })

coefficients_df = pd.DataFrame(coefficient_rows)

coefficients_df.to_csv(
    OUTPUT_DIR / "model_coefficients.csv",
    index=False
)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

print("\nMODEL COEFFICIENTS")
print(coefficients_df.round(4).to_string(index=False))

# --------------------------------------------------
# 4. Lasso feature selection
# --------------------------------------------------

lasso_df = coefficients_df[
    coefficients_df["model"] == "Lasso"
].copy()

# Treat tiny floating-point coefficients as zero.
lasso_df["is_zero"] = np.isclose(
    lasso_df["coefficient"],
    0,
    atol=1e-6
)

print("\nLASSO FEATURE SELECTION")
print(lasso_df.to_string(index=False))

print(
    "\nFeatures removed by Lasso:",
    lasso_df.loc[lasso_df["is_zero"], "feature"].tolist()
)

# --------------------------------------------------
# 5. Stability test: five 80% subsamples
# --------------------------------------------------

rng = np.random.default_rng(RANDOM_STATE)

sample_size = int(len(X_train) * 0.80)

linear_coefficients = []
ridge_coefficients = []

hours_index = FEATURES.index("hours_watched_per_week")

for run in range(5):

    sample_indices = rng.choice(
        len(X_train),
        size=sample_size,
        replace=False
    )

    X_sample = X_train.iloc[sample_indices]
    y_sample = y_train.iloc[sample_indices]

    linear_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    ridge_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=10.0))
    ])

    linear_pipeline.fit(X_sample, y_sample)
    ridge_pipeline.fit(X_sample, y_sample)

    linear_coefficients.append(
        linear_pipeline.named_steps["model"].coef_[hours_index]
    )

    ridge_coefficients.append(
        ridge_pipeline.named_steps["model"].coef_[hours_index]
    )

stability_df = pd.DataFrame({
    "run": range(1, 6),
    "linear_hours_coefficient": linear_coefficients,
    "ridge_hours_coefficient": ridge_coefficients
})

linear_sd = np.std(linear_coefficients, ddof=0)
ridge_sd = np.std(ridge_coefficients, ddof=0)

stability_df.to_csv(
    OUTPUT_DIR / "stability_results.csv",
    index=False
)

print("\nSTABILITY TEST")
print(stability_df.round(4).to_string(index=False))

print("\nPOPULATION STANDARD DEVIATION (ddof=0)")
print("Linear Regression:", round(linear_sd, 4))
print("Ridge:", round(ridge_sd, 4))

print("\nC3 OUTPUT FILES CREATED")
print("correlation_analysis.csv")
print("model_comparison.csv")
print("model_coefficients.csv")
print("stability_results.csv")
