
import pandas as pd
from sklearn.model_selection import train_test_split

import numpy as np
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.base import clone

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

import os
import joblib
#-------------------------------TASK-2------------------------------------


# Load cleaned datasets
subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")

# column as list
print('SUBSCRIBERS:', subscribers.columns.tolist()); 
print('RECHARGES:', recharges.columns.tolist())


# Convert recharge_date to datetime
recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"])

# Define observation period
cutoff_date = pd.Timestamp("2026-03-31")
start_date = pd.Timestamp("2025-10-01")

# Consider only the last 6 months of recharge data
last_6_months = recharges[
    (recharges["recharge_date"] >= start_date) &
    (recharges["recharge_date"] <= cutoff_date)
].copy()

# Create recharge features
recharge_features = (
    last_6_months
    .groupby("subscriber_id")
    .agg(
        n_success_6m=("status", lambda x: (x == "success").sum()),
        n_failed_6m=("status", lambda x: (x == "failed").sum())
    )
    .reset_index()
)
print("Created recharge features:")
for feature in recharge_features:
    print("-", feature)




# Find each subscriber's latest successful recharge date
last_success = (
    last_6_months[last_6_months["status"] == "success"]
    .groupby("subscriber_id")["recharge_date"]
    .max()
    .reset_index(name="last_success_date")
)

# Calculate recency in days
last_success["recency_days"] = (
    cutoff_date - last_success["last_success_date"]
).dt.days

# Merge recharge features with subscriber data
modeling_table = subscribers.merge(
    recharge_features,
    on="subscriber_id",
    how="left"
)

modeling_table = modeling_table.merge(
    last_success[["subscriber_id", "recency_days"]],
    on="subscriber_id",
    how="left"
)

# Subscribers without recharge attempts get zero counts
modeling_table[["n_success_6m", "n_failed_6m"]] = (
    modeling_table[["n_success_6m", "n_failed_6m"]].fillna(0)
)
print(
    "\nMissing recency_days:",
    modeling_table["recency_days"].isna().sum()
)
# Select permitted modelling columns
feature_columns = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

X = modeling_table[feature_columns]
y = modeling_table["churned"]

# Keep subscriber IDs separately
subscriber_ids = modeling_table["subscriber_id"]

# Split 20% test data first
X_train_val, X_test, y_train_val, y_test, id_train_val, id_test = (
    train_test_split(
        X,
        y,
        subscriber_ids,
        test_size=0.20,
        random_state=42,
        stratify=y
    )
)

# Split remaining data into 75% training and 25% validation
X_train, X_val, y_train, y_val, id_train, id_val = (
    train_test_split(
        X_train_val,
        y_train_val,
        id_train_val,
        test_size=0.25,
        random_state=42,
        stratify=y_train_val
    )
)

# Display split information
print("\nMODELLING TABLE")
print("Shape:", modeling_table.shape)
print("Features:", len(feature_columns))

print("\nDATA SPLIT")
print("Training:", X_train.shape[0])
print("Validation:", X_val.shape[0])
print("Testing:", X_test.shape[0])

print("\nCHURN COUNTS")
print("Training:", y_train.value_counts().sort_index().to_dict())
print("Validation:", y_val.value_counts().sort_index().to_dict())
print("Testing:", y_test.value_counts().sort_index().to_dict())

# Verify expected split sizes
assert len(X_train) == 1440
assert len(X_val) == 480
assert len(X_test) == 480

# Verify there is no overlap between the three datasets
assert set(id_train).isdisjoint(set(id_val))
assert set(id_train).isdisjoint(set(id_test))
assert set(id_val).isdisjoint(set(id_test))

print("\nAll split checks passed!")

#-------------------------------TASK-2b------------------------------------


# Define numeric and categorical columns
'''
numeric_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]
'''
numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()


# 1. Define leakage and clean features

clean_numeric_features = numeric_features
clean_categorical_features = categorical_features

leaky_numeric_features = numeric_features + ["next_cycle_recharge_inr"]
leaky_categorical_features = categorical_features + ["closure_request_logged"]

# 2. Create clean and leaky datasets

X_clean = modeling_table[clean_numeric_features + clean_categorical_features]

X_leaky = modeling_table[leaky_numeric_features + leaky_categorical_features]

# 3. Use the same train and validation indexes

X_clean_train = X_clean.loc[X_train.index]
X_clean_val = X_clean.loc[X_val.index]

X_leaky_train = X_leaky.loc[X_train.index]
X_leaky_val = X_leaky.loc[X_val.index]

# 4. Create preprocessing pipelines


def create_preprocessor(numeric_cols, categorical_cols):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("num", numeric_pipeline, numeric_cols),
        ("cat", categorical_pipeline, categorical_cols)
    ])
    

# 5. Create clean and leaky Random Forest models

clean_model = Pipeline([
    ("preprocessor", create_preprocessor(
        clean_numeric_features,
        clean_categorical_features
    )),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

leaky_model = Pipeline([
    ("preprocessor", create_preprocessor(
        leaky_numeric_features,
        leaky_categorical_features
    )),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

# 6. Train both models

clean_model.fit(X_clean_train, y_train)
leaky_model.fit(X_leaky_train, y_train)

# 7. Generate validation predictions

clean_pred = clean_model.predict(X_clean_val)
leaky_pred = leaky_model.predict(X_leaky_val)

# 8. Compare results

print("\nLEAKAGE EXPERIMENT")

print("\nClean Model")
print("Validation Accuracy:", accuracy_score(y_val, clean_pred))
print("Validation F1:", f1_score(y_val, clean_pred))

print("\nLeaky Model")
print("Validation Accuracy:", accuracy_score(y_val, leaky_pred))
print("Validation F1:", f1_score(y_val, leaky_pred))


#-------------------------------TASK-3------------------------------------


preprocessor= create_preprocessor(
        numeric_features,
        categorical_features
    )

#  Fit only on training data

X_train_processed = preprocessor.fit_transform(X_train)

#  Transform validation and test data

X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

#  Check output dimensions

print("\nPREPROCESSING RESULTS")
print("Training:", X_train_processed.shape)
print("Validation:", X_val_processed.shape)
print("Testing:", X_test_processed.shape)

#  Check transformed feature names

feature_names = preprocessor.get_feature_names_out()
print("Total output columns:", len(feature_names))

#  Check missing values after preprocessing

def count_missing(data):
    if sparse.issparse(data):
        return np.isnan(data.data).sum()
    return np.isnan(data).sum()

print("Training missing values:", count_missing(X_train_processed))
print("Validation missing values:", count_missing(X_val_processed))
print("Testing missing values:", count_missing(X_test_processed))

#  Check preprocessing reference values

numeric_imputer = preprocessor.named_transformers_["num"].named_steps["imputer"]
scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]

print("Age median:", numeric_imputer.statistics_[numeric_features.index("age")])
print("Training tenure mean:", scaler.mean_[numeric_features.index("tenure_months")])
print("Full data tenure mean:", X["tenure_months"].mean())

#  Verify preprocessing

assert X_train_processed.shape[1] == 31
assert count_missing(X_train_processed) == 0
assert count_missing(X_val_processed) == 0
assert count_missing(X_test_processed) == 0

print("\nPreprocessing checks passed!")

#-------------------------------TASK-4------------------------------------


# 1. MAJORITY CLASS BASELINE

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)

baseline_pred = baseline.predict(X_val)

print("\nMAJORITY CLASS BASELINE")
print("Validation Accuracy:", accuracy_score(y_val, baseline_pred))
print("Validation F1:", f1_score(y_val, baseline_pred))


# 2. LOGISTIC REGRESSION

logistic_model = Pipeline([
    ("preprocessor", create_preprocessor(
        numeric_features,
        categorical_features
    )),
    ("model", LogisticRegression(max_iter=1000))
])

logistic_model.fit(X_train, y_train)

logistic_pred = logistic_model.predict(X_val)

print("\nLOGISTIC REGRESSION")
print("Validation Accuracy:", accuracy_score(y_val, logistic_pred))
print("Validation Precision:", precision_score(y_val, logistic_pred))
print("Validation Recall:", recall_score(y_val, logistic_pred))
print("Validation F1:", f1_score(y_val, logistic_pred))


# 3. DECISION TREE

decision_tree = Pipeline([
    ("preprocessor", create_preprocessor(
        numeric_features,
        categorical_features
    )),
    ("model", DecisionTreeClassifier(random_state=42))
])

decision_tree.fit(X_train, y_train)

dt_train_pred = decision_tree.predict(X_train)
dt_val_pred = decision_tree.predict(X_val)

print("\nDECISION TREE")
print("Training Accuracy:", accuracy_score(y_train, dt_train_pred))
print("Validation F1:", f1_score(y_val, dt_val_pred))


# 4. RANDOM FOREST

random_forest = Pipeline([
    ("preprocessor", create_preprocessor(
        numeric_features,
        categorical_features
    )),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

random_forest.fit(X_train, y_train)

rf_train_pred = random_forest.predict(X_train)
rf_val_pred = random_forest.predict(X_val)

print("\nRANDOM FOREST")
print("Training Accuracy:", accuracy_score(y_train, rf_train_pred))
print("Validation F1:", f1_score(y_val, rf_val_pred))


# 5. DECISION TREE DEPTH EXPERIMENT

depth_results = []

for depth in range(1, 11):

    depth_model = Pipeline([
        ("preprocessor", create_preprocessor(
            numeric_features,
            categorical_features
        )),
        ("model", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    depth_model.fit(X_train, y_train)

    train_pred = depth_model.predict(X_train)
    val_pred = depth_model.predict(X_val)

    depth_results.append({
        "max_depth": depth,
        "training_accuracy": accuracy_score(y_train, train_pred),
        "validation_f1": f1_score(y_val, val_pred)
    })


depth_results_df = pd.DataFrame(depth_results)

print("\nDECISION TREE DEPTH EXPERIMENT")
print(depth_results_df.to_string(index=False))


#-------------------------------TASK-5------------------------------------


# 5-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# LOGISTIC REGRESSION GRID SEARCH


lr_pipeline = Pipeline([
    ("preprocessor", create_preprocessor(
        numeric_features,
        categorical_features
    )),
    ("model", LogisticRegression(max_iter=1000))
])

lr_param_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100]
}

lr_grid = GridSearchCV(
    estimator=lr_pipeline,
    param_grid=lr_param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

lr_grid.fit(X_train, y_train)

print("\nLOGISTIC REGRESSION GRID SEARCH")
print("Combinations:", len(lr_grid.cv_results_["params"]))
print("Best Parameters:", lr_grid.best_params_)
print("Best Mean CV F1:", lr_grid.best_score_)
print(
    "CV F1 Standard Deviation:",
    lr_grid.cv_results_["std_test_score"][lr_grid.best_index_]
)



# RANDOM FOREST GRID SEARCH


rf_pipeline = Pipeline([
    ("preprocessor", create_preprocessor(
        numeric_features,
        categorical_features
    )),
    ("model", RandomForestClassifier(random_state=42))
])

rf_param_grid = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__max_features": [3, 4, 5]
}

rf_grid = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=rf_param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

rf_grid.fit(X_train, y_train)

print("\nRANDOM FOREST GRID SEARCH")
print("Combinations:", len(rf_grid.cv_results_["params"]))
print("Total CV Fits:", len(rf_grid.cv_results_["params"]) * 5)
print("Best Parameters:", rf_grid.best_params_)
print("Best Mean CV F1:", rf_grid.best_score_)
print(
    "CV F1 Standard Deviation:",
    rf_grid.cv_results_["std_test_score"][rf_grid.best_index_]
)

#-------------------------------TASK-6------------------------------------

thresholds = np.arange(0.10, 0.901, 0.05)

def calculate_business_cost(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    cost = (1200 * fn) + (300 * fp)

    return cost, tn, fp, fn, tp


# Tuned models from Task 5
models = {
    "Logistic Regression": lr_grid.best_estimator_,
    "Random Forest": rf_grid.best_estimator_
}

validation_results = {}
threshold_curves = {}

print("\nTASK 6: VALIDATION THRESHOLD SEARCH")


# Find the cheapest threshold using validation


for model_name, model in models.items():

    val_probabilities = model.predict_proba(X_val)[:, 1]

    threshold_results = []

    for threshold in thresholds:

        val_predictions = (
            val_probabilities >= threshold
        ).astype(int)

        cost, tn, fp, fn, tp = calculate_business_cost(
            y_val, val_predictions
        )

        threshold_results.append({
            "threshold": round(float(threshold), 2),
            "cost": cost,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp
        })

    threshold_df = pd.DataFrame(threshold_results)

    # Select the threshold with minimum business cost
    best_row = threshold_df.loc[
        threshold_df["cost"].idxmin()
    ]

    validation_results[model_name] = {
        "model": model,
        "threshold": float(best_row["threshold"]),
        "validation_cost": int(best_row["cost"])
    }

    threshold_curves[model_name] = threshold_df

    print(f"\n{model_name}")
    print(threshold_df.to_string(index=False))
    print("Best Validation Threshold:", best_row["threshold"])
    print("Minimum Validation Cost: INR", int(best_row["cost"]))



# Select model using validation cost only


selected_model_name = min(
    validation_results,
    key=lambda name: validation_results[name]["validation_cost"]
)

print("\nMODEL SELECTED USING VALIDATION COST")
print("Selected Model:", selected_model_name)
print(
    "Validation Cost: INR",
    validation_results[selected_model_name]["validation_cost"]
)


#-------------------------------TASK-6b------------------------------------


print("\nTASK 6B: FINAL TEST SET EVALUATION")

# Get selected model using validation cost
selected_result = validation_results[selected_model_name]

selected_model = selected_result["model"]
selected_threshold = selected_result["threshold"]

# Predict test probabilities only once
test_probabilities = selected_model.predict_proba(X_test)[:, 1]

test_predictions = (test_probabilities >= selected_threshold).astype(int)

# Calculate confusion matrix and business cost
cost, tn, fp, fn, tp = calculate_business_cost(y_test, test_predictions)

precision = precision_score(y_test, test_predictions, zero_division=0)

recall = recall_score(y_test, test_predictions, zero_division=0)

f1 = f1_score(y_test, test_predictions, zero_division=0)

# Final selected model results
test_results_df = pd.DataFrame([{
    "Model": selected_model_name,
    "Threshold": selected_threshold,
    "TN": tn,
    "FP": fp,
    "FN": fn,
    "TP": tp,
    "Precision": precision,
    "Recall": recall,
    "F1": f1,
    "Cost_INR": cost
}])

print("\nFINAL SELECTED MODEL TEST RESULTS")
print(test_results_df.to_string(index=False))

# Business cost baselines
total_churners = int((y_test == 1).sum())
total_non_churners = int((y_test == 0).sum())

no_action_cost = 1200 * total_churners
offer_everybody_cost = 300 * total_non_churners

print("\nBUSINESS COST BASELINES")
print("No Action Cost: INR", no_action_cost)
print("Offer Everybody Cost: INR", offer_everybody_cost)

# Verify all three test performance requirements
assert cost <= 74160, "Business cost requirement failed"
assert recall >= 0.55, "Recall requirement failed"
assert f1 >= 0.50, "F1 requirement failed"

print("\nALL THREE TEST PERFORMANCE CHECKS PASSED")



#-------------------------------TASK-7------------------------------------

# 7A. TOP 5 RANDOM FOREST FEATURES

best_rf = rf_grid.best_estimator_

rf_preprocessor = best_rf.named_steps["preprocessor"]
rf_model = best_rf.named_steps["model"]

rf_feature_names = rf_preprocessor.get_feature_names_out()
rf_importances = rf_model.feature_importances_

rf_importance_df = pd.DataFrame({
    "Feature": rf_feature_names,
    "Importance": rf_importances
})

rf_importance_df = rf_importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 5 RANDOM FOREST FEATURES")
print(rf_importance_df.head(5).to_string(index=False))



# 7B. LOGISTIC REGRESSION COEFFICIENTS

best_lr = lr_grid.best_estimator_

lr_preprocessor = best_lr.named_steps["preprocessor"]
lr_model = best_lr.named_steps["model"]

lr_feature_names = lr_preprocessor.get_feature_names_out()
lr_coefficients = lr_model.coef_[0]

lr_coef_df = pd.DataFrame({
    "Feature": lr_feature_names,
    "Coefficient": lr_coefficients
})

lr_coef_df["Direction"] = np.where(
    lr_coef_df["Coefficient"] > 0,
    "Positive - Increases churn tendency",
    "Negative - Decreases churn tendency"
)

lr_coef_df["Business Reading"] = np.where(
    lr_coef_df["Coefficient"] > 0,
    "Higher value or presence of this feature increases predicted churn tendency.",
    "Higher value or presence of this feature decreases predicted churn tendency."
)

lr_coef_df["Abs_Coefficient"] = (
    lr_coef_df["Coefficient"].abs()
)

lr_coef_df = lr_coef_df.sort_values(
    by="Abs_Coefficient",
    ascending=False
)

print("\nTOP 5 LOGISTIC REGRESSION COEFFICIENTS")
print(
    lr_coef_df[
        ["Feature", "Coefficient", "Direction", "Business Reading"]
    ].head(5).to_string(index=False)
)



# 7C. SAVE SELECTED MODEL USING JOBLIB

selected_model = validation_results[selected_model_name]["model"]
selected_threshold = validation_results[selected_model_name]["threshold"]

os.makedirs("outputs", exist_ok=True)

model_path = "outputs/churn_model.joblib"

# Save model and selected threshold together
model_artifact = {
    "model": selected_model,
    "threshold": selected_threshold,
    "model_name": selected_model_name
}

joblib.dump(model_artifact, model_path)

print("\nMODEL SAVED")
print("Model:", selected_model_name)
print("Threshold:", selected_threshold)
print("Path:", model_path)



# 7D. RELOAD MODEL AND CHECK PREDICTIONS

loaded_artifact = joblib.load(model_path)

loaded_model = loaded_artifact["model"]
loaded_threshold = loaded_artifact["threshold"]

original_probabilities = selected_model.predict_proba(X_test)[:, 1]
reloaded_probabilities = loaded_model.predict_proba(X_test)[:, 1]

original_predictions = (
    original_probabilities >= selected_threshold
).astype(int)

reloaded_predictions = (
    reloaded_probabilities >= loaded_threshold
).astype(int)

predictions_match = np.array_equal(
    original_predictions,
    reloaded_predictions
)

probabilities_match = np.allclose(
    original_probabilities,
    reloaded_probabilities
)

print("\nMODEL RELOAD VERIFICATION")
print("Predictions Match:", predictions_match)
print("Probabilities Match:", probabilities_match)

assert predictions_match, "Predictions do not match!"
assert probabilities_match, "Probabilities do not match!"



# 7E. GENERATE TEST SCORES CSV

test_subscriber_ids = subscriber_ids.loc[X_test.index]

test_scores = pd.DataFrame({
    "subscriber_id": test_subscriber_ids.values,
    "churn_probability": reloaded_probabilities,
    "churned": reloaded_predictions
})

csv_path = "outputs/test_scores.csv"

test_scores.to_csv(csv_path, index=False)

print("\nTEST SCORES CSV")
print("Rows:", len(test_scores))
print("Columns:", list(test_scores.columns))
print("Saved Path:", csv_path)

assert len(test_scores) == 480
assert test_scores.isna().sum().sum() == 0


