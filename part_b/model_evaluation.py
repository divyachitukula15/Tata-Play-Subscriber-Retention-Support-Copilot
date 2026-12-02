import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
)

def calculate_business_cost(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    cost = (1200 * fn) + (300 * fp)
    return cost, tn, fp, fn, tp

def evaluate_models(data, trained):
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    thresholds = np.arange(0.10, 0.901, 0.05)
    models = {
        "Logistic Regression": trained["lr_grid"].best_estimator_,
        "Random Forest": trained["rf_grid"].best_estimator_
    }

    validation_results = {}
    threshold_curves = {}

    print("\nTASK 6: VALIDATION THRESHOLD SEARCH")
    for model_name, model in models.items():
        val_probabilities = model.predict_proba(X_val)[:, 1]
        threshold_results = []

        for threshold in thresholds:
            val_predictions = (val_probabilities >= threshold).astype(int)
            cost, tn, fp, fn, tp = calculate_business_cost(y_val, val_predictions)
            threshold_results.append({
                "threshold": round(float(threshold), 2),
                "cost": cost, "TN": tn, "FP": fp, "FN": fn, "TP": tp
            })

        threshold_df = pd.DataFrame(threshold_results)
        best_row = threshold_df.loc[threshold_df["cost"].idxmin()]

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

    selected_model_name = min(
        validation_results,
        key=lambda name: validation_results[name]["validation_cost"]
    )
    selected_result = validation_results[selected_model_name]
    selected_model = selected_result["model"]
    selected_threshold = selected_result["threshold"]

    print("\nMODEL SELECTED USING VALIDATION COST")
    print("Selected Model:", selected_model_name)
    print("Validation Cost: INR", selected_result["validation_cost"])

    print("\nTASK 6B: FINAL TEST SET EVALUATION")
    test_probabilities = selected_model.predict_proba(X_test)[:, 1]
    test_predictions = (test_probabilities >= selected_threshold).astype(int)

    cost, tn, fp, fn, tp = calculate_business_cost(y_test, test_predictions)
    precision = precision_score(y_test, test_predictions, zero_division=0)
    recall = recall_score(y_test, test_predictions, zero_division=0)
    f1 = f1_score(y_test, test_predictions, zero_division=0)

    test_results_df = pd.DataFrame([{
        "Model": selected_model_name, "Threshold": selected_threshold,
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "Precision": precision, "Recall": recall, "F1": f1,
        "Cost_INR": cost
    }])

    print("\nFINAL SELECTED MODEL TEST RESULTS")
    print(test_results_df.to_string(index=False))

    total_churners = int((y_test == 1).sum())
    total_non_churners = int((y_test == 0).sum())
    print("\nBUSINESS COST BASELINES")
    print("No Action Cost: INR", 1200 * total_churners)
    print("Offer Everybody Cost: INR", 300 * total_non_churners)

    assert cost <= 74160, "Business cost requirement failed"
    assert recall >= 0.55, "Recall requirement failed"
    assert f1 >= 0.50, "F1 requirement failed"
    print("\nALL THREE TEST PERFORMANCE CHECKS PASSED")

    return {
        "validation_results": validation_results,
        "selected_model_name": selected_model_name,
        "selected_model": selected_model,
        "selected_threshold": selected_threshold,
        "test_probabilities": test_probabilities,
        "test_predictions": test_predictions,
        "test_results_df": test_results_df,
    }
