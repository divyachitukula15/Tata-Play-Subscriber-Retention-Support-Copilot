from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"

def save_artifacts(data, trained, evaluation):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Task 7A: Random Forest feature importance
    best_rf = trained["rf_grid"].best_estimator_
    rf_preprocessor = best_rf.named_steps["preprocessor"]
    rf_model = best_rf.named_steps["model"]
    rf_feature_names = rf_preprocessor.get_feature_names_out()
    rf_importances = rf_model.feature_importances_

    rf_importance_df = pd.DataFrame({
        "Feature": rf_feature_names,
        "Importance": rf_importances
    }).sort_values(by="Importance", ascending=False)

    print("\nTOP 5 RANDOM FOREST FEATURES")
    print(rf_importance_df.head(5).to_string(index=False))

    # Task 7B: Logistic Regression coefficients
    best_lr = trained["lr_grid"].best_estimator_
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
    lr_coef_df["Abs_Coefficient"] = lr_coef_df["Coefficient"].abs()
    lr_coef_df = lr_coef_df.sort_values(by="Abs_Coefficient", ascending=False)

    print("\nTOP 5 LOGISTIC REGRESSION COEFFICIENTS")
    print(lr_coef_df[
        ["Feature", "Coefficient", "Direction", "Business Reading"]
    ].head(5).to_string(index=False))

    # Task 7C: Save model and threshold together
    selected_model = evaluation["selected_model"]
    selected_threshold = evaluation["selected_threshold"]
    model_path = OUTPUT_DIR / "churn_model.joblib"

    model_artifact = {
        "model": selected_model,
        "threshold": selected_threshold,
        "model_name": evaluation["selected_model_name"]
    }
    joblib.dump(model_artifact, model_path)

    print("\nMODEL SAVED")
    print("Model:", evaluation["selected_model_name"])
    print("Threshold:", selected_threshold)
    print("Path:", model_path)

    # Task 7D: Reload and verify
    loaded_artifact = joblib.load(model_path)
    loaded_model = loaded_artifact["model"]
    loaded_threshold = loaded_artifact["threshold"]

    X_test = data["X_test"]
    original_probabilities = selected_model.predict_proba(X_test)[:, 1]
    reloaded_probabilities = loaded_model.predict_proba(X_test)[:, 1]

    original_predictions = (original_probabilities >= selected_threshold).astype(int)
    reloaded_predictions = (reloaded_probabilities >= loaded_threshold).astype(int)

    predictions_match = np.array_equal(original_predictions, reloaded_predictions)
    probabilities_match = np.allclose(original_probabilities, reloaded_probabilities)

    print("\nMODEL RELOAD VERIFICATION")
    print("Predictions Match:", predictions_match)
    print("Probabilities Match:", probabilities_match)
    assert predictions_match, "Predictions do not match!"
    assert probabilities_match, "Probabilities do not match!"

    # Task 7E: Save test scores for Part C4
    test_subscriber_ids = data["subscriber_ids"].loc[X_test.index]
    test_scores = pd.DataFrame({
        "subscriber_id": test_subscriber_ids.values,
        "churn_probability": reloaded_probabilities,
        "churned": reloaded_predictions
    })

    csv_path = OUTPUT_DIR / "test_scores.csv"
    test_scores.to_csv(csv_path, index=False)

    print("\nTEST SCORES CSV")
    print("Rows:", len(test_scores))
    print("Columns:", list(test_scores.columns))
    print("Saved Path:", csv_path)

    assert len(test_scores) == 480
    assert test_scores.isna().sum().sum() == 0
