import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, GridSearchCV

from .preprocessing import create_preprocessor, count_missing, get_feature_groups

def train_models(data):
    X = data["X"]
    modeling_table = data["modeling_table"]
    X_train, X_val = data["X_train"], data["X_val"]
    y_train, y_val = data["y_train"], data["y_val"]

    numeric_features, categorical_features = get_feature_groups(X)

    # Task 2b: leakage experiment
    clean_numeric_features = numeric_features
    clean_categorical_features = categorical_features
    leaky_numeric_features = numeric_features + ["next_cycle_recharge_inr"]
    leaky_categorical_features = categorical_features + ["closure_request_logged"]

    X_clean = modeling_table[clean_numeric_features + clean_categorical_features]
    X_leaky = modeling_table[leaky_numeric_features + leaky_categorical_features]

    X_clean_train = X_clean.loc[X_train.index]
    X_clean_val = X_clean.loc[X_val.index]
    X_leaky_train = X_leaky.loc[X_train.index]
    X_leaky_val = X_leaky.loc[X_val.index]

    clean_model = __import__("sklearn.pipeline", fromlist=["Pipeline"]).Pipeline([
        ("preprocessor", create_preprocessor(clean_numeric_features, clean_categorical_features)),
        ("model", RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    leaky_model = __import__("sklearn.pipeline", fromlist=["Pipeline"]).Pipeline([
        ("preprocessor", create_preprocessor(leaky_numeric_features, leaky_categorical_features)),
        ("model", RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    clean_model.fit(X_clean_train, y_train)
    leaky_model.fit(X_leaky_train, y_train)
    clean_pred = clean_model.predict(X_clean_val)
    leaky_pred = leaky_model.predict(X_leaky_val)

    print("\nLEAKAGE EXPERIMENT")
    print("\nClean Model")
    print("Validation Accuracy:", accuracy_score(y_val, clean_pred))
    print("Validation F1:", f1_score(y_val, clean_pred))
    print("\nLeaky Model")
    print("Validation Accuracy:", accuracy_score(y_val, leaky_pred))
    print("Validation F1:", f1_score(y_val, leaky_pred))

    # Task 3: preprocessing
    preprocessor = create_preprocessor(numeric_features, categorical_features)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(data["X_test"])

    print("\nPREPROCESSING RESULTS")
    print("Training:", X_train_processed.shape)
    print("Validation:", X_val_processed.shape)
    print("Testing:", X_test_processed.shape)

    feature_names = preprocessor.get_feature_names_out()
    print("Total output columns:", len(feature_names))
    print("Training missing values:", count_missing(X_train_processed))
    print("Validation missing values:", count_missing(X_val_processed))
    print("Testing missing values:", count_missing(X_test_processed))

    numeric_imputer = preprocessor.named_transformers_["num"].named_steps["imputer"]
    scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]
    print("Age median:", numeric_imputer.statistics_[numeric_features.index("age")])
    print("Training tenure mean:", scaler.mean_[numeric_features.index("tenure_months")])
    print("Full data tenure mean:", X["tenure_months"].mean())

    assert X_train_processed.shape[1] == 31
    assert count_missing(X_train_processed) == 0
    assert count_missing(X_val_processed) == 0
    assert count_missing(X_test_processed) == 0
    print("\nPreprocessing checks passed!")

    # Task 4: baseline and model comparison
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    baseline_pred = baseline.predict(X_val)
    print("\nMAJORITY CLASS BASELINE")
    print("Validation Accuracy:", accuracy_score(y_val, baseline_pred))
    print("Validation F1:", f1_score(y_val, baseline_pred))

    from sklearn.pipeline import Pipeline

    logistic_model = Pipeline([
        ("preprocessor", create_preprocessor(numeric_features, categorical_features)),
        ("model", LogisticRegression(max_iter=1000))
    ])
    logistic_model.fit(X_train, y_train)
    logistic_pred = logistic_model.predict(X_val)
    print("\nLOGISTIC REGRESSION")
    print("Validation Accuracy:", accuracy_score(y_val, logistic_pred))
    print("Validation Precision:", precision_score(y_val, logistic_pred))
    print("Validation Recall:", recall_score(y_val, logistic_pred))
    print("Validation F1:", f1_score(y_val, logistic_pred))

    decision_tree = Pipeline([
        ("preprocessor", create_preprocessor(numeric_features, categorical_features)),
        ("model", DecisionTreeClassifier(random_state=42))
    ])
    decision_tree.fit(X_train, y_train)
    dt_train_pred = decision_tree.predict(X_train)
    dt_val_pred = decision_tree.predict(X_val)
    print("\nDECISION TREE")
    print("Training Accuracy:", accuracy_score(y_train, dt_train_pred))
    print("Validation F1:", f1_score(y_val, dt_val_pred))

    random_forest = Pipeline([
        ("preprocessor", create_preprocessor(numeric_features, categorical_features)),
        ("model", RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    random_forest.fit(X_train, y_train)
    rf_train_pred = random_forest.predict(X_train)
    rf_val_pred = random_forest.predict(X_val)
    print("\nRANDOM FOREST")
    print("Training Accuracy:", accuracy_score(y_train, rf_train_pred))
    print("Validation F1:", f1_score(y_val, rf_val_pred))

    depth_results = []
    for depth in range(1, 11):
        depth_model = Pipeline([
            ("preprocessor", create_preprocessor(numeric_features, categorical_features)),
            ("model", DecisionTreeClassifier(max_depth=depth, random_state=42))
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

    # Task 5: GridSearchCV
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr_pipeline = Pipeline([
        ("preprocessor", create_preprocessor(numeric_features, categorical_features)),
        ("model", LogisticRegression(max_iter=1000))
    ])
    lr_param_grid = {"model__C": [0.01, 0.1, 1, 10, 100]}
    lr_grid = GridSearchCV(
        estimator=lr_pipeline, param_grid=lr_param_grid,
        scoring="f1", cv=cv, n_jobs=-1
    )
    lr_grid.fit(X_train, y_train)

    print("\nLOGISTIC REGRESSION GRID SEARCH")
    print("Combinations:", len(lr_grid.cv_results_["params"]))
    print("Best Parameters:", lr_grid.best_params_)
    print("Best Mean CV F1:", lr_grid.best_score_)
    print("CV F1 Standard Deviation:",
          lr_grid.cv_results_["std_test_score"][lr_grid.best_index_])

    rf_pipeline = Pipeline([
        ("preprocessor", create_preprocessor(numeric_features, categorical_features)),
        ("model", RandomForestClassifier(random_state=42))
    ])
    rf_param_grid = {
        "model__n_estimators": [50, 100, 150],
        "model__max_depth": [3, 4, 5, 6, 8],
        "model__max_features": [3, 4, 5]
    }
    rf_grid = GridSearchCV(
        estimator=rf_pipeline, param_grid=rf_param_grid,
        scoring="f1", cv=cv, n_jobs=-1
    )
    rf_grid.fit(X_train, y_train)

    print("\nRANDOM FOREST GRID SEARCH")
    print("Combinations:", len(rf_grid.cv_results_["params"]))
    print("Total CV Fits:", len(rf_grid.cv_results_["params"]) * 5)
    print("Best Parameters:", rf_grid.best_params_)
    print("Best Mean CV F1:", rf_grid.best_score_)
    print("CV F1 Standard Deviation:",
          rf_grid.cv_results_["std_test_score"][rf_grid.best_index_])

    return {
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "lr_grid": lr_grid,
        "rf_grid": rf_grid,
    }
