from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "clean"

def prepare_data():
    subscribers = pd.read_csv(DATA_DIR / "subscribers.csv")
    recharges = pd.read_csv(DATA_DIR / "recharges.csv")

    print("SUBSCRIBERS:", subscribers.columns.tolist())
    print("RECHARGES:", recharges.columns.tolist())

    recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"])
    cutoff_date = pd.Timestamp("2026-03-31")
    start_date = pd.Timestamp("2025-10-01")

    last_6_months = recharges[
        (recharges["recharge_date"] >= start_date) &
        (recharges["recharge_date"] <= cutoff_date)
    ].copy()

    recharge_features = (
        last_6_months.groupby("subscriber_id")
        .agg(
            n_success_6m=("status", lambda x: (x == "success").sum()),
            n_failed_6m=("status", lambda x: (x == "failed").sum())
        )
        .reset_index()
    )

    print("Created recharge features:")
    for feature in recharge_features.columns:
        print("-", feature)

    last_success = (
        last_6_months[last_6_months["status"] == "success"]
        .groupby("subscriber_id")["recharge_date"]
        .max()
        .reset_index(name="last_success_date")
    )

    last_success["recency_days"] = (
        cutoff_date - last_success["last_success_date"]
    ).dt.days

    modeling_table = subscribers.merge(
        recharge_features, on="subscriber_id", how="left"
    )
    modeling_table = modeling_table.merge(
        last_success[["subscriber_id", "recency_days"]],
        on="subscriber_id",
        how="left"
    )

    modeling_table[["n_success_6m", "n_failed_6m"]] = (
        modeling_table[["n_success_6m", "n_failed_6m"]].fillna(0)
    )

    print("\nMissing recency_days:", modeling_table["recency_days"].isna().sum())

    feature_columns = [
        "tenure_months", "age", "add_on_count", "monthly_recharge_inr",
        "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
        "channels_watched", "support_calls_90d", "n_success_6m",
        "n_failed_6m", "recency_days", "city", "plan_id",
        "payment_mode", "auto_renew"
    ]

    X = modeling_table[feature_columns]
    y = modeling_table["churned"]
    subscriber_ids = modeling_table["subscriber_id"]

    X_train_val, X_test, y_train_val, y_test, id_train_val, id_test = (
        train_test_split(
            X, y, subscriber_ids,
            test_size=0.20, random_state=42, stratify=y
        )
    )

    X_train, X_val, y_train, y_val, id_train, id_val = (
        train_test_split(
            X_train_val, y_train_val, id_train_val,
            test_size=0.25, random_state=42, stratify=y_train_val
        )
    )

    print("\nMODELLING TABLE")
    print("Shape:", modeling_table.shape)
    print("Features:", len(feature_columns))

    print("\nDATA SPLIT")
    print("Training:", len(X_train))
    print("Validation:", len(X_val))
    print("Testing:", len(X_test))

    print("\nCHURN COUNTS")
    print("Training:", y_train.value_counts().sort_index().to_dict())
    print("Validation:", y_val.value_counts().sort_index().to_dict())
    print("Testing:", y_test.value_counts().sort_index().to_dict())

    assert len(X_train) == 1440
    assert len(X_val) == 480
    assert len(X_test) == 480
    assert set(id_train).isdisjoint(set(id_val))
    assert set(id_train).isdisjoint(set(id_test))
    assert set(id_val).isdisjoint(set(id_test))

    print("\nAll split checks passed!")

    return {
        "subscribers": subscribers,
        "modeling_table": modeling_table,
        "X": X, "y": y, "subscriber_ids": subscriber_ids,
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
        "id_train": id_train, "id_val": id_val, "id_test": id_test,
    }
