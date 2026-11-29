import pandas as pd

# Read raw datasets
subscribers = pd.read_csv("data/raw/subscribers.csv")
recharges = pd.read_csv("data/raw/recharges.csv")

# ---------------- SUBSCRIBERS AUDIT ----------------
print("\nSUBSCRIBERS AUDIT")
print("------------------")
print("Shape:", subscribers.shape)

print("\nData types:")
print(subscribers.dtypes)

print("\nMissing values:")
missing = pd.DataFrame({
    "missing_count": subscribers.isna().sum(),
    "missing_percent": (subscribers.isna().mean() * 100).round(2)
})
print(missing)

print("\nDuplicate rows:", subscribers.duplicated().sum())
print("Unique subscriber IDs:", subscribers["subscriber_id"].nunique())
print("Invalid ages:", ((subscribers["age"] < 10) | (subscribers["age"] > 100)).sum())
print("Distinct city values:", subscribers["city"].nunique())
print("Distinct auto_renew values:", subscribers["auto_renew"].nunique())
print("Missing next cycle recharge:", subscribers["next_cycle_recharge_inr"].isna().sum())

# ---------------- RECHARGES AUDIT ----------------
print("\nRECHARGES AUDIT")
print("----------------")
print("Shape:", recharges.shape)

print("\nData types:")
print(recharges.dtypes)

print("\nMissing values:")
missing = pd.DataFrame({
    "missing_count": recharges.isna().sum(),
    "missing_percent": (recharges.isna().mean() * 100).round(2)
})
print(missing)

print("\nDuplicate rows:", recharges.duplicated().sum())
print("Unique recharge IDs:", recharges["recharge_id"].nunique())

# Check which recharge amounts are not numeric
numeric_amounts = pd.to_numeric(recharges["amount_inr"], errors="coerce")
print("Non-numeric recharge amounts:", numeric_amounts.isna().sum())

print("Distinct status values:", recharges["status"].nunique())

# Check recharge records whose subscriber ID is not in subscribers
orphan_rows = recharges[~recharges["subscriber_id"].isin(subscribers["subscriber_id"])]
print("Unknown subscriber records:", len(orphan_rows))
