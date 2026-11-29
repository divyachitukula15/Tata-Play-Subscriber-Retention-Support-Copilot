import pandas as pd

# Read raw datasets
subscribers = pd.read_csv("data/raw/subscribers.csv")
recharges = pd.read_csv("data/raw/recharges.csv")
plans = pd.read_csv("data/raw/plans.csv")

# Create output folder
import os
os.makedirs("data/clean", exist_ok=True)

# ---------------- CLEAN SUBSCRIBERS ----------------

# Remove duplicate rows
subscribers = subscribers.drop_duplicates()

# Standardize city names
subscribers["city"] = subscribers["city"].str.strip().str.lower()

city_mapping = {
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "chennai": "Chennai",
    "madras": "Chennai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata"
}
subscribers["city"] = subscribers["city"].map(city_mapping)

# Standardize auto renew values
subscribers["auto_renew"] = subscribers["auto_renew"].str.strip().str.lower()

auto_mapping = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No"
}
subscribers["auto_renew"] = subscribers["auto_renew"].map(auto_mapping)

# Convert invalid ages to missing values
subscribers["age"] = pd.to_numeric(subscribers["age"], errors="coerce")
subscribers.loc[(subscribers["age"] < 10) | (subscribers["age"] > 100), "age"] = pd.NA

print("CLEAN SUBSCRIBERS")
print("-----------------")
print("Rows:", len(subscribers))
print("\nCity counts:")
print(subscribers["city"].value_counts())
print("\nAuto renew counts:")
print(subscribers["auto_renew"].value_counts())
print("Missing age:", subscribers["age"].isna().sum())
print("Missing payment mode:", subscribers["payment_mode"].isna().sum())
print("Churned subscribers:", subscribers["churned"].sum())
print("Churn percentage:", round(subscribers["churned"].mean() * 100, 2))

# ---------------- CLEAN RECHARGES ----------------

# Remove duplicate recharge rows
recharges = recharges.drop_duplicates()

# Remove recharges for unknown subscribers
recharges = recharges[
    recharges["subscriber_id"].isin(subscribers["subscriber_id"])
].copy()

# Convert recharge amount to numeric
recharges["amount_inr"] = pd.to_numeric(recharges["amount_inr"], errors="coerce")

# Replace invalid amounts using subscriber monthly recharge amount
monthly_amounts = subscribers.set_index("subscriber_id")["monthly_recharge_inr"]
missing_amounts = recharges["amount_inr"].isna()

recharges.loc[missing_amounts, "amount_inr"] = (
    recharges.loc[missing_amounts, "subscriber_id"].map(monthly_amounts)
)

# Convert status to lowercase
recharges["status"] = recharges["status"].str.strip().str.lower()

# Convert recharge date
recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"])

print("\nCLEAN RECHARGES")
print("---------------")
print("Rows:", len(recharges))
print("Rebuilt amounts:", missing_amounts.sum())
print("\nStatus counts:")
print(recharges["status"].value_counts())
print("Successful recharge total:", recharges.loc[
    recharges["status"] == "success", "amount_inr"
].sum())

# ---------------- SAVE CLEAN FILES ----------------

subscribers.to_csv("data/clean/subscribers.csv", index=False)
recharges.to_csv("data/clean/recharges.csv", index=False)
plans.to_csv("data/clean/plans.csv", index=False)

print("\nClean files saved successfully.")

