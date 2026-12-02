import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = Path("data/tataplay.db")
CLEAN_DIR = Path("data/clean")

# Load cleaned datasets
subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")
plans = pd.read_csv(CLEAN_DIR / "plans.csv")

# Create SQLite database and tables
with sqlite3.connect(DB_PATH) as connection:
    subscribers.to_sql(
        "subscribers", connection, if_exists="replace", index=False
    )

    recharges.to_sql(
        "recharges", connection, if_exists="replace", index=False
    )

    plans.to_sql(
        "plans", connection, if_exists="replace", index=False
    )

    # Verify table names and row counts
    cursor = connection.cursor()

    print("DATABASE TABLES")
    for table in ["subscribers", "recharges", "plans"]:
        cursor.execute(f"SELECT COUNT(*) FROM {table}")
        count = cursor.fetchone()[0]
        print(f"{table}: {count} rows")

print(f"\nDatabase created: {DB_PATH}")