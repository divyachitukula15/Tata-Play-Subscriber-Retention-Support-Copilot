import sqlite3
import pandas as pd

# Connect to the SQLite database
connection = sqlite3.connect("data/tataplay.db")

# Read SQL queries from the file
with open("sql/queries.sql", "r", encoding="utf-8") as file:
    sql_text = file.read()

# Run each query separately
queries = sql_text.split(";")

for i, query in enumerate(queries, start=1):
    if query.strip():
        print("\n" + "=" * 60)
        print("QUERY", i)
        print("=" * 60)

        result = pd.read_sql_query(query, connection)
        print(result.to_string(index=False))

connection.close()
