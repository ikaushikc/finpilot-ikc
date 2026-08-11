"""
End-to-end pipeline test:
  1. Ensure the transactions table exists.
  2. Read all PDFs from data/ via load_all_statements().
  3. Save to SQLite via save_dataframe_to_db().
  4. Print total rows read, inserted, and skipped.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from database import create_database, save_dataframe_to_db
from parser import load_all_statements

DATA_DIR = Path(__file__).parent.parent / "data"

# Step 1
create_database()
print("Database ready.")

# Step 2
df = load_all_statements(DATA_DIR)
print(f"Total rows read    : {len(df)}")

# Step 3
result = save_dataframe_to_db(df)

# Step 4
print(f"Inserted rows      : {result['inserted']}")
print(f"Skipped rows       : {result['skipped']}")
