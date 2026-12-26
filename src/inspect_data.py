
import pandas as pd
from pathlib import Path

data_folder = Path("data/raw/extracted")

files = [
    "orders.csv",
    "customers.csv",
    "experiment_assignment.csv",
    "riders.csv",
    "stores.csv"
]

for filename in files:
    print("\n" + "=" * 60)
    print("FILE:", filename)
    print("=" * 60)

    df = pd.read_csv(data_folder / filename)

    print("Rows and columns:", df.shape)
    print("\nColumn names and data types:")
    print(df.dtypes.to_string())

    print("\nMissing values:")
    print(df.isnull().sum().to_string())

print("\n\nPROJECT README:")
print((data_folder / "README.md").read_text(encoding="utf-8"))

print("\n\nOFFICIAL QUESTIONS:")
print((data_folder / "questions.md").read_text(encoding="utf-8"))
