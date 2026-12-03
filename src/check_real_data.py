
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    ROOT / "data/real_world/processed_real_data.csv"
)

print("=" * 50)
print("SENSE-X DATASET DIAGNOSTICS")
print("=" * 50)

print("\nTotal cycles:", len(df))

print("\nCondition distribution:")
print(df["condition"].value_counts())

print("\nStability distribution:")
print(df["stable_flag"].value_counts())

healthy = df[df["condition"] == 0]

stable_healthy = df[
    (df["condition"] == 0) &
    (df["stable_flag"] == 0)
]

print("\nTotal healthy cycles:", len(healthy))

print("Stable healthy cycles:", len(stable_healthy))

print("\nComponent condition values:")

columns = [
    "cooler_condition",
    "valve_condition",
    "pump_leakage",
    "accumulator_pressure"
]

for col in columns:
    print(col, ":", sorted(df[col].unique()))

groups = (
    df[columns]
    .ne(df[columns].shift())
    .any(axis=1)
    .cumsum()
)

print(
    "\nStable healthy operating groups:",
    groups.loc[stable_healthy.index].nunique()
)

print("\nDATASET DIAGNOSTICS COMPLETED!")
print("=" * 50)
