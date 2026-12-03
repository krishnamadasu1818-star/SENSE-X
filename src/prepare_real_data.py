
# ==========================================
# PROJECT: SENSE-X
# STEP 14: REAL-WORLD DATA PREPROCESSING
# ==========================================

import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "real_world"

print("=" * 60)
print("     SENSE-X REAL-WORLD DATA PROCESSING")
print("=" * 60)

# 1. Define sensor files

sensor_files = {
    "temperature": "TS1.txt",
    "vibration": "VS1.txt",
    "power": "EPS1.txt",
    "pressure": "PS1.txt",
    "flow": "FS1.txt"
}

# 2. Create an empty dataset

df = pd.DataFrame()

# 3. Extract features from each sensor

for sensor, filename in sensor_files.items():

    path = DATA_DIR / filename

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing file: {path}"
        )

    print(f"\nProcessing {filename}...")

    raw = pd.read_csv(
        path,
        sep="\t",
        header=None
    )

    if len(raw) != 2205:
        raise ValueError(
            f"Unexpected row count in {filename}"
        )

    # Calculate average and variation
    # for each operating cycle

    df[sensor + "_mean"] = raw.mean(axis=1)

    df[sensor + "_std"] = raw.std(
        axis=1,
        ddof=0
    )

    print("Cycles processed:", len(raw))

# 4. Load actual machine condition labels

profile = pd.read_csv(
    DATA_DIR / "profile.txt",
    sep="\t",
    header=None
)

profile.columns = [
    "cooler_condition",
    "valve_condition",
    "pump_leakage",
    "accumulator_pressure",
    "stable_flag"
]

if len(profile) != len(df):
    raise ValueError(
        "Sensor and condition data do not match!"
    )

# 5. Combine sensor features and labels

df = pd.concat(
    [df, profile],
    axis=1
)

# 6. Create normal and abnormal labels
#
# Healthy component settings:
# Cooler = 100
# Valve = 100
# Pump leakage = 0
# Accumulator pressure = 130

normal = (
    (df["cooler_condition"] == 100)
    &
    (df["valve_condition"] == 100)
    &
    (df["pump_leakage"] == 0)
    &
    (df["accumulator_pressure"] == 130)
)

df["condition"] = (~normal).astype(int)

# 7. Add operating cycle number

df.insert(
    0,
    "cycle",
    np.arange(1, len(df) + 1)
)

# 8. Validate processed dataset

if df.isna().any().any():
    raise ValueError(
        "Unexpected missing values detected!"
    )

# 9. Display dataset information

print("\nDATASET INFORMATION")
print("-" * 60)

print("Total cycles:", len(df))
print("Total columns:", len(df.columns))

print("\nCONDITION DISTRIBUTION")

print(
    df["condition"]
    .value_counts()
    .rename({
        0: "Normal",
        1: "Abnormal"
    })
)

print("\nFIRST FIVE READINGS")

print(df.head().to_string(index=False))

# 10. Save processed dataset

output = DATA_DIR / "processed_real_data.csv"

df.to_csv(output, index=False)

print("\nDataset saved successfully!")
print(output)

print("\nREAL-WORLD PREPROCESSING COMPLETED!")
print("=" * 60)
