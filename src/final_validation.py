
# ==========================================
# PROJECT: SENSE-X
# STEP 11: CORRECTED FINAL SYSTEM VALIDATION
# ==========================================

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

print("=" * 60)
print("       SENSE-X FINAL SYSTEM VALIDATION")
print("=" * 60)

all_passed = True

# 1. Verify required files

required_files = [
    "data/machine_data.csv",
    "data/detection_results.csv",
    "data/early_warning_results.csv",
    "data/autoencoder_results.csv",
    "data/hybrid_results.csv",
    "sensex_model.pkl",
    "sensex_autoencoder.pth",
    "sensex_scaler.pkl",
    "dashboard.py"
]

print("\n1. FILE VERIFICATION")
print("-" * 60)

for file in required_files:

    if (ROOT / file).is_file():
        print("[PASS]", file)
    else:
        print("[FAIL]", file)
        all_passed = False

# 2. Verify datasets

datasets = {
    "Machine Data": "data/machine_data.csv",
    "Isolation Forest": "data/detection_results.csv",
    "Early Warning": "data/early_warning_results.csv",
    "Autoencoder": "data/autoencoder_results.csv",
    "Hybrid Results": "data/hybrid_results.csv"
}

sensor_columns = [
    "time",
    "temperature",
    "vibration",
    "rpm",
    "sound",
    "power",
    "condition"
]

rolling_columns = {
    "recent_anomaly_count",
    "high_alert_count"
}

print("\n2. DATASET VERIFICATION")
print("-" * 60)

for name, path in datasets.items():

    if not (ROOT / path).is_file():
        print("[FAIL]", name, "- File missing")
        all_passed = False
        continue

    df = pd.read_csv(ROOT / path)

    valid = True

    if len(df) != 3000:
        print("[FAIL]", name, "- Incorrect row count")
        valid = False

    if not all(col in df.columns for col in sensor_columns):
        print("[FAIL]", name, "- Missing sensor columns")
        valid = False

    for col in df.columns:

        if col in rolling_columns:
            # First 19 readings may be empty
            missing = df[col].iloc[19:].isna().sum()
        else:
            missing = df[col].isna().sum()

        if missing > 0:
            print("[FAIL]", name, "-", col)
            print("Unexpected missing values:", missing)
            valid = False

    if valid:
        print("[PASS]", name)
        print("       Rows:", len(df))
        print("       No unexpected missing values")
    else:
        all_passed = False

# 3. Verify hybrid AI results

print("\n3. HYBRID AI VERIFICATION")
print("-" * 60)

hybrid_path = ROOT / "data/hybrid_results.csv"

if hybrid_path.is_file():

    hybrid = pd.read_csv(hybrid_path)

    required_columns = [
        "isolation_anomaly",
        "autoencoder_anomaly",
        "hybrid_status",
        "final_status",
        "high_alert_count"
    ]

    if all(col in hybrid.columns for col in required_columns):

        valid_predictions = (
            hybrid["isolation_anomaly"].isin([0, 1]).all()
            and
            hybrid["autoencoder_anomaly"].isin([0, 1]).all()
        )

        score = (
            hybrid["isolation_anomaly"]
            + hybrid["autoencoder_anomaly"]
        )

        expected_status = score.map({
            0: "NORMAL",
            1: "WATCH",
            2: "HIGH ALERT"
        })

        expected_count = (
            (score == 2)
            .rolling(20, min_periods=20)
            .sum()
        )

        expected_final = expected_status.copy()

        expected_final.loc[
            expected_count >= 5
        ] = "CRITICAL WARNING"

        valid_status = (
            hybrid["hybrid_status"].equals(expected_status)
            and
            hybrid["final_status"].equals(expected_final)
            and
            np.allclose(
                hybrid["high_alert_count"],
                expected_count,
                equal_nan=True
            )
        )

        if valid_predictions and valid_status:
            print("[PASS] Hybrid AI predictions verified")
        else:
            print("[FAIL] Inconsistent hybrid predictions")
            all_passed = False

        print("\nFinal Machine Status:")
        print(hybrid["final_status"].value_counts())

    else:
        print("[FAIL] Required hybrid columns missing")
        all_passed = False

else:
    print("[FAIL] Hybrid dataset missing")
    all_passed = False

# 4. Final summary

print("\n4. FINAL VALIDATION SUMMARY")
print("=" * 60)

if all_passed:

    print("ALL CHECKS PASSED!")
    print("SENSE-X SOFTWARE VALIDATION SUCCESSFUL!")

else:

    print("SOME CHECKS FAILED.")
    print("Review the failed checks above.")

print("=" * 60)
