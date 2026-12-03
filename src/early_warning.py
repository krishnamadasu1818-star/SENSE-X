
# ==========================================
# PROJECT: SENSE-X
# STEP 5: EARLY WARNING SYSTEM
# ==========================================

import pandas as pd

# 1. Load anomaly detection results
df = pd.read_csv("data/detection_results.csv")

print("=" * 55)
print("        SENSE-X EARLY WARNING SYSTEM")
print("=" * 55)

print("\nDetection results loaded successfully!")

# 2. Convert anomaly predictions into binary values
# -1 = Anomaly
#  1 = Normal

df["is_anomaly"] = (df["anomaly"] == -1).astype(int)

# 3. Define warning settings
WINDOW_SIZE = 20
ANOMALY_LIMIT = 5

# 4. Count anomalies in the latest 20 readings
df["recent_anomaly_count"] = (
    df["is_anomaly"]
    .rolling(window=WINDOW_SIZE, min_periods=WINDOW_SIZE)
    .sum()
)

# 5. Generate early warnings
df["warning_status"] = "NORMAL"

df.loc[
    df["recent_anomaly_count"] >= ANOMALY_LIMIT,
    "warning_status"
] = "EARLY WARNING"

# 6. Display results
print("\nWARNING SETTINGS")
print("-----------------------------------")
print("Monitoring window:", WINDOW_SIZE, "readings")
print("Anomaly limit:", ANOMALY_LIMIT)

print("\nWARNING SUMMARY")
print("-----------------------------------")

print(df["warning_status"].value_counts())

# 7. Display warning records
warnings = df[df["warning_status"] == "EARLY WARNING"]

print("\nEARLY WARNING RECORDS")
print("-----------------------------------")

if len(warnings) > 0:
    print(warnings[
        ["time", "temperature", "vibration",
         "rpm", "sound", "power",
         "recent_anomaly_count", "warning_status"]
    ].head(10).to_string(index=False))

else:
    print("No persistent anomalies detected.")
    print("Try reviewing the model settings if this is unexpected.")

# 8. Save results
df.to_csv("data/early_warning_results.csv", index=False)

print("\nResults saved successfully!")
print("File: data/early_warning_results.csv")

print("\nSENSE-X EARLY WARNING SYSTEM COMPLETED!")
print("=" * 55)
