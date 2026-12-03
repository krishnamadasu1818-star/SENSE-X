
# ==========================================
# PROJECT: SENSE-X
# STEP 9: HYBRID AI MODEL INTEGRATION
# ==========================================

import pandas as pd

print("=" * 60)
print("          SENSE-X HYBRID AI SYSTEM")
print("=" * 60)

# 1. Load Isolation Forest results
isolation_df = pd.read_csv(
    "data/detection_results.csv"
)

# 2. Load Autoencoder results
autoencoder_df = pd.read_csv(
    "data/autoencoder_results.csv"
)

# 3. Check dataset alignment
if len(isolation_df) != len(autoencoder_df):
    raise ValueError("The two datasets have different lengths!")

if not isolation_df["time"].equals(autoencoder_df["time"]):
    raise ValueError("The sensor readings are not aligned!")

# 4. Create combined dataset
df = isolation_df.copy()

# 5. Convert Isolation Forest results
# -1 = Anomaly
#  1 = Normal

df["isolation_anomaly"] = (
    df["anomaly"] == -1
).astype(int)

# 6. Get Autoencoder results
df["autoencoder_anomaly"] = (
    autoencoder_df["autoencoder_anomaly"]
).astype(int)

# 7. Combine both model predictions
df["combined_score"] = (
    df["isolation_anomaly"]
    + df["autoencoder_anomaly"]
)

# 8. Generate combined status
df["hybrid_status"] = "NORMAL"

df.loc[
    df["combined_score"] == 1,
    "hybrid_status"
] = "WATCH"

df.loc[
    df["combined_score"] == 2,
    "hybrid_status"
] = "HIGH ALERT"

# 9. Persistent warning analysis
df["high_alert_count"] = (
    (df["hybrid_status"] == "HIGH ALERT")
    .rolling(window=20, min_periods=20)
    .sum()
)

df["final_status"] = df["hybrid_status"]

df.loc[
    df["high_alert_count"] >= 5,
    "final_status"
] = "CRITICAL WARNING"

# 10. Display system summary
print("\nMODEL AGREEMENT SUMMARY")
print("-" * 60)

print(df["hybrid_status"].value_counts())

print("\nFINAL MACHINE STATUS SUMMARY")
print("-" * 60)

print(df["final_status"].value_counts())

# 11. Display abnormal readings
alerts = df[
    df["final_status"] != "NORMAL"
]

print("\nDETECTED ABNORMAL READINGS")
print("-" * 60)

if not alerts.empty:

    print(
        alerts[
            [
                "time",
                "temperature",
                "vibration",
                "rpm",
                "sound",
                "power",
                "isolation_anomaly",
                "autoencoder_anomaly",
                "final_status"
            ]
        ].tail(15).to_string(index=False)
    )

else:
    print("No abnormal readings detected.")

# 12. Evaluate against simulated labels
actual = (df["condition"] != 0).astype(int)

predicted = (
    df["hybrid_status"] != "NORMAL"
).astype(int)

from sklearn.metrics import classification_report

print("\nHYBRID MODEL EVALUATION")
print("-" * 60)

print(classification_report(
    actual,
    predicted,
    target_names=["Normal", "Abnormal"],
    zero_division=0
))

# 13. Save final results
df.to_csv(
    "data/hybrid_results.csv",
    index=False
)

print("\nHybrid results saved successfully!")

print("File: data/hybrid_results.csv")

print("\nSENSE-X HYBRID AI SYSTEM COMPLETED!")

print("=" * 60)
