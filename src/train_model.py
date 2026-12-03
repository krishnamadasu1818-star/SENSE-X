
# ==========================================
# PROJECT: SENSE-X
# STEP 4: MACHINE LEARNING ANOMALY DETECTION
# ==========================================

import pandas as pd
import joblib

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

# 1. Load dataset
df = pd.read_csv("data/machine_data.csv")

print("=" * 55)
print("       SENSE-X ANOMALY DETECTION SYSTEM")
print("=" * 55)

# 2. Select sensor features
features = [
    "temperature",
    "vibration",
    "rpm",
    "sound",
    "power"
]

X = df[features]

# 3. Use only normal readings for training
normal_data = df[df["condition"] == 0]
X_train = normal_data[features]

print("\nNormal training readings:", len(X_train))

# 4. Create machine learning pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("isolation_forest", IsolationForest(
        n_estimators=200,
        contamination=0.05,
        random_state=42
    ))
])

# 5. Train the model
print("\nTraining Isolation Forest...")
model.fit(X_train)

print("Model training completed!")

# 6. Detect anomalies in all readings
predictions = model.predict(X)

# Isolation Forest:
# 1 = Normal
# -1 = Anomaly

df["anomaly"] = predictions

# 7. Convert predictions into readable labels
df["anomaly_status"] = df["anomaly"].map({
    1: "Normal",
    -1: "Anomaly"
})

# 8. Display detection results
print("\nDetection Results:")
print(df["anomaly_status"].value_counts())

# 9. Evaluate against simulated condition labels
actual = (df["condition"] != 0).astype(int)
predicted = (df["anomaly"] == -1).astype(int)

print("\nMODEL EVALUATION")
print(classification_report(
    actual,
    predicted,
    target_names=["Normal", "Abnormal"],
    zero_division=0
))

# 10. Save trained model
joblib.dump(model, "sensex_model.pkl")

# 11. Save detection results
df.to_csv("data/detection_results.csv", index=False)

print("\nTrained model saved: sensex_model.pkl")
print("Detection results saved: data/detection_results.csv")

print("\nSENSE-X ANOMALY DETECTION COMPLETED!")
print("=" * 55)
