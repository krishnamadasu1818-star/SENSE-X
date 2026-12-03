
# ==========================================
# PROJECT: SENSE-X
# STEP 14: REAL-WORLD FAULT CLASSIFICATION
# ==========================================

import pandas as pd
import joblib

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "real_world"

print("=" * 60)
print("SENSE-X REAL-WORLD AI TRAINING")
print("=" * 60)

# 1. Load processed dataset

df = pd.read_csv(
    DATA_DIR / "processed_real_data.csv"
)

# 2. Select input features

features = [
    "temperature_mean",
    "temperature_std",
    "vibration_mean",
    "vibration_std",
    "power_mean",
    "power_std",
    "pressure_mean",
    "pressure_std",
    "flow_mean",
    "flow_std"
]

X = df[features]

y = df["condition"]

# 3. Display condition distribution

print("\nDATASET INFORMATION")

print("Total cycles:", len(df))

print("Healthy cycles:", (y == 0).sum())

print("Abnormal cycles:", (y == 1).sum())

# 4. Split training and testing data

train_idx, test_idx = train_test_split(
    df.index,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_train = X.loc[train_idx]
X_test = X.loc[test_idx]

y_train = y.loc[train_idx]
y_test = y.loc[test_idx]

print("\nTraining cycles:", len(X_train))

print("Testing cycles:", len(X_test))

print("\nTraining condition distribution:")

print(y_train.value_counts())

print("\nTesting condition distribution:")

print(y_test.value_counts())

# 5. Create Random Forest model

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# 6. Train model

print("\nTraining Random Forest model...")

model.fit(X_train, y_train)

print("Training completed successfully!")

# 7. Generate predictions

predicted = model.predict(X_test)

probabilities = model.predict_proba(X_test)[:, 1]

# 8. Calculate performance metrics

accuracy = accuracy_score(
    y_test, predicted
)

balanced_accuracy = balanced_accuracy_score(
    y_test, predicted
)

precision = precision_score(
    y_test, predicted,
    zero_division=0
)

recall = recall_score(
    y_test, predicted,
    zero_division=0
)

f1 = f1_score(
    y_test, predicted,
    zero_division=0
)

macro_f1 = f1_score(
    y_test, predicted,
    average="macro",
    zero_division=0
)

# 9. Display performance

print("\nREAL-WORLD MODEL PERFORMANCE")

print("-" * 60)

print(f"Accuracy          : {accuracy * 100:.2f}%")

print(f"Balanced Accuracy : {balanced_accuracy * 100:.2f}%")

print(f"Precision         : {precision * 100:.2f}%")

print(f"Recall            : {recall * 100:.2f}%")

print(f"F1 Score          : {f1 * 100:.2f}%")

print(f"Macro F1 Score    : {macro_f1 * 100:.2f}%")

print("\nCLASSIFICATION REPORT")

print(classification_report(
    y_test,
    predicted,
    labels=[0, 1],
    target_names=["Normal", "Abnormal"],
    zero_division=0
))

print("\nCONFUSION MATRIX")

print(confusion_matrix(
    y_test,
    predicted,
    labels=[0, 1]
))

# 10. Feature importance

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    "Importance",
    ascending=False
)

print("\nSENSOR FEATURE IMPORTANCE")

print(importance.to_string(index=False))

# 11. Save test results

results = df.loc[test_idx].copy()

results["predicted_anomaly"] = predicted

results["fault_probability"] = probabilities

results["prediction_status"] = results[
    "predicted_anomaly"
].map({
    0: "NORMAL",
    1: "ABNORMAL"
})

results = results.sort_values("cycle")

results.to_csv(
    DATA_DIR / "real_detection_results.csv",
    index=False
)

# 12. Save feature importance

importance.to_csv(
    DATA_DIR / "feature_importance.csv",
    index=False
)

# 13. Save trained model

joblib.dump(
    model,
    ROOT / "sensex_real_model.pkl"
)

print("\nModel saved successfully!")

print("Detection results saved successfully!")

print("Feature importance saved successfully!")

print("\nSENSE-X REAL-WORLD TRAINING COMPLETED!")

print("=" * 60)
