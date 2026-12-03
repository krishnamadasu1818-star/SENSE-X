
# ==========================================
# PROJECT: SENSE-X
# STEP 7: MODEL PERFORMANCE EVALUATION
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

# 1. Load detection results
df = pd.read_csv("data/detection_results.csv")

print("=" * 55)
print("       SENSE-X MODEL EVALUATION")
print("=" * 55)

# 2. Actual values
# 0 = Normal
# 1 = Abnormal (degradation or sudden fault)

actual = (df["condition"] != 0).astype(int)

# 3. Predicted values
# -1 = Anomaly
#  1 = Normal

predicted = (df["anomaly"] == -1).astype(int)

# 4. Calculate performance metrics
accuracy = accuracy_score(actual, predicted)

precision = precision_score(
    actual, predicted, zero_division=0
)

recall = recall_score(
    actual, predicted, zero_division=0
)

f1 = f1_score(
    actual, predicted, zero_division=0
)

# 5. Calculate confusion matrix
cm = confusion_matrix(
    actual,
    predicted,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

false_alarm_rate = (
    fp / (fp + tn) if (fp + tn) > 0 else 0
)

# 6. Display results
print("\nMODEL PERFORMANCE")
print("-" * 55)

print(f"Accuracy        : {accuracy:.4f}")
print(f"Precision       : {precision:.4f}")
print(f"Recall          : {recall:.4f}")
print(f"F1 Score        : {f1:.4f}")
print(f"False Alarm Rate: {false_alarm_rate:.4f}")

print("\nCONFUSION MATRIX")
print("-" * 55)

print("True Negatives :", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives :", tp)

# 7. Classification report
print("\nCLASSIFICATION REPORT")
print("-" * 55)

print(classification_report(
    actual,
    predicted,
    target_names=["Normal", "Abnormal"],
    zero_division=0
))

# 8. Find first detected anomaly during degradation
degradation = df[df["condition"] == 1]

detected = degradation[degradation["anomaly"] == -1]

print("\nDEGRADATION DETECTION")
print("-" * 55)

if not detected.empty:
    print(
        "First detected degradation reading:",
        int(detected.iloc[0]["time"])
    )
else:
    print("No degradation readings detected as anomalies.")

# 9. Plot confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Abnormal"]
)

display.plot(cmap="Blues", values_format="d")

plt.title("SENSE-X Confusion Matrix")
plt.tight_layout()
plt.show()

print("\nMODEL EVALUATION COMPLETED!")
print("=" * 55)
