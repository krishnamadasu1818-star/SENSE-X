
# ==========================================
# PROJECT: SENSE-X
# STEP 8: DEEP LEARNING AUTOENCODER
# ==========================================

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# 1. Load dataset
df = pd.read_csv("data/machine_data.csv")

features = [
    "temperature",
    "vibration",
    "rpm",
    "sound",
    "power"
]

# 2. Select normal readings only
normal_data = df[df["condition"] == 0]

X_normal = normal_data[features].values

# 3. Split normal data into training and validation
X_train, X_val = train_test_split(
    X_normal,
    test_size=0.2,
    random_state=42
)

# 4. Normalize the sensor readings
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

# Convert data into PyTorch tensors
X_train = torch.tensor(
    X_train,
    dtype=torch.float32
)

X_val = torch.tensor(
    X_val,
    dtype=torch.float32
)

# 5. Create Autoencoder architecture
class Autoencoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(5, 8),
            nn.ReLU(),
            nn.Linear(8, 3),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.Linear(3, 8),
            nn.ReLU(),
            nn.Linear(8, 5)
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


# 6. Initialize model
model = Autoencoder()

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# 7. Train the Autoencoder
EPOCHS = 100

print("=" * 55)
print("       SENSE-X DEEP LEARNING AUTOENCODER")
print("=" * 55)

print("\nTraining started...")

for epoch in range(EPOCHS):

    model.train()

    optimizer.zero_grad()

    output = model(X_train)

    loss = criterion(output, X_train)

    loss.backward()

    optimizer.step()

    if (epoch + 1) % 20 == 0:
        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Loss: {loss.item():.6f}"
        )

print("\nAutoencoder training completed!")

# 8. Calculate validation reconstruction errors
model.eval()

with torch.no_grad():

    val_output = model(X_val)

    val_errors = torch.mean(
        (X_val - val_output) ** 2,
        dim=1
    ).numpy()

# 9. Set anomaly threshold
threshold = np.percentile(val_errors, 99)

print("\nReconstruction Error Threshold:", threshold)

# 10. Prepare all sensor readings
X_all = scaler.transform(df[features].values)

X_all = torch.tensor(
    X_all,
    dtype=torch.float32
)

# 11. Detect anomalies
with torch.no_grad():

    reconstructed = model(X_all)

    errors = torch.mean(
        (X_all - reconstructed) ** 2,
        dim=1
    ).numpy()

df["reconstruction_error"] = errors

df["autoencoder_anomaly"] = (
    df["reconstruction_error"] > threshold
).astype(int)

# 12. Evaluate results
actual = (df["condition"] != 0).astype(int)

predicted = df["autoencoder_anomaly"]

print("\nAUTOENCODER DETECTION RESULTS")
print("-" * 55)

print(
    df["autoencoder_anomaly"]
    .value_counts()
    .rename({0: "Normal", 1: "Anomaly"})
)

print("\nMODEL EVALUATION")
print("-" * 55)

print(classification_report(
    actual,
    predicted,
    target_names=["Normal", "Abnormal"],
    zero_division=0
))

print("\nCONFUSION MATRIX")
print(confusion_matrix(actual, predicted))

# 13. Save trained model and scaler
torch.save(
    model.state_dict(),
    "sensex_autoencoder.pth"
)

joblib.dump(
    scaler,
    "sensex_scaler.pkl"
)

# 14. Save detection results
df.to_csv(
    "data/autoencoder_results.csv",
    index=False
)

print("\nSaved files:")
print("1. sensex_autoencoder.pth")
print("2. sensex_scaler.pkl")
print("3. data/autoencoder_results.csv")

print("\nSENSE-X AUTOENCODER COMPLETED!")
print("=" * 55)
joblib.dump(float(threshold), "sensex_threshold.pkl")
print("Autoencoder threshold saved successfully!")