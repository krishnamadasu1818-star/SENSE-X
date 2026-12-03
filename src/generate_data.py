
# ==================================================
# PROJECT: SENSE-X
# STEP 2: VIRTUAL ELECTRIC MOTOR SIMULATOR
# ==================================================

import numpy as np
import pandas as pd
import os

# Set random seed for reproducible results
np.random.seed(42)

# Number of sensor readings
TOTAL_READINGS = 3000

# Generate time values
time = np.arange(TOTAL_READINGS)

# ==================================================
# 1. GENERATE NORMAL MOTOR READINGS
# ==================================================

temperature = 45 + np.random.normal(0, 1, TOTAL_READINGS)

vibration = 2.0 + np.random.normal(0, 0.15, TOTAL_READINGS)

rpm = 1500 + np.random.normal(0, 10, TOTAL_READINGS)

sound = 40 + np.random.normal(0, 2, TOTAL_READINGS)

power = 2.5 + np.random.normal(0, 0.08, TOTAL_READINGS)

# ==================================================
# 2. SIMULATE GRADUAL MACHINE DEGRADATION
# Starting from reading 2200
# ==================================================

temperature[2200:] += np.linspace(0, 12, 800)

vibration[2200:] += np.linspace(0, 2.5, 800)

rpm[2200:] -= np.linspace(0, 120, 800)

sound[2200:] += np.linspace(0, 12, 800)

power[2200:] += np.linspace(0, 0.7, 800)

# ==================================================
# 3. SIMULATE A SUDDEN MACHINE FAULT
# ==================================================

temperature[2700:2750] += 15

vibration[2700:2750] += 3

sound[2700:2750] += 15

rpm[2700:2750] -= 200

power[2700:2750] += 1.0

# ==================================================
# 4. CREATE CONDITION LABELS
# 0 = Normal
# 1 = Gradual degradation
# 2 = Sudden fault
# ==================================================

condition = np.zeros(TOTAL_READINGS, dtype=int)

condition[2200:] = 1

condition[2700:2750] = 2

# ==================================================
# 5. CREATE DATAFRAME
# ==================================================

data = pd.DataFrame({

    "time": time,

    "temperature": temperature,

    "vibration": vibration,

    "rpm": rpm,

    "sound": sound,

    "power": power,

    "condition": condition

})

# ==================================================
# 6. SAVE DATASET
# ==================================================

os.makedirs("data", exist_ok=True)

data.to_csv(
    "data/machine_data.csv",
    index=False
)

# ==================================================
# 7. DISPLAY RESULTS
# ==================================================

print("=" * 55)

print("       SENSE-X VIRTUAL MOTOR SIMULATOR")

print("=" * 55)

print("\nMotor simulation completed successfully!")

print("\nTotal sensor readings:", TOTAL_READINGS)

print("\nGenerated sensor details:")

print(data.head(10).to_string(index=False))

print("\nCondition distribution:")

print(data["condition"].value_counts().sort_index())

print("\nDataset saved at: data/machine_data.csv")

print("\nSENSE-X MOTOR SIMULATION FINISHED!")

print("=" * 55)
