# ==========================================
# PROJECT: SENSE-X
# STEP 3: SENSOR DATA VISUALIZATION
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt

# Load generated dataset
df = pd.read_csv("data/machine_data.csv")

print("SENSE-X SENSOR DATA VISUALIZATION")
print("---------------------------------")
print("Dataset loaded successfully!")
print("Total readings:", len(df))

# List of sensors
sensors = [
    "temperature",
    "vibration",
    "rpm",
    "sound",
    "power"
]

# Plot each sensor
for sensor in sensors:

    plt.figure(figsize=(10, 4))

    plt.plot(
        df["time"],
        df[sensor],
        label=sensor.upper()
    )

    # Mark gradual degradation and sudden fault
    plt.axvline(
        x=2200,
        color="orange",
        linestyle="--",
        label="Degradation starts"
    )

    plt.axvspan(
        2700,
        2750,
        color="red",
        alpha=0.2,
        label="Sudden fault"
    )

    plt.title(sensor.upper() + " Monitoring")
    plt.xlabel("Time / Reading Number")
    plt.ylabel(sensor.capitalize())

    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.show()

print("\nAll sensor graphs displayed successfully!")