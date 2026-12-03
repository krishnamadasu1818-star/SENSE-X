
# ==========================================
# PROJECT: SENSE-X
# STEP 13: EXPLAINABLE AI ENGINE
# ==========================================

import numpy as np
import pandas as pd
import torch


FEATURES = [
    "temperature",
    "vibration",
    "rpm",
    "sound",
    "power"
]


# Suggested inspection actions
RECOMMENDATIONS = {
    "temperature":
        "Inspect the cooling system and motor load.",

    "vibration":
        "Inspect bearings, alignment and mounting.",

    "rpm":
        "Inspect motor speed control and mechanical load.",

    "sound":
        "Inspect for unusual friction or loose components.",

    "power":
        "Inspect electrical supply and motor load."
}


# Explain Autoencoder predictions
def explain_prediction(
    reading,
    scaler,
    autoencoder
):

    # 1. Standardize sensor readings
    scaled = scaler.transform(
        reading[FEATURES].values
    )

    tensor = torch.tensor(
        scaled,
        dtype=torch.float32
    )

    # 2. Reconstruct sensor readings
    autoencoder.eval()

    with torch.no_grad():

        reconstructed = autoencoder(tensor)

        errors = (
            (tensor - reconstructed) ** 2
        ).cpu().numpy()[0]

    # 3. Calculate total reconstruction error
    total_error = float(np.sum(errors))

    # 4. Calculate percentage contribution
    if total_error > 0:

        contributions = (
            errors / total_error
        ) * 100

    else:

        contributions = np.zeros(len(FEATURES))

    # 5. Create explanation table
    explanation = pd.DataFrame({

        "Sensor": FEATURES,

        "Sensor Value": reading[
            FEATURES
        ].iloc[0].values,

        "Reconstruction Error": errors,

        "Contribution (%)": contributions

    })

    # 6. Rank sensors by contribution
    explanation = explanation.sort_values(
        by="Reconstruction Error",
        ascending=False
    ).reset_index(drop=True)

    # 7. Identify dominant sensor
    dominant_sensor = explanation.iloc[0]["Sensor"]

    # 8. Generate inspection suggestion
    recommendation = RECOMMENDATIONS[
        dominant_sensor
    ]

    return (
        explanation,
        dominant_sensor,
        recommendation
    )
