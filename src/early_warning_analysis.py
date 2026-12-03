
# ==========================================
# PROJECT: SENSE-X
# STEP 15: EARLY WARNING PERFORMANCE
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# 1. Load hybrid AI results

df = pd.read_csv(
    ROOT / "data/hybrid_results.csv"
)

df = df.sort_values("time").reset_index(drop=True)

print("=" * 60)
print("SENSE-X EARLY WARNING ANALYSIS")
print("=" * 60)

# 2. Simulated event boundaries

DEGRADATION_START = 2200
FAULT_START = 2700

# 3. Separate operating periods

healthy = df[
    df["time"] < DEGRADATION_START
]

degradation = df[
    (df["time"] >= DEGRADATION_START) &
    (df["time"] < FAULT_START)
]

# 4. Identify critical warnings

warnings = degradation[
    degradation["final_status"]
    == "CRITICAL WARNING"
]

# 5. Calculate warning lead time

first_warning = None
lead_time = None

print("\nEARLY WARNING PERFORMANCE")
print("-" * 60)

print("Degradation starts:", DEGRADATION_START)
print("Severe fault starts:", FAULT_START)

if not warnings.empty:

    first_warning = int(
        warnings.iloc[0]["time"]
    )

    lead_time = FAULT_START - first_warning

    print("First critical warning:", first_warning)

    print("Warning lead time:", lead_time, "readings")

    print("RESULT: Early warning detected!")

else:

    print("No critical warning before severe fault.")

# 6. Calculate healthy-period false alerts

false_alerts = healthy[
    healthy["final_status"] != "NORMAL"
]

false_critical = healthy[
    healthy["final_status"]
    == "CRITICAL WARNING"
]

false_alert_rate = (
    len(false_alerts) / len(healthy)
    if len(healthy) > 0 else 0
)

print("\nFALSE ALERT ANALYSIS")
print("-" * 60)

print("Healthy-period readings:", len(healthy))

print("False alert readings:", len(false_alerts))

print("False critical readings:", len(false_critical))

print(
    f"False alert rate: {false_alert_rate * 100:.2f}%"
)

# 7. Convert status into numeric severity

severity_map = {
    "NORMAL": 0,
    "WATCH": 1,
    "HIGH ALERT": 2,
    "CRITICAL WARNING": 3
}

df["risk_level"] = df["final_status"].map(
    severity_map
)

# 8. Create early warning graph

plt.figure(figsize=(14, 6))

plt.step(
    df["time"],
    df["risk_level"],
    where="post",
    color="royalblue",
    label="AI Risk Level"
)

plt.axvline(
    DEGRADATION_START,
    color="orange",
    linestyle="--",
    label="Degradation Start"
)

plt.axvline(
    FAULT_START,
    color="red",
    linestyle="--",
    label="Severe Fault Start"
)

if first_warning is not None:

    plt.axvline(
        first_warning,
        color="green",
        linestyle="--",
        label="First Critical Warning"
    )

    plt.axvspan(
        first_warning,
        FAULT_START,
        color="green",
        alpha=0.12
    )

plt.yticks(
    [0, 1, 2, 3],
    [
        "NORMAL",
        "WATCH",
        "HIGH ALERT",
        "CRITICAL WARNING"
    ]
)

plt.title("SENSE-X Early Warning Performance")

plt.xlabel("Machine Reading Number")

plt.ylabel("AI Risk Level")

plt.legend()

plt.grid(alpha=0.2)

plt.tight_layout()

# 9. Save graph

output = ROOT / "data/early_warning_graph.png"

plt.savefig(output, dpi=200)

print("\nGraph saved:", output)

# 10. Save performance report

report = pd.DataFrame([{
    "degradation_start": DEGRADATION_START,
    "fault_start": FAULT_START,
    "first_critical_warning": first_warning,
    "lead_time_readings": lead_time,
    "early_warning_detected": first_warning is not None,
    "healthy_readings": len(healthy),
    "false_alerts": len(false_alerts),
    "false_critical_alerts": len(false_critical),
    "false_alert_rate_percent": false_alert_rate * 100
}])

report.to_csv(
    ROOT / "data/early_warning_performance.csv",
    index=False
)

print("Performance report saved successfully!")

print("\nSENSE-X EARLY WARNING ANALYSIS COMPLETED!")

print("=" * 60)

plt.show()
