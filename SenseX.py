
# ==========================================
# PROJECT: SENSE-X
# AI-Based Predictive Machine Monitoring
# ==========================================

import sys
import platform
from datetime import datetime


def display_header():
    print("=" * 50)
    print("              WELCOME TO SENSE-X")
    print("=" * 50)


def check_environment():
    print("\nSYSTEM INFORMATION")
    print("-" * 50)

    print("Python Version :", sys.version.split()[0])
    print("Operating System:", platform.system())
    print("Start Time     :", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))


def initialize_system():
    print("\nINITIALIZING SENSE-X")
    print("-" * 50)

    components = [
        "Sensor Monitoring",
        "Data Processing",
        "Machine Learning",
        "Anomaly Detection",
        "Dashboard"
    ]

    for component in components:
        print(f"{component:<25}: READY")


def main():
    display_header()
    check_environment()
    initialize_system()

    print("\n" + "=" * 50)
    print("SENSE-X INITIALIZATION COMPLETED SUCCESSFULLY!")
    print("=" * 50)

    print("\nNext Mission:")
    print("Create a virtual machine and generate sensor data.")


if __name__ == "__main__":
    main()
