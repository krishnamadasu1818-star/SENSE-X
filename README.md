
# ⚙️ SENSE-X

### An AI That Learns When Something Is About to Go Wrong

![Python](https://img.shields.io/badge/Python-3.13-blue)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-DeepLearning-red)
![Streamlit](https://img.shields.io/badge/Streamlit-Deployed-green)
![Version](https://img.shields.io/badge/Version-3.0-purple)

## 🚀 Live Application

[Launch SENSE-X AI Dashboard](https://sense-xgit-l2sgaxexdek4y7waqnhz9y.streamlit.app/)

## 📌 Project Overview

SENSE-X is a hybrid artificial intelligence research
prototype designed to detect abnormal industrial machine
behaviour and generate early warnings.

It combines machine learning, deep learning, explainable
AI and interactive sensor simulation within a unified
cloud-deployed application.

## 🎯 Problem Statement

Unexpected machine failures can cause production
downtime, financial losses and maintenance challenges.

SENSE-X explores how AI-based anomaly detection can
support proactive machine monitoring and maintenance.

## ✨ Key Features

- Hybrid AI anomaly detection
- Isolation Forest
- Deep Learning Autoencoder
- Random Forest classification
- Real-time simulated sensor monitoring
- Persistent early-warning mechanism
- Explainable AI
- Interactive fault simulation
- Machine health index
- Downloadable alert reports
- Cloud-deployed dashboard

## 🧠 System Architecture

```mermaid
flowchart TD
    A[Sensor Data] --> B[Data Preprocessing]
    B --> C[Isolation Forest]
    B --> D[Autoencoder]
    C --> E[Hybrid AI Engine]
    D --> E
    D --> F[Explainable AI]
    E --> G[Persistent Early Warning]
    G --> H[Streamlit Dashboard]
    F --> H
    I[UCI Hydraulic Dataset] --> J[Random Forest]
    J --> H
```

## 📊 Project Highlights

| Parameter | Value |
|---|---|
| Synthetic sensor readings | 3,000 |
| Real-world operating cycles | 2,205 |
| AI algorithms | 3 |
| Simulated sensor parameters | 5 |
| Dashboard pages | 8 |
| Simulation modes | 4 |
| Application version | 3.0 |

## ⚙️ Monitored Sensors

- Temperature
- Vibration
- Motor Speed (RPM)
- Sound
- Power Consumption

## 🚨 Machine Alert Levels

| Status | Description |
|---|---|
| NORMAL | Neither model detects an anomaly |
| WATCH | One model detects an anomaly |
| HIGH ALERT | Both models detect an anomaly |
| CRITICAL WARNING | Persistent high alerts |

## 🖥️ Dashboard Modules

1. Overview
2. Sensor Analytics
3. Live Monitoring
4. Explainable AI
5. Early Warning
6. Model Performance
7. Alert Center
8. About Project

## 📸 Application Screenshots

### AI Command Center

![Overview](screenshots/overview.png)

### Live Monitoring

![Live Monitoring](screenshots/live_monitor.png)

### Explainable AI

![Explainable AI](screenshots/explainable_ai.png)

### Model Performance

![Model Performance](screenshots/model_performance.png)

## 🛠️ Technology Stack

- Python
- NumPy
- Pandas
- Scikit-learn
- PyTorch
- Plotly
- Matplotlib
- Streamlit
- Git and GitHub

## 💻 Local Installation

Clone the repository:

```bash
git clone https://github.com/krishnamadasu1818-star/praneeth-krishna.git
cd praneeth-krishna
```

Create a virtual environment:

```powershell
python -m venv venv
```

Install dependencies on Windows:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

Launch the application:

```powershell
.\venv\Scripts\python.exe -m streamlit run sensex_app.py
```

## 📚 Real-World Dataset

UCI Condition Monitoring of Hydraulic Systems.

Dataset creators: Helwig, Pignanelli and Schutze.

License: CC BY 4.0.

[Original Dataset](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems)

## ⚠️ Research Limitations

- Live monitoring uses simulated sensor readings.
- The machine health index is heuristic.
- The real-world dataset is highly imbalanced.
- Random cycle splitting may overestimate model
  generalization.
- Independent real-world failure forecasting has
  not yet been established.
- Explainable AI contributions do not establish
  physical root causes.

## 🔮 Future Enhancements

- Physical IoT sensor integration
- MQTT-based data streaming
- Remaining Useful Life estimation
- Independent machine validation
- Time-series forecasting
- Automated maintenance notifications
- Industrial edge deployment

## 🌐 Deployment

Deployed using Streamlit Community Cloud.

[Try SENSE-X Live](https://sense-xgit-l2sgaxexdek4y7waqnhz9y.streamlit.app/)

---

SENSE-X | Hybrid AI for Intelligent Machine Monitoring
