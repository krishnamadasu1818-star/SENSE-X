
# ⚙️ SENSE-X
### An AI That Learns When Something Is About to Go Wrong

An intelligent industrial machine monitoring system
combining Machine Learning, Deep Learning, Explainable AI,
and real-time anomaly detection.

## 🎯 Project Motivation

Traditional machine monitoring systems often identify
problems after abnormal conditions occur.

SENSE-X explores how artificial intelligence can identify
developing machine abnormalities, generate early warnings,
and explain the sensor patterns behind its predictions.

## 🚀 Key Features

- Hybrid AI anomaly detection
- Real-time machine sensor simulation
- Deep Learning Autoencoder
- Explainable AI with sensor-level attribution
- Industrial fault classification
- Early-warning lead-time analysis
- Machine health index
- Interactive industrial dashboard
- Downloadable alert reports
- Real-world industrial dataset evaluation

## 🧠 AI Models

| Model | Purpose |
|---|---|
| Isolation Forest | Unsupervised anomaly detection |
| Autoencoder | Deep learning anomaly detection |
| Random Forest | Supervised industrial fault classification |

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Simulated Machine Sensors] --> B[Data Preprocessing]
    B --> C[Isolation Forest]
    B --> D[Autoencoder]
    C --> E[Hybrid AI Engine]
    D --> E
    D --> F[Explainable AI]
    E --> G[Early Warning Analysis]
    H[Industrial Dataset] --> I[Feature Engineering]
    I --> J[Random Forest]
    J --> K[Model Evaluation]
    F --> L[SENSE-X Dashboard]
    G --> L
    K --> L
```

## 📡 Simulated Sensor Parameters

- Temperature
- Vibration
- Motor speed
- Sound
- Power consumption

## 🖥️ Dashboard Features

1. AI Command Center
2. Sensor Analytics
3. Live Machine Monitoring
4. Explainable AI
5. Early Warning Intelligence
6. Model Performance
7. Alert Center
8. Project Overview

## 🛠️ Technology Stack

- Python
- NumPy
- Pandas
- Scikit-learn
- PyTorch
- Streamlit
- Plotly
- Matplotlib
- Git and GitHub

## 📊 Real-World Dataset

Condition Monitoring of Hydraulic Systems

Source: UCI Machine Learning Repository

- 2,205 operating cycles
- Five selected sensor channels
- Ten engineered statistical features
- Real experimental machine condition labels

Dataset creators:
Helwig, Pignanelli and Schütze.

License: CC BY 4.0

Dataset:
https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems

## 📈 Model Evaluation

The real-world classification experiment evaluates:

- Accuracy
- Balanced Accuracy
- Precision
- Recall
- F1 Score
- Macro F1 Score
- Confusion Matrix
- Feature Importance

Early-warning experiments evaluate:

- Warning lead time
- False alert rate
- Critical alert readings

## 📸 Dashboard Screenshots

### AI Command Center

![Command Center](screenshots/overview.png)

### Live Machine Monitoring

![Live Monitor](screenshots/live_monitor.png)

### Explainable AI

![Explainable AI](screenshots/explainable_ai.png)

### Model Performance

![Model Performance](screenshots/model_performance.png)

## ⚙️ Installation

Clone this repository and open the project folder.

Create a virtual environment:

```powershell
python -m venv venv
```

Install dependencies:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

Launch the Command Center:

```powershell
.\venv\Scripts\python.exe -m streamlit run sensex_app.py --server.port 8501
```

Launch the Live Monitor in another terminal:

```powershell
.\venv\Scripts\python.exe -m streamlit run live_monitor.py --server.port 8503
```

## 🔬 Limitations

- Live machine monitoring uses simulated sensor readings.
- Early-warning analysis uses simulated degradation events.
- The industrial dataset is highly imbalanced.
- Random cycle splitting may inflate evaluation performance.
- Sensor attribution does not establish physical root causes.
- The health index is a heuristic, not a failure probability.
- Independent real-world failure forecasting is not established.

## 🔮 Future Enhancements

- Physical IoT sensor integration
- Remaining useful life prediction
- Multivariate time-series forecasting
- Automated model retraining
- Multi-machine monitoring
- Cloud-based deployment
- Industrial digital twin integration

## 👨‍💻 Author

Developed by Praneeth krishna

Machine Learning | Deep Learning | Artificial Intelligence

---

SENSE-X — Detect. Explain. Warn.
