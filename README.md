
# CloudGraph AI

### Predictive Cloud Cost Cascade Detection and Prevention Using Graph Neural Networks and Machine Learning

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-blue)
![Version](https://img.shields.io/badge/Version-3.0-green)
![Status](https://img.shields.io/badge/Status-Research_Prototype-orange)

## Project Overview

CloudGraph AI is a predictive cloud intelligence framework designed to identify cascading faults across interconnected cloud services, estimate their financial impact, and simulate preventive actions.

The system integrates Graph Neural Networks (GNNs), machine learning, dependency-aware feature engineering, and cost forecasting within an interactive Streamlit dashboard.

The objective is to support proactive cloud cost management by identifying potential service disruptions before they propagate across the infrastructure.

![Cloud Intelligence](screenshots/cloud_intelligence.png)

## Performance Highlights

| Performance Indicator | Result |
|---|---:|
| Independent test observations | 44,000 |
| Anomaly detection accuracy | 98.84% |
| Cascade prediction accuracy | 98.93% |
| Cascade prediction F1 score | 68.80% |
| Root cause identification accuracy | 84.03% |
| Four-hour cascade-risk forecasting improvement | 32.86% |
| Simulated cost reduction in demonstration scenario | 15% |

All performance metrics are based on independent synthetic evaluation.

## Problem Statement

Cloud services are interconnected. A fault originating in one service can affect multiple dependent services, resulting in increased latency, resource consumption, and operational costs.

CloudGraph AI investigates how these cascading effects can be predicted and their potential financial impact estimated before further propagation occurs.

## Key Features

- Cloud service dependency graph visualization
- Machine learning-based anomaly detection
- GNN-based cascading fault prediction
- Probable root cause identification
- Service-level fault timing estimation
- Four-hour cloud cost forecasting
- Interactive preventive action simulation
- Recovery effectiveness sensitivity analysis
- Independent model performance evaluation
- Interactive Streamlit dashboard

## Project Contribution

The project integrates dependency-aware cascade prediction, service-level fault timing, financial impact forecasting, and preventive action simulation into a unified research framework.

Its primary contribution is connecting operational fault prediction with potential financial consequences rather than treating them as separate analytical problems.

The framework addresses four key questions:

1. Which cloud service is currently experiencing abnormal behavior?
2. Which dependent services are likely to be affected next?
3. When could the cascading impact occur, and what could it cost?
4. How much potential excess cost could be avoided through preventive intervention?

## System Architecture

```mermaid
flowchart TD
    A[Synthetic Cloud Metrics] --> B[Data Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Cloud Dependency Graph]
    C --> E[Anomaly Detection]
    D --> F[GNN Cascade Prediction]
    C --> G[Root Cause Identification]
    C --> H[Fault Timing Estimation]
    C --> I[Cost Forecasting]
    E --> J[Integrated Intelligence System]
    F --> J
    G --> J
    H --> J
    I --> J
    J --> K[Preventive Action Simulator]
    J --> L[Streamlit Dashboard]
    K --> L
```

## Cloud Service Dependency Graph

```mermaid
flowchart TD
    A[Database] --> D[Application Server]
    B[Cache] --> D
    C[Storage] --> D
    D --> E[API Gateway]
```

The directed edges represent potential fault propagation between dependent cloud services.

The Graph Neural Network uses the graph structure and node features to learn dependency-aware patterns associated with cascading faults.

## Dataset

The project uses synthetically generated cloud monitoring data.

### Cloud Services

- Database
- Cache
- Storage
- Application Server
- API Gateway

### Primary Features

- CPU utilization
- Request volume
- Response latency
- Operational cost

### Engineered Features

- Historical lag features
- Temporal changes
- Rolling statistical features
- Upstream dependency features
- Relative service metrics
- Service identity encoding

### Independent Test Dataset

| Parameter | Value |
|---|---:|
| Independent scenarios | 200 |
| Test observations | 44,000 |
| Graph snapshots | 8,800 |
| Cloud services | 5 |
| Prediction horizon | 4 hours |

Independent evaluation was performed without retraining the models, modifying thresholds, or fitting new scalers.

## Final Model Performance

### Anomaly Detection and Cascade Prediction

| Metric | Anomaly Detection | Cascade Prediction |
|---|---:|---:|
| Accuracy | 98.84% | 98.93% |
| Precision | 91.30% | 70.82% |
| Recall | 85.38% | 66.88% |
| F1 Score | 88.24% | 68.80% |

### Cascade Prediction Confusion Matrix

| Actual / Predicted | No Cascade Risk | Cascade Risk |
|---|---:|---:|
| No Cascade Risk | 43,014 | 213 |
| Cascade Risk | 256 | 517 |

The model correctly identified 517 out of 773 actual cascade-risk observations.

Due to class imbalance, accuracy alone is insufficient for evaluating cascade prediction. An always-negative baseline would achieve approximately 98.24% accuracy without identifying any cascade risks.

Precision, recall, and F1 score therefore provide important additional measures of model performance.

### Root Cause Identification

| Metric | Result |
|---|---:|
| Root cause accuracy | 84.03% |
| No-root false alarm rate | 2.46% |

### Fault Timing Estimation

| Metric | Result |
|---|---:|
| Detected-case timing MAE | 0.884 hours |
| Average detected-case timing error | Approximately 53 minutes |
| End-to-end exact timing accuracy | 18.76% |
| End-to-end accuracy within one hour | 56.02% |

The end-to-end timing metrics also account for missed cascade warnings.

### Cost Forecasting

The cost forecasting model is evaluated against a persistence baseline, which assumes that the current operational cost remains unchanged in future hours.

| Metric | Result |
|---|---:|
| Persistence baseline MAE | $0.2503 |
| Proposed model MAE | $0.2169 |
| RMSE | $0.3237 |
| R-squared | 0.8275 |
| Overall MAE improvement | 13.33% |

### Cost Forecasting During Cascade Risk

| Forecast Horizon | Baseline MAE | Model MAE | Improvement |
|---|---:|---:|---:|
| 1 Hour | $0.3698 | $0.3240 | 12.40% |
| 2 Hours | $0.5952 | $0.4581 | 23.02% |
| 3 Hours | $0.8204 | $0.5620 | 31.49% |
| 4 Hours | $1.0258 | $0.6887 | 32.86% |

The model demonstrates increasing forecasting error reduction relative to the persistence baseline at longer horizons during cascade-risk conditions.

![Model Evaluation](screenshots/model_evaluation.png)

![Root Cause and Cascade Analysis](screenshots/root%26cascade.png)

## Demonstration Scenario

**Scenario ID:** 10155

**Current Hour:** 20

| Cloud Service | Predicted Status | Estimated Impact |
|---|---|---|
| Storage | Probable root cause | Already affected |
| Application Server | Future cascade risk | 2 hours |
| API Gateway | Future cascade risk | 3 hours |
| Database | No warning | Not applicable |
| Cache | No warning | Not applicable |

The system identifies Storage as the probable source of the fault and predicts potential propagation to the Application Server and API Gateway.

## Preventive Action Simulation

The system recommends inspecting Storage latency, I/O bottlenecks, and unnecessary read/write operations.

The simulator estimates the potential financial impact of preventive intervention under different recovery assumptions.

| Parameter | Result |
|---|---:|
| Current hourly cost | $13.64 |
| Four-hour predicted cost | $57.02 |
| Assumed recovery effectiveness | 75% |
| Cost after simulated intervention | $48.47 |
| Potential savings | $8.55 |
| Simulated cost reduction | 15% |

### Recovery Sensitivity Analysis

| Recovery Effectiveness | Cost After Intervention | Potential Savings |
|---|---:|---:|
| 0% | $57.02 | $0.00 |
| 25% | $54.17 | $2.85 |
| 50% | $51.32 | $5.70 |
| 75% | $48.47 | $8.55 |
| 100% | $45.62 | $11.40 |

The estimated savings are hypothetical and depend on the assumed recovery effectiveness. They do not represent verified savings from real cloud infrastructure.

## Dashboard Screenshots

### 1. Cloud Intelligence

Visualizes the cloud service dependency graph, current service conditions, and probable root cause.

![Cloud Intelligence](screenshots/cloud_intelligence.png)

### 2. Predictive Alerts

Displays predicted cascading faults, affected services, model scores, and estimated impact timing.

![Predictive Alerts](screenshots/predictive_alerts.png)

### 3. Cost Forecasting

Displays predicted cloud operational costs over the next four hours.

![Cost Forecasting](screenshots/cost_forecasting.png)

### 4. Individual Service Forecast

Provides service-level cost forecasting for detailed financial analysis.

![Individual Service Forecast](screenshots/individual_forecast.png)

### 5. Preventive Action Simulator

Estimates potential cost savings under user-selected recovery assumptions.

![Preventive Action Simulator](screenshots/preventive_action_simulator.png)

### 6. Recovery Sensitivity Analysis

Illustrates how different recovery effectiveness assumptions influence potential financial savings.

![Recovery Sensitivity Analysis](screenshots/recovery_sensitive.png)

### 7. Model Evaluation

Presents independent model evaluation metrics.

![Model Evaluation](screenshots/model_evaluation.png)

### 8. Root Cause and Cascade Analysis

Displays analytical results associated with root cause identification and cascading fault prediction.

![Root Cause and Cascade Analysis](screenshots/root%26cascade.png)

### 9. Model Evolution Graphs

Visualizes model development and evaluation results.

![Evolution Graphs](screenshots/evolution_graphs.png)

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| Pandas | Data processing |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning |
| PyTorch | Deep learning |
| PyTorch Geometric | Graph Neural Networks |
| NetworkX | Graph representation |
| Matplotlib | Performance visualization |
| Streamlit | Interactive dashboard |
| Git LFS | Large model file management |

## Repository Structure

```text
CloudGraphAI/
│
├── data/
│   ├── Synthetic datasets
│   ├── Preprocessed datasets
│   ├── Trained models
│   └── Evaluation results
│
├── experiments/
│   ├── v3/
│   ├── v3_frozen/
│   └── independent_test/
│
├── screenshots/
│   └── Dashboard visualizations
│
├── app_v3.py
├── generate_realistic_data.py
├── generate_independent_test.py
├── preprocess_realistic_data.py
├── preprocess_independent_test.py
├── enhance_realistic_features.py
├── enhance_independent_features.py
├── train_anomaly_detector_v3.py
├── train_gnn_v3.py
├── train_root_cause_v3.py
├── train_fault_timing_v3.py
├── evaluate_independent_detector.py
├── evaluate_independent_gnn.py
├── evaluate_independent_root_cause.py
├── evaluate_independent_timing.py
├── evaluate_independent_cost.py
├── evaluate_independent_operational.py
├── requirements.txt
├── .gitignore
├── .gitattributes
└── README.md
```

The structure above highlights the principal files and directories. Additional development and evaluation scripts are retained in the project.

## Installation

### Prerequisites

- Python
- Git
- Git LFS

### Step 1: Clone the Repository

```bash
git lfs install
git clone https://github.com/niranjanamarapu/CloudGraphAI.git
cd CloudGraphAI
git lfs pull
```

### Step 2: Create a Virtual Environment

For Windows:

```powershell
python -m venv venv
```

### Step 3: Install Dependencies

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Step 4: Launch the Dashboard

```powershell
.\venv\Scripts\python.exe -m streamlit run app_v3.py
```

### Step 5: Open the Application

Open the following address in your browser:

http://localhost:8501

The dashboard replays saved independent model predictions for interactive analysis. It does not require a live cloud connection or paid cloud API.

## Limitations

- The framework is evaluated using synthetic cloud monitoring data.
- Real-world cloud infrastructure validation is pending.
- Cascade prediction performance is affected by class imbalance.
- Some cascade-risk observations remain undetected.
- Fault timing estimation is not always exact.
- Model scores are not calibrated probabilities.
- Preventive action savings are simulated rather than measured.
- The current framework is a research prototype and is not production-ready.

## Future Scope

- Integration with real-world cloud monitoring platforms
- Dynamic cloud dependency graph construction
- Improved cascade prediction recall
- Enhanced fault timing estimation
- Real-time inference and alert generation
- Integration with cloud cost management platforms
- Validation of preventive actions using actual cloud infrastructure

## Project Status

| Component | Status |
|---|---|
| Synthetic dataset generation | Completed |
| Data preprocessing | Completed |
| Feature engineering | Completed |
| Cloud dependency graph | Completed |
| Anomaly detection | Completed |
| GNN cascade prediction | Completed |
| Root cause identification | Completed |
| Fault timing estimation | Completed |
| Cost forecasting | Completed |
| Preventive action simulation | Completed |
| Independent synthetic evaluation | Completed |
| Streamlit dashboard | Completed |
| Real-world cloud validation | Future Work |

## Conclusion

CloudGraph AI demonstrates the potential of combining graph-based machine learning and financial forecasting for proactive cloud intelligence.

The framework connects anomaly detection, cascading fault prediction, root cause identification, fault timing estimation, and cost forecasting within a unified analytical dashboard.

Independent synthetic evaluation demonstrates a 32.86% reduction in four-hour forecasting error during cascade-risk conditions compared with the persistence baseline.

The preventive action simulator further demonstrates how operational predictions can be translated into hypothetical financial impact estimates, supporting proactive cloud cost management research.

## Author

**Niranjan A**

---

CloudGraph AI | Graph Neural Networks | Machine Learning | Cloud Intelligence | Predictive Analytics | FinOps
