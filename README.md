# CloudGraph AI

### Dynamic Cloud Defect Detection and Predictive Cascade Intelligence Using Graph Neural Networks

**Latest Version: V4.3**
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-blue)
![Architecture](https://img.shields.io/badge/Architecture-GATv2%20%2B%20GRU-purple)
![Version](https://img.shields.io/badge/Version-4.3-green)
![Status](https://img.shields.io/badge/Status-Research_Prototype-orange)

---

## Project Overview

CloudGraph AI V4.3 is a research prototype for current multi-label cloud defect detection and future cascade prediction using GATv2 and GRU. It models variable-size directed service dependency graphs and evaluates generalization across synthetic cloud architectures. The original V3.0 cost intelligence implementation is documented separately below.

## V4.3 Key Features

- Variable-size graphs with 5–100 services and 96 distinct service counts.
- Five topology families: chain, tree, star, random and hybrid.
- Architectural ablation against graph-free neural models.
- Independent synthetic evaluation, scalability and unseen-architecture analysis.
- Streamlit dashboard displaying saved evaluation results.

## 2. Research Objectives

- Establish the contribution of graph-based learning
  through architectural ablation.
- Remove the fixed five-service architecture limitation.
- Support heterogeneous cloud dependency topologies.
- Evaluate generalization to unseen architectures.
- Measure computational scalability.
- Predict cascading defects using historical telemetry
  and service dependency relationships.


## 3. System Architecture

```mermaid
flowchart TD
    A[Dynamic Cloud Scenario Generation] --> B[Variable-Size Dependency Graphs]
    A --> C[Synthetic Operational Telemetry]
    B --> D[Graph and Temporal Dataset]
    C --> D
    D --> E[Feature Preprocessing]
    E --> F[GATv2 Spatial Learning]
    F --> G[GRU Temporal Learning]
    G --> H[Current Defect Detection]
    G --> I[Future Cascade Prediction]
    H --> J[Independent Evaluation]
    I --> J
    J --> K[Cloud Intelligence Dashboard]
```

## 4. Dynamic Dataset

| Property | Value |
|---|---:|
| Total scenarios | 480 |
| Service counts | 5–100 |
| Unique graph sizes | 96 |
| Input features | 16 |
| Historical window | 6 hours |
| Defect categories | 6 |

Defects include corrupted payload, high latency, request overload, service failure, stale data and resource exhaustion. Hybrid topology is excluded from training and validation.

## 5. Architectural Ablation — Validation Results

| Model | Parameters | Current F1 | Current AP | Future F1 | Future AP |
|---|---:|---:|---:|---:|---:|
| MLP | 10,156 | 55.49% | 55.26% | 5.39% | 2.34% |
| GRU | 35,116 | 56.67% | 55.69% | 5.93% | 2.38% |
| GATv2 | 27,308 | 58.39% | 58.74% | 42.83% | 33.84% |
| GATv2 + GRU | 52,268 | 60.12% | 60.82% | 42.91% | 32.77% |

Graph-based models outperform graph-free models on this single-seed fixed-architecture validation benchmark. The incremental benefit of GRU over GATv2 is inconclusive. These are not independent dynamic-graph test results.

## 6. Independent Dynamic Model Evaluation

| Property | Value |
|---|---:|
| Held-out scenarios | 100 |
| Graph sequences | 3,900 |
| Service observations | 212,706 |
| Current positive labels | 15,400 |
| Future positive labels | 13,548 |
| Model parameters | 14,060 |
| Mean batched forward time per graph | 0.694 ms |

| Metric | Current detection | Future prediction |
|---|---:|---:|
| Accuracy | 99.28% | 98.92% |
| Precision | 78.99% | 50.58% |
| Recall | 54.10% | 40.63% |
| F1 | 63.86% | 44.50% |
| Average precision | 66.33% | 38.46% |
| All-negative accuracy | 98.79% | 98.94% |

Evaluation uses frozen models without retraining, threshold optimization or normalization refitting. Accuracy alone is misleading under class imbalance; future accuracy is slightly below the all-negative baseline.

## 7. Topology Evaluation

| Topology | Scenarios | Current F1 | Future F1 | Future AP |
|---|---:|---:|---:|---:|
| Chain | 20 | 77.50% | 52.91% | 47.21% |
| Tree | 20 | 76.89% | 53.66% | 47.71% |
| Star | 20 | 74.70% | 38.12% | 45.92% |
| Random | 20 | 66.21% | 44.09% | 38.34% |
| Hybrid (unseen) | 20 | 55.16% | 40.56% | 36.70% |

## 8. Scalability

| Services | Scenarios | Current F1 | Future F1 | Forward time / graph |
|---|---:|---:|---:|---:|
| 5–10 | 6 | 59.20% | 32.14% | 0.3168 ms |
| 11–20 | 8 | 46.51% | 34.21% | 0.2946 ms |
| 21–50 | 31 | 73.16% | 51.54% | 0.5446 ms |
| 51–75 | 31 | 60.27% | 42.16% | 0.7757 ms |
| 76–100 | 24 | 62.34% | 41.43% | 1.0102 ms |

Times exclude preprocessing and deployment overhead.

## 9. Generalization

| Group | Scenarios | Current F1 | Future F1 | Future AP |
|---|---:|---:|---:|---:|
| Unseen topology | 20 | 55.16% | 40.56% | 36.70% |
| Unseen service counts | 4 | 72.31% | 41.49% | 51.83% |

## 10. Research Contributions and Limitations

The contribution is the integration and evaluation of variable-size graph modeling, spatial-temporal prediction, architectural ablation and generalization benchmarking. It is not a claim of worldwide novelty.

- Synthetic telemetry only; real-world validation is pending.
- Single-seed validation ablation; independent ablation testing remains future work.
- Rare-event prediction and unseen-size sample coverage remain limited.
- Scalability beyond 100 services is untested.
- Dashboard colors represent ground truth, not live predictions. Multi-series charts should be interpreted individually, not as summed scores.
- Future work includes real telemetry, additional baselines, live inference and larger architectures.

## CloudGraph AI V4.3 — Dashboard Screenshots

### 1. Dynamic Cloud Intelligence


![Cloud Intelligence](screenshots_v43/cloud_graph_ai_V4.3.png)

### 2. GNN Ablation Study

![GNN Analysis](screenshots_v43/gnn_analysis_pt1.png)

![Model Complexity](screenshots_v43/gnn_ablation_pt2.png)

### 3. Dynamic Dependency Graph

![Graph Configuration](screenshots_v43/dependancy_pt1.png)

![Dynamic Dependency Graph](screenshots_v43/dependancy_graph.png)

![Service Status](screenshots_v43/dependancy_pt2.png)

Note: Graph colors represent synthetic ground-truth labels,
not live model predictions.

### 4. Multiple Topology Evaluation

![Topology Analysis](screenshots_v43/topology_analysis.png)

### 5. Scalability Analysis

![Scalability Analysis](screenshots_v43/scalability_analysis_pt1.png)

### 6. Unseen Architecture Generalization

![Generalization](screenshots_v43/generalization.png)

### 7. Independent Model Performance

![Model Performance](screenshots_v43/model_perfomance.png)

---

# CloudGraph AI — V3.0

## Predictive Cloud Cost Cascade Detection and Prevention Using Graph Neural Networks and Machine Learning

V3.0 represents the original cloud cost intelligence framework.

It integrates anomaly detection, graph-based cascade prediction, root cause identification, fault timing estimation, cost forecasting, and preventive action simulation.

![Cloud Intelligence](screenshots/cloud_intelligence.png)

---

## V3.0 Performance Highlights

| Performance Indicator | Result |
|---|---:|
| Independent test scenarios | 200 |
| Independent test observations | 44,000 |
| Graph snapshots | 8,800 |
| Anomaly detection accuracy | 98.84% |
| Cascade prediction accuracy | 98.93% |
| Cascade prediction F1 Score | 68.80% |
| Root cause identification accuracy | 84.03% |
| Four-hour cascade-risk forecasting improvement | 32.86% |
| Simulated cost reduction in demonstration | 15% |

V3.0 and V4.3 use different datasets and prediction tasks. Their performance metrics should not be interpreted as a direct head-to-head comparison.

---

## V3.0 System Architecture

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

---

## V3.0 Dataset and Feature Engineering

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

---

## V3.0 Final Model Performance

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

An always-negative baseline would achieve approximately 98.24% accuracy without identifying any cascade risks.

### Root Cause Identification

| Metric | Result |
|---|---:|
| Root cause identification accuracy | 84.03% |
| No-root false alarm rate | 2.46% |

### Fault Timing Estimation

| Metric | Result |
|---|---:|
| Detected-case timing MAE | 0.884 hours |
| Average detected-case timing error | Approximately 53 minutes |
| End-to-end exact timing accuracy | 18.76% |
| End-to-end accuracy within one hour | 56.02% |

The end-to-end timing metrics also account for missed cascade warnings.

---

## V3.0 Cost Forecasting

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

---

## V3.0 Demonstration Scenario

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

---

## V3.0 Preventive Action Simulation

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

The estimated savings are hypothetical and depend on assumed recovery effectiveness. They do not represent verified savings from real cloud infrastructure.

---

## V3.0 Dashboard Screenshots

### Cloud Intelligence

![Cloud Intelligence](screenshots/cloud_intelligence.png)

### Predictive Alerts

![Predictive Alerts](screenshots/predictive_alerts.png)

### Cost Forecasting

![Cost Forecasting](screenshots/cost_forecasting.png)

### Individual Service Forecast

![Individual Service Forecast](screenshots/individual_foecast.png)

### Preventive Action Simulator

![Preventive Action Simulator](screenshots/preventive_action_simulator.png)

### Recovery Sensitivity Analysis

![Recovery Sensitivity Analysis](screenshots/recovery_sensitive.png)

### Model Evaluation

![Model Evaluation](screenshots/model_evaluation.png)

### Root Cause and Cascade Analysis

![Root Cause and Cascade Analysis](screenshots/root%26cascade.png)

### Model Evolution Graphs

![Evolution Graphs](screenshots/evolution_graphs.png)

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| Pandas | Data processing |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning |
| Random Forest | Fault timing and ML models |
| PyTorch | Deep learning |
| PyTorch Geometric | Graph Neural Networks |
| GATv2 | Graph attention learning |
| GRU | Temporal sequence learning |
| NetworkX | Graph representation |
| Matplotlib | Performance visualization |
| Plotly | Interactive visualization |
| Streamlit | Interactive dashboard |
| Joblib | Model serialization |
| Git LFS | Large dataset and model management |

---

## Principal Repository Files

```text
CloudGraphAI/
├── data/v43/dynamic/
├── experiments/v43/
├── screenshots_v43/
├── screenshots/
├── app_v43.py
├── generate_dynamic_dataset_v43.py
├── train_ablation_v43.py
├── train_dynamic_v43.py
├── evaluate_dynamic_v43.py
├── app_v3.py
├── requirements.txt
└── README.md
```

Historical implementation files are retained for reproducibility.

## Installation and Dashboard Launch

Requires Python 3.10, Git and Git LFS.

```powershell
git lfs install
git clone https://github.com/niranjanamarapu/CloudGraphAI.git
cd CloudGraphAI
git lfs pull
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

Launch the latest dashboard:

```powershell
.\venv\Scripts\python.exe -m streamlit run app_v43.py --server.port 8504
```

Open http://localhost:8504.

Launch the original dashboard:

```powershell
.\venv\Scripts\python.exe -m streamlit run app_v3.py --server.port 8501
```

Open http://localhost:8501. Both dashboards use saved synthetic outputs. No paid cloud service is required. A clean-clone installation has not been verified.

---

## Author

**Niranjan A**

GitHub: https://github.com/niranjanamarapu

Repository: https://github.com/niranjanamarapu/CloudGraphAI

---

