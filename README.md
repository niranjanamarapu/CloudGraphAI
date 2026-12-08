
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

CloudGraph AI is a predictive cloud intelligence research framework designed to detect current operational defects and predict future cascading failures across interconnected cloud services.

The framework integrates Graph Neural Networks (GNNs), Graph Attention Networks (GATv2), and Gated Recurrent Units (GRUs) to learn spatial dependencies and temporal patterns within cloud infrastructure.

CloudGraph AI V4.3 supports variable-size directed service dependency graphs, multiple network topologies, architectural ablation, scalability analysis, and unseen-architecture generalization.

The original V3.0 cost intelligence implementation is documented separately below.

---

## Key Features

- Multi-label cloud defect detection.
- Future cascade prediction.
- Variable-size cloud dependency graphs.
- Support for 5–100 cloud services.
- 96 distinct service counts.
- Five different network topologies.
- Graph attention-based dependency learning.
- GRU-based temporal learning.
- Architectural ablation study.
- Independent model evaluation.
- Computational scalability analysis.
- Unseen architecture generalization.
- Interactive Streamlit dashboard.

---

## Research Objectives

- Establish the contribution of graph-based learning through architectural ablation.
- Remove the fixed five-service architecture limitation.
- Support heterogeneous cloud dependency topologies.
- Evaluate generalization to unseen architectures.
- Measure computational scalability.
- Predict cascading defects using historical telemetry and service dependency relationships.

---

## System Architecture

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

---

## Dynamic Dataset

The framework uses synthetically generated operational telemetry and fault propagation scenarios across variable-size directed cloud dependency graphs.

| Dataset Property | Value |
|---|---:|
| Total scenarios | 480 |
| Minimum services | 5 |
| Maximum services | 100 |
| Unique service counts | 96 |
| Topology families | 5 |
| Input features | 16 |
| Historical window | 6 hours |
| Defect categories | 6 |

### Supported Network Topologies

- Chain
- Tree
- Star
- Random
- Hybrid

The hybrid topology is excluded from training and validation to evaluate generalization to unseen cloud architectures.

### Supported Defect Categories

| Defect | Description |
|---|---|
| Corrupted Payload | Invalid or damaged transmitted data |
| High Latency | Excessive service response time |
| Request Overload | Abnormally high request volume |
| Service Failure | Service unavailability or failed operations |
| Stale Data | Outdated data reaching dependent services |
| Resource Exhaustion | Insufficient computing resources |

The multi-label prediction framework allows multiple defect categories to be associated with a single service observation.

---

## Model Architecture

### Graph Attention Network — GATv2

GATv2 learns spatial relationships between interconnected cloud services.

The attention mechanism learns the relative importance of neighboring service representations and supports dependency-aware defect prediction.

### Gated Recurrent Unit — GRU

The GRU processes historical service representations to identify temporal patterns associated with operational defects and future cascading impacts.

### Multi-Task Prediction

The framework supports two prediction tasks:

1. Current multi-label defect detection.
2. Future multi-label cascade prediction.

The architecture supports variable-size service graphs without requiring a separate model for every service count.

---

## Architectural Ablation Study

Four neural network architectures were evaluated to investigate the contribution of graph-based and temporal learning.

| Model | Graph Learning | Temporal Learning |
|---|---|---|
| MLP | No | No |
| GRU | No | Yes |
| GATv2 | Yes | No |
| GATv2 + GRU | Yes | Yes |

### Validation Results

| Model | Parameters | Current F1 | Current AP | Future F1 | Future AP |
|---|---:|---:|---:|---:|---:|
| MLP | 10,156 | 55.49% | 55.26% | 5.39% | 2.34% |
| GRU | 35,116 | 56.67% | 55.69% | 5.93% | 2.38% |
| GATv2 | 27,308 | 58.39% | 58.74% | 42.83% | 33.84% |
| GATv2 + GRU | 52,268 | 60.12% | 60.82% | 42.91% | 32.77% |

### Ablation Findings

- Graph-based models substantially outperform graph-free models in future cascade prediction on the validation benchmark.
- GATv2 + GRU achieves the highest current defect F1 score.
- GATv2 + GRU achieves the highest future cascade F1 score among the compared models.
- GATv2 alone achieves higher future average precision than GATv2 + GRU.
- The additional contribution of GRU to future cascade prediction remains inconclusive.

These results are obtained from a single-seed, fixed-architecture validation benchmark and should not be interpreted as independent dynamic-graph test results.

---

## Independent Dynamic Model Evaluation

The trained dynamic model was evaluated on held-out synthetic scenarios without retraining, threshold optimization, or normalization refitting.

| Evaluation Property | Value |
|---|---:|
| Independent test scenarios | 100 |
| Graph sequences | 3,900 |
| Service observations | 212,706 |
| Current positive labels | 15,400 |
| Future positive labels | 13,548 |
| Trainable model parameters | 14,060 |
| Mean batched forward time per graph | 0.694 ms |

### Final Model Performance

| Metric | Current Defect Detection | Future Cascade Prediction |
|---|---:|---:|
| Accuracy | 99.28% | 98.92% |
| Precision | 78.99% | 50.58% |
| Recall | 54.10% | 40.63% |
| F1 Score | 63.86% | 44.50% |
| Average Precision | 66.33% | 38.46% |

### All-Negative Baseline Comparison

| Task | Model Accuracy | All-Negative Accuracy |
|---|---:|---:|
| Current Defect Detection | 99.28% | 98.79% |
| Future Cascade Prediction | 98.92% | 98.94% |

Due to significant class imbalance, accuracy alone is insufficient for evaluating predictive effectiveness.

The future cascade prediction accuracy is slightly below the all-negative baseline. However, the all-negative baseline cannot identify positive cascade events.

Precision, recall, F1 score, and average precision provide more informative measurements of predictive performance.

---

## Topology-Wise Evaluation

| Topology | Test Scenarios | Current F1 | Future F1 | Future AP |
|---|---:|---:|---:|---:|
| Chain | 20 | 77.50% | 52.91% | 47.21% |
| Tree | 20 | 76.89% | 53.66% | 47.71% |
| Star | 20 | 74.70% | 38.12% | 45.92% |
| Random | 20 | 66.21% | 44.09% | 38.34% |
| Hybrid (Unseen) | 20 | 55.16% | 40.56% | 36.70% |

The framework demonstrates the ability to process different dependency structures within the synthetic evaluation environment.

The hybrid topology results provide preliminary evidence of generalization to an architecture family excluded from training and validation.

---

## Scalability Analysis

| Service Count | Scenarios | Current F1 | Future F1 | Forward Time / Graph |
|---|---:|---:|---:|---:|
| 5–10 | 6 | 59.20% | 32.14% | 0.3168 ms |
| 11–20 | 8 | 46.51% | 34.21% | 0.2946 ms |
| 21–50 | 31 | 73.16% | 51.54% | 0.5446 ms |
| 51–75 | 31 | 60.27% | 42.16% | 0.7757 ms |
| 76–100 | 24 | 62.34% | 41.43% | 1.0102 ms |

The framework supports variable-size graphs without requiring a separate model architecture for each service count.

Reported execution times represent average batched model forward time on CPU and exclude preprocessing, network communication, and deployment overhead.

Scalability beyond 100 services has not been evaluated.

---

## Unseen Architecture Generalization

| Metric | Unseen Topology | Unseen Service Counts |
|---|---:|---:|
| Test scenarios | 20 | 4 |
| Current F1 | 55.16% | 72.31% |
| Future F1 | 40.56% | 41.49% |
| Future AP | 36.70% | 51.83% |

These results demonstrate preliminary generalization within the synthetic benchmark without model retraining.

The unseen service count evaluation contains only four scenarios and requires further validation.

---

## Research Contributions

- Variable-size cloud dependency graph modeling.
- Support for 96 distinct service counts.
- Multi-topology synthetic fault propagation.
- Spatial-temporal defect and cascade prediction.
- Architectural ablation against graph-free models.
- Independent unseen-topology evaluation.
- Unseen service count evaluation.
- Computational scalability benchmarking.
- Interactive cloud intelligence visualization.

The research contribution is the integration and evaluation of these capabilities rather than a claim that individual techniques are entirely new.

---

## Dashboard Screenshots

### 1. Dynamic Cloud Intelligence

![Cloud Intelligence](screenshots_v43/cloud_graph_ai_V4.3.png)

### 2. GNN Ablation Study

![GNN Analysis](screenshots_v43/gnn_analysis_pt1.png)

![Model Complexity](screenshots_v43/gnn_ablation_pt2.png)

### 3. Dynamic Dependency Graph

![Graph Configuration](screenshots_v43/dependancy_pt1.png)

![Dynamic Dependency Graph](screenshots_v43/dependancy_graph.png)

![Service Status](screenshots_v43/dependancy_pt2.png)

Note: Graph colors represent synthetic ground-truth labels rather than live model predictions.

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

These capabilities are preserved as a separate implementation and have not all been integrated into the latest dynamic graph framework.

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

## Repository Structure

```text
CloudGraphAI/
│
├── data/
│   └── v43/
│       └── dynamic/
│           ├── train/
│           ├── validation/
│           └── test/
│
├── experiments/
│   └── v43/
│       ├── ablation/
│       ├── dynamic/
│       └── dynamic_test/
│
├── screenshots_v43/
│
├── app_v43.py
├── generate_dynamic_dataset_v43.py
├── train_ablation_v43.py
├── train_dynamic_v43.py
├── evaluate_dynamic_v43.py
├── app_v3.py
├── requirements.txt
├── .gitignore
├── .gitattributes
└── README.md
```

The structure highlights the principal implementation files. Historical implementation files, datasets, and experimental outputs are retained for reproducibility.

---

## Installation

### Prerequisites

- Python 3.10
- Git
- Git LFS

### Step 1: Clone the Repository

```powershell
git lfs install
git clone https://github.com/niranjanamarapu/CloudGraphAI.git
cd CloudGraphAI
git lfs pull
```

### Step 2: Create a Virtual Environment

```powershell
python -m venv venv
```

### Step 3: Install Dependencies

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Step 4: Launch the Latest Dashboard

```powershell
.\venv\Scripts\python.exe -m streamlit run app_v43.py --server.port 8504
```

Open:

http://localhost:8504

### Step 5: Launch the Original Cost Intelligence Dashboard

```powershell
.\venv\Scripts\python.exe -m streamlit run app_v3.py --server.port 8501
```

Open:

http://localhost:8501

Both dashboards use saved synthetic evaluation outputs.

No paid cloud service or external paid API is required.

A clean-clone installation has not been independently verified.

---

## Research Integrity

- Training, validation, and testing scenarios are separated.
- Model selection uses validation data.
- Held-out test data is not used for model optimization.
- Trained model checkpoints are preserved during independent evaluation.
- Test-based threshold optimization is not performed.
- Normalization parameters are not refitted using test data.
- Baseline comparisons are included where applicable.
- Validation and independent test results are reported separately.
- Class imbalance and experimental limitations are explicitly acknowledged.

---

## Limitations

- The framework is evaluated using synthetic cloud telemetry.
- Real-world production infrastructure validation is pending.
- Future cascade prediction is affected by significant class imbalance.
- Architectural ablation uses a single random seed.
- Independent testing of all ablation models remains future work.
- The additional contribution of GRU over GATv2 remains inconclusive.
- Unseen service count evaluation contains only four scenarios.
- Scalability beyond 100 services has not been established.
- Dashboard graph colors represent synthetic ground-truth labels.
- Dashboard multi-series charts should be interpreted individually rather than as summed scores.
- The dashboard displays saved evaluation outputs rather than live cloud inference.
- Financial savings are simulated rather than measured.
- The framework is a research prototype and is not production-ready.

---

## Future Scope

- Integration with real-world cloud monitoring platforms.
- Real-time cloud dependency graph construction.
- Live graph inference and defect detection.
- Improved rare-event cascade prediction.
- Additional classical machine learning baselines.
- Multi-seed independent ablation experiments.
- Larger and more complex cloud architectures.
- Integration of cost forecasting with dynamic cloud architectures.
- Joint operational reliability and financial impact analysis.
- Production-level scalability and performance testing.
- Evaluation using real distributed-system telemetry.

---

## Project Status

| Component | Status |
|---|---|
| Synthetic dataset generation | Completed |
| Variable-size dependency graphs | Completed |
| Multiple topology generation | Completed |
| Graph attention learning | Completed |
| Temporal learning | Completed |
| Multi-label defect detection | Completed |
| Future cascade prediction | Completed |
| Architectural ablation study | Completed |
| Independent dynamic model evaluation | Completed |
| Topology-wise evaluation | Completed |
| Scalability analysis | Completed |
| Unseen architecture evaluation | Completed |
| Interactive Streamlit dashboard | Completed |
| Original cost intelligence framework | Preserved |
| Real-world cloud validation | Future Work |
| Production deployment | Future Work |

---

## Conclusion

CloudGraph AI demonstrates the potential of combining graph-based deep learning and temporal intelligence for proactive cloud reliability research.

The dynamic framework supports variable-size cloud dependency graphs containing between 5 and 100 services across five different topology families.

Independent synthetic evaluation includes 100 held-out scenarios, 3,900 graph sequences, and 212,706 service observations.

The architectural ablation study demonstrates the importance of graph-based learning for future cascade prediction within the evaluated validation benchmark.

The framework achieves a current defect detection F1 score of 63.86% and a future cascade prediction F1 score of 44.50% on the independent dynamic test dataset.

The original cost intelligence implementation additionally demonstrates the potential financial benefits of dependency-aware cloud cost forecasting and simulated preventive intervention.

Together, these implementations provide a research foundation for predictive cloud reliability, dynamic dependency intelligence, operational risk analysis, and cloud cost optimization.

---

## Author

**Niranjan A**

GitHub: https://github.com/niranjanamarapu

Repository: https://github.com/niranjanamarapu/CloudGraphAI

---

CloudGraph AI | Graph Neural Networks | GATv2 | GRU | Machine Learning | Cloud Intelligence | AIOps | DataOps | FinOps | Predictive Analytics
