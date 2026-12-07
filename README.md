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

CloudGraph AI is a predictive cloud intelligence framework designed to detect operational defects, predict cascading failures across interconnected cloud services, generate early warnings, and support selective payload protection.

The framework integrates Graph Neural Networks (GNNs), Graph Attention Networks (GATv2), Gated Recurrent Units (GRUs), machine learning, dependency-aware intelligence, and rule-based payload protection within an interactive Streamlit dashboard.

CloudGraph AI V4.2 extends the original V3.0 cloud cost intelligence framework by introducing multi-label defect detection, temporal graph learning, payload-level protection, and post-recovery intelligence.

The original V3.0 cost forecasting, root cause identification, and preventive action simulation framework remains available as a separate implementation.

---

## Performance Highlights — V4.2

| Performance Indicator | Result |
|---|---:|
| Training scenarios | 1,400 |
| Validation scenarios | 300 |
| Held-out test scenarios | 300 |
| Test graph sequences | 18,900 |
| Test service-level observations | 94,500 |
| Defect-level decisions per task | 567,000 |
| Evaluated test payloads | 215,669 |
| Current defect detection macro F1 | 59.06% |
| Future cascade prediction macro F1 | 43.45% |
| Optimized fault timing MAE | 0.8756 hours |
| Fault timing within one hour | 83.64% |
| Fault timing MAE improvement | 9.86% |
| Rule-based unsafe payload interception | 100% |
| Post-recovery AI warning coverage | 82.65% |
| Reported mean advance warning | 1.83 hours |

All results are obtained from synthetic evaluation. The 100% interception result represents rule-based protection performance, not AI prediction accuracy.

---

## Problem Statement

Modern cloud infrastructures consist of interconnected services that continuously exchange data and process requests.

A defect originating in one service can propagate to dependent services, resulting in:

- Corrupted data transmission
- Increased response latency
- Request overload
- Service failures
- Stale data propagation
- Resource exhaustion
- Increased operational costs

Even after a faulty service recovers, previously transmitted unsafe payloads may continue to reach downstream services.

CloudGraph AI investigates how dependency-aware machine learning, temporal intelligence, and observable payload checks can support proactive cloud reliability and data protection.

---

## Key Features

### CloudGraph AI V4.2

- Multi-label current defect detection
- Future cascade prediction
- GATv2-based dependency learning
- GRU-based temporal learning
- Multi-task deep learning architecture
- Four-hour cascade prediction horizon
- Service-level defect classification
- Optimized fault timing estimation
- Dependency-aware early warning
- Source and destination risk analysis
- Rule-based payload protection
- Selective payload quarantine
- Post-recovery intelligence
- Independent held-out evaluation
- Interactive Streamlit dashboard

### CloudGraph AI V3.0

- Machine learning-based anomaly detection
- GNN-based cascade prediction
- Probable root cause identification
- Service-level fault timing estimation
- Four-hour cloud cost forecasting
- Preventive action simulation
- Recovery effectiveness sensitivity analysis

---

## Project Contribution

CloudGraph AI integrates dependency-aware defect prediction, temporal learning, fault timing estimation, payload protection, and post-recovery analysis within a unified cloud intelligence research framework.

The framework investigates the following questions:

1. Which cloud services are currently experiencing operational defects?
2. What types of defects are affecting those services?
3. Which dependent services may experience cascading defects?
4. When could the predicted cascading impact occur?
5. Should an incoming payload be allowed, quarantined, or blocked?
6. Can unsafe payloads continue to arrive after service recovery?
7. Can dependency-aware AI provide advance warnings about potential operational risks?
8. What financial impact could cascading failures create?

The contribution is the integration and evaluation of these capabilities rather than a claim that individual techniques are entirely new.

---

## System Architecture — V4.2

```mermaid
flowchart TD
    A[Synthetic Cloud Telemetry] --> B[Data Preprocessing]
    B --> C[Temporal Feature Sequences]
    C --> D[Cloud Dependency Graph]
    D --> E[GATv2 Graph Attention Network]
    E --> F[GRU Temporal Learning]
    F --> G[Multi-Task Prediction]
    G --> H[Current Defect Detection]
    G --> I[Future Cascade Prediction]
    H --> J[Dependency-Aware Early Warning]
    I --> J
    K[Payload Event Stream] --> L[Observable Payload Checks]
    L --> M[Rule-Based Protection]
    M --> N[Allow]
    M --> O[Quarantine]
    M --> P[Block]
    J --> Q[Operational Intelligence]
    N --> Q
    O --> Q
    P --> Q
    Q --> R[Post-Recovery Intelligence]
    Q --> S[Streamlit Dashboard]
    R --> S
    T[Fault Timing Model] --> U[Timing Evaluation]
    U --> S
```

---

## Cloud Service Dependency Graph

```mermaid
flowchart TD
    A[Database] --> D[Application Server]
    B[Cache] --> D
    C[Storage] --> D
    D --> E[API Gateway]
```

The directed edges represent potential fault propagation between dependent cloud services.

The graph contains five cloud services:

| Service | Function |
|---|---|
| Database | Persistent structured data management |
| Cache | Fast temporary data access |
| Storage | File and object storage |
| Application Server | Business logic and request processing |
| API Gateway | Request routing and external communication |

The Graph Attention Network learns dependency-aware relationships between interconnected services.

---

## Defect Categories

CloudGraph AI V4.2 supports six operational defect categories.

| Defect | Description |
|---|---|
| Corrupted Payload | Invalid or damaged transmitted data |
| High Latency | Excessive response time |
| Request Overload | Abnormally high request volume |
| Service Failure | Service unavailability or failed operations |
| Stale Data | Outdated data reaching downstream services |
| Resource Exhaustion | Insufficient available computing resources |

The model supports multi-label prediction, allowing multiple defect categories to be associated with the same service observation.

---

## Dataset

CloudGraph AI uses synthetically generated cloud telemetry and payload transmission events.

### Primary Input Features

- CPU utilization
- Request volume
- Response latency
- Error rate
- Service availability
- Payload validity
- Payload age
- Operational cost

### Dataset Distribution

| Dataset | Scenarios |
|---|---:|
| Training | 1,400 |
| Validation | 300 |
| Held-out testing | 300 |
| Total | 2,000 |

### Held-Out Test Dataset

| Parameter | Value |
|---|---:|
| Test scenarios | 300 |
| Graph sequences | 18,900 |
| Service-level observations | 94,500 |
| Defect-level decisions per task | 567,000 |
| Evaluated payloads | 215,669 |
| Cloud services | 5 |
| Defect categories | 6 |
| Historical sequence window | 6 hours |
| Future prediction horizon | 4 hours |

Training, validation, and testing scenarios are separated to prevent scenario overlap.

---

## Model Architecture

### Graph Attention Network — GATv2

GATv2 learns relationships between interconnected cloud services through attention-based graph processing.

Instead of treating all neighboring services equally, the attention mechanism learns the relative importance of connected service representations.

### Gated Recurrent Unit — GRU

The GRU processes historical graph representations to learn temporal changes in cloud service behavior.

It helps the system identify patterns associated with evolving defects and potential future cascading impacts.

### Multi-Task Learning

The shared GATv2 and GRU architecture supports two prediction tasks:

1. Current multi-label defect detection.
2. Future multi-label cascade prediction.

Both tasks use shared spatial and temporal representations.

### Model Configuration

| Parameter | Configuration |
|---|---|
| Graph architecture | GATv2 |
| Temporal architecture | GRU |
| Input features | 8 |
| Cloud services | 5 |
| Defect categories | 6 |
| Hidden dimension | 64 |
| Attention heads | 4 |
| Dropout | 0.2 |
| Historical window | 6 hours |
| Prediction horizon | 4 hours |

---

## Final Held-Out Model Performance

### Current Defect Detection and Future Cascade Prediction

| Metric | Current Defect Detection | Future Cascade Prediction |
|---|---:|---:|
| Macro Average Precision | 59.75% | 35.09% |
| Micro Average Precision | 61.17% | 35.43% |
| Macro Precision | 64.88% | 40.75% |
| Macro Recall | 54.76% | 47.16% |
| Macro F1 Score | 59.06% | 43.45% |
| Micro F1 Score | 60.07% | 43.88% |
| Label Accuracy | 99.12% | 99.26% |
| Exact Match Accuracy | 95.78% | 96.47% |
| All-Negative Baseline Accuracy | 98.80% | 99.39% |

### Class Imbalance

The positive label prevalence is approximately:

- Current defect detection: 1.20%
- Future cascade prediction: 0.61%

Due to significant class imbalance, label accuracy alone is not sufficient to evaluate the model.

The future cascade prediction label accuracy is below the all-negative baseline. Therefore, average precision, precision, recall, and F1 score are more informative measures of predictive performance.

The all-negative baseline cannot identify positive defect cases.

---

## Defect-Specific Current Detection Performance

| Defect | Average Precision | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Corrupted Payload | 74.87% | 74.58% | 68.94% | 71.65% |
| High Latency | 41.78% | 51.93% | 38.29% | 44.08% |
| Request Overload | 44.99% | 62.20% | 38.21% | 47.34% |
| Service Failure | 75.69% | 76.11% | 65.42% | 70.36% |
| Stale Data | 72.57% | 72.46% | 66.20% | 69.19% |
| Resource Exhaustion | 48.63% | 51.98% | 51.48% | 51.73% |

The strongest current defect detection results are observed for corrupted payloads, service failures, and stale data.

---

## Fault Timing Estimation

The fault timing model estimates the expected number of hours before a cascading defect occurs.

A Random Forest Classifier is trained to predict timing classes corresponding to one, two, three, or four hours.

A probability-mean decision method is selected using validation data to reduce timing estimation error without retraining the original model.

### Held-Out Timing Performance

| Metric | Constant Baseline | Original Random Forest | Optimized Model |
|---|---:|---:|---:|
| MAE (hours) | 0.9714 | 1.0880 | 0.8756 |
| Exact Accuracy | 26.00% | 33.35% | 28.79% |
| Within One Hour | 76.86% | 69.19% | 83.64% |

### Timing Optimization Results

- MAE improvement over the constant baseline: 9.86%.
- Average timing error: approximately 52.54 minutes.
- Predictions within one hour of the actual timing: 83.64%.
- Original timing model preserved.
- No test-based optimization.

Timing performance is evaluated separately on positive timing samples. It does not represent end-to-end timing accuracy across all cascade warnings.

---

## Payload Protection

CloudGraph AI evaluates payload transmission events between interconnected cloud services.

The final protection mechanism uses observable payload properties to determine appropriate actions.

### Protection Actions

| Action | Description |
|---|---|
| ALLOW | Payload passes observable safety checks |
| QUARANTINE | Payload requires additional inspection |
| BLOCK | Payload fails mandatory safety checks |

### Observable Protection Checks

- Payload validity
- Service response status
- Response latency
- Payload age

The final protection policy separates rule-based protection from AI-generated advisory warnings.

AI predictions do not automatically block payloads.

---

## Final Payload Protection Results

| Metric | Held-Out Test Result |
|---|---:|
| Total evaluated payloads | 215,669 |
| Allowed payloads | 171,228 |
| Blocked payloads | 44,127 |
| Quarantined payloads | 314 |
| Total unsafe payloads | 44,441 |
| Unsafe payloads intercepted | 44,441 |
| Unsafe payloads allowed | 0 |
| Safe payloads intercepted | 0 |
| Unsafe interception rate | 100% |
| Intervention precision | 100% |
| Safe intervention rate | 0% |

Interception includes both blocked and quarantined payloads.

These results represent rule-based protection on the synthetic held-out dataset.

They do not establish perfect protection against real-world cloud failures or cybersecurity threats.

---

## Predictive Selective Guard

An experimental predictive selective guard combines observable payload checks with AI-generated defect warnings.

During validation, the experimental AI quarantine policy produced 1,366 additional quarantines without intercepting additional ground-truth unsafe payloads.

This demonstrated that automatic intervention based solely on AI warnings could introduce unnecessary operational overhead.

Consequently, the final framework uses:

- Rule-based checks for payload protection.
- AI predictions for advisory early warnings.
- Separate evaluation of predictive intelligence and protection effectiveness.

This design preserves the distinction between predicted risk and confirmed observable payload defects.

---

## Dependency-Aware Early Warning

The early warning framework evaluates multiple sources of predictive intelligence:

- Current defect warnings from the source service.
- Future cascade warnings from the source service.
- Future cascade warnings from the destination service.
- Combined dependency-aware warnings.

The combined warning policy was selected using validation data and preserved during held-out evaluation.

### Held-Out Warning Performance

| Metric | Result |
|---|---:|
| AI prediction availability | 87.34% |
| Total warnings | 14,260 |
| Unsafe payloads warned | 5,240 |
| Safe payloads warned | 9,020 |
| Unsafe payloads missed | 39,201 |
| Warning precision | 36.75% |
| Overall unsafe warning coverage | 11.79% |
| Warning F1 Score | 17.85% |
| Safe warning rate | 5.27% |
| Reported mean advance warning | 1.83 hours |

The warning system provides advisory intelligence rather than guaranteed detection of unsafe payloads.

---

## Post-Recovery Intelligence

A cloud service may recover from an operational defect while previously transmitted unsafe payloads remain in transit.

CloudGraph AI investigates this behavior through post-recovery payload analysis.

### Example

```mermaid
flowchart LR
    A[Source Service Fault] --> B[Unsafe Payload Transmitted]
    B --> C[Source Service Recovers]
    C --> D[Delayed Payload Arrival]
    D --> E[Downstream Service]
    E --> F[Payload Protection]
```

Service recovery does not necessarily guarantee that every previously transmitted payload is safe.

### Held-Out Post-Recovery Results

| Metric | Result |
|---|---:|
| Post-recovery unsafe payloads | 1,285 |
| Rule-based intercepted payloads | 1,285 |
| Rule-based interception rate | 100% |
| Post-recovery unsafe payloads warned by AI | 1,062 |
| AI post-recovery warning coverage | 82.65% |

The AI warning coverage is substantially higher for post-recovery unsafe payloads than for unsafe payloads overall.

The rule-based interception and AI warning results are evaluated separately.

---

## Independent Evaluation Verification

| Verification | Result |
|---|---|
| Training-test scenario overlap | 0 |
| Validation-test scenario overlap | 0 |
| Frozen model checkpoint preserved | Passed |
| Validation thresholds reused | Yes |
| Model retraining on test data | No |
| Test-based threshold optimization | No |
| Scaler refitting on test data | No |
| Ground-truth labels used for protection decisions | No |
| Original datasets modified | No |
| AI warnings used for automatic blocking | No |
| Scenario compatibility check | Passed |
| Duplicate identifier check | Passed |
| Payload accounting check | Passed |

Ground-truth labels are used for evaluation rather than operational protection decisions.

---

## Operational Integration

The final operational intelligence framework integrates:

- Current defect predictions
- Future cascade predictions
- Dependency-aware warnings
- Payload protection decisions
- Post-recovery intelligence
- Model evaluation results
- Separate fault timing analytics

### Integrated Service Status

| Operational Status | Observations |
|---|---:|
| No Warning | 88,899 |
| AI Prediction Unavailable | 10,800 |
| Current Defect Warning | 3,779 |
| Future Cascade Warning | 1,822 |
| Total Integrated Service Rows | 105,300 |

AI prediction availability is explicitly represented rather than treating unavailable predictions as confirmed safe conditions.

---

## V4.2 Dashboard

The interactive Streamlit dashboard includes seven sections.

### 1. Cloud Intelligence Overview

Provides an overview of held-out scenarios, service predictions, evaluated payloads, protection performance, and early warning intelligence.

### 2. Dependency Graph

Visualizes interconnected cloud services and their predicted operational conditions.

### 3. Predictive Alerts

Displays current defect warnings and future cascade predictions.

### 4. Payload Protection

Displays payload-level ALLOW, QUARANTINE, and BLOCK decisions.

### 5. Post-Recovery Intelligence

Analyzes unsafe payload arrivals after source service recovery.

### 6. Fault Timing Analytics

Displays fault timing performance and baseline comparisons.

### 7. Model Performance

Presents defect-specific metrics, classification performance, and independent evaluation results.

The dashboard replays saved synthetic evaluation outputs rather than performing live cloud inference.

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

V3.0 and V4.2 use different datasets and prediction tasks. Their performance metrics should not be interpreted as a direct head-to-head comparison.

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

## Project Evolution

| Capability | V3.0 | V4.2 |
|---|---|---|
| Cloud dependency graph | Supported | Supported |
| Current fault detection | Binary anomaly detection | Multi-label defect detection |
| Cascade prediction | GNN-based | GATv2 + GRU |
| Temporal graph learning | Not explicitly modeled by GRU | Supported |
| Defect classification | General anomaly | Six defect categories |
| Fault timing estimation | Supported | Optimized probability-based timing |
| Root cause identification | Supported | Retained in V3.0 |
| Cost forecasting | Supported | Retained in V3.0 |
| Preventive cost simulation | Supported | Retained in V3.0 |
| Payload protection | Not implemented | Supported |
| Dependency-aware payload warnings | Not implemented | Supported |
| Post-recovery intelligence | Not implemented | Supported |
| Independent evaluation | Supported | Supported |
| Interactive dashboard | Supported | Supported |

Both versions remain available as separate research implementations.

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
│   ├── v42/
│   │   ├── Synthetic datasets
│   │   ├── Temporal datasets
│   │   ├── Service metrics
│   │   └── Payload events
│   └── V3.0 datasets and models
│
├── experiments/
│   ├── v3/
│   ├── v3_frozen/
│   ├── independent_test/
│   └── v42/
│       ├── multitask_gat_gru/
│       ├── frozen/
│       ├── test_evaluation/
│       ├── validation_predictions/
│       ├── fault_timing/
│       ├── timing_optimized/
│       ├── timing_test_evaluation/
│       ├── payload_protection/
│       ├── predictive_selective_guard/
│       ├── guard_evaluation/
│       ├── early_warning_evaluation/
│       ├── dependency_warning/
│       ├── final_protection/
│       └── operational_integration/
│
├── screenshots/
│
├── app_v3.py
├── app_v42.py
├── generate_guard_dataset_v42.py
├── preprocess_temporal_v42.py
├── train_multitask_gat_gru_v42.py
├── evaluate_multitask_test_v42.py
├── generate_validation_predictions_v42.py
├── train_fault_timing_v42.py
├── optimize_fault_timing_v42.py
├── evaluate_fault_timing_v42.py
├── payload_protection_v42.py
├── predictive_selective_guard_v42.py
├── evaluate_early_warning_v42.py
├── integrate_operational_v42.py
├── requirements.txt
├── .gitignore
├── .gitattributes
└── README.md
```

The structure highlights the principal implementation and evaluation files. Additional development scripts and experiment outputs are retained.

---

## Installation

### Prerequisites

- Python 3.10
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

For Windows PowerShell:

```powershell
python -m venv venv
```

### Step 3: Install Dependencies

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Step 4: Launch CloudGraph AI V4.2

```powershell
.\venv\Scripts\python.exe -m streamlit run app_v42.py --server.port 8503
```

Open the following address:

http://localhost:8503

### Step 5: Launch CloudGraph AI V3.0

To access the original cost intelligence dashboard:

```powershell
.\venv\Scripts\python.exe -m streamlit run app_v3.py --server.port 8501
```

Open:

http://localhost:8501

Both dashboards use saved synthetic evaluation outputs.

No paid cloud service or external paid API is required.

A clean-clone installation of V4.2 remains to be verified.

---

## Research Integrity

The framework follows a scenario-based evaluation methodology.

- Training, validation, and testing scenarios are separated.
- Model selection and threshold calibration use validation data.
- Held-out test results are not used for model optimization.
- Frozen model checkpoints are preserved.
- Ground-truth labels are used for evaluation rather than payload protection decisions.
- Rule-based protection and AI warning performance are reported separately.
- Baseline comparisons are included where applicable.
- Class imbalance and model limitations are explicitly acknowledged.

---

## Limitations

- The framework is evaluated using synthetic cloud telemetry and payload events.
- Real-world cloud infrastructure validation is pending.
- Future cascade prediction is affected by significant class imbalance.
- The AI warning system misses a substantial proportion of unsafe payloads overall.
- Perfect rule-based interception may be influenced by synthetic dataset construction.
- Observable protection checks may not identify every real-world defect.
- AI-generated warnings are advisory rather than automatic blocking decisions.
- Model scores should not be interpreted as calibrated probabilities.
- Fault timing estimation is evaluated separately from end-to-end cascade detection.
- The dashboard displays saved evaluation outputs rather than live cloud inference.
- V3.0 financial savings are simulated rather than measured.
- The framework is a research prototype and is not production-ready.

---

## Future Scope

- Integration with real-world cloud monitoring platforms.
- Dynamic cloud dependency graph construction.
- Real-time graph inference and defect detection.
- Improved multi-label cascade prediction recall.
- Improved dependency-aware warning precision.
- Adaptive payload protection mechanisms.
- Real-world post-recovery payload validation.
- Integration with cloud cost management platforms.
- Joint operational reliability and financial impact analysis.
- Production-level scalability and performance testing.
- Evaluation using real distributed-system telemetry.

---

## Project Status

| Component | Status |
|---|---|
| Synthetic dataset generation | Completed |
| Temporal data preprocessing | Completed |
| Cloud dependency graph | Completed |
| GATv2 + GRU architecture | Completed |
| Multi-task defect detection | Completed |
| Future cascade prediction | Completed |
| Held-out model evaluation | Completed |
| Fault timing estimation | Completed |
| Fault timing optimization | Completed |
| Payload protection | Completed |
| Predictive selective guard evaluation | Completed |
| Dependency-aware early warning | Completed |
| Post-recovery intelligence | Completed |
| Final protection evaluation | Completed |
| Operational integration | Completed |
| V4.2 Streamlit dashboard | Completed |
| V3.0 cost intelligence framework | Preserved |
| Real-world cloud validation | Future Work |

---

## Conclusion

CloudGraph AI demonstrates the potential of combining graph-based deep learning, temporal intelligence, machine learning, and observable payload protection for proactive cloud reliability research.

V4.2 extends the original cost intelligence framework with multi-label defect detection, dependency-aware cascade prediction, optimized fault timing estimation, advisory early warnings, and post-recovery payload analysis.

The held-out synthetic evaluation includes 300 test scenarios, 94,500 service-level observations, and 215,669 payload events.

The optimized timing model achieves a 9.86% reduction in mean absolute timing error compared with the constant baseline.

The dependency-aware AI warning framework identifies 82.65% of post-recovery unsafe payloads, while the separate rule-based protection mechanism intercepts all labeled unsafe payloads in the synthetic held-out evaluation.

V3.0 additionally demonstrates the potential financial benefits of dependency-aware cloud cost forecasting and simulated preventive intervention.

Together, these implementations provide a research foundation for integrating predictive cloud reliability, operational intelligence, data protection, and financial impact analysis.

---

## Author

**Niranjan A**

GitHub: https://github.com/niranjanamarapu

Repository: https://github.com/niranjanamarapu/CloudGraphAI

---

CloudGraph AI | GATv2 | GRU | Graph Neural Networks | Machine Learning | Cloud Intelligence | AIOps | DataOps | FinOps | Predictive Analytics

## CloudGraph AI V4.2 — Dashboard Screenshots

### 1. Cloud Intelligence Overview

![Cloud Intelligence](screenshots_v42/cloud_intelligencee.png)

### 2. Cloud Dependency Graph

![Dependency Graph](screenshots_v42/dependency_graph.png)

### 3. Predictive Alerts

![Predictive Alerts](screenshots_v42/predictive_alertss.png)

### 4. Selective Payload Protection

![Payload Protection](screenshots_v42/payload_protection.png)

### 5. Post-Recovery Intelligence

![Post-Recovery Intelligence](screenshots_v42/post_recovery_intelligence.png)

### 6. Fault Timing Analytics

![Fault Timing Analytics](screenshots_v42/fault_timing_analytics.png)

### 7. Model Performance

![Model Performance](screenshots_v42/model_perfomance.png)

---
---

# CloudGraph AI V4.3

## Dynamic Cloud Defect Prediction and Cascade Intelligence

CloudGraph AI V4.3 extends the previous fixed-architecture
framework into a variable-size, topology-aware cloud
intelligence research system.

The framework uses Graph Attention Networks (GATv2)
and Gated Recurrent Units (GRU) to detect current
service defects and predict future cascading failures
across interconnected cloud services.

## 1. Major Improvements over V4.2

| Feature | V4.2 | V4.3 |
|---|---|---|
| Cloud architecture | Fixed | Variable-size |
| Number of services | 5 | 5–100 |
| Unique graph sizes | 1 | 96 |
| Topology families | 1 | 5 |
| Architectural ablation | Not available | Four models |
| Unseen topology evaluation | Not evaluated | Evaluated |
| Unseen service counts | Not evaluated | Evaluated |
| Scalability analysis | Limited | Size-wise evaluation |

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

![Model Performance](screenshots_v43/model_perfomance%281%29.png)

---