
# CloudGraph AI

### Dynamic Cloud Defect Detection and Predictive Cascade Intelligence Using Graph Neural Networks

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-blue)
![Architecture](https://img.shields.io/badge/Architecture-GATv2%20%2B%20GRU-purple)
![Version](https://img.shields.io/badge/Version-4.3-green)
![Status](https://img.shields.io/badge/Status-Research_Prototype-orange)

---

## Project Overview

CloudGraph AI is a predictive cloud intelligence research framework designed to detect operational defects and predict future cascading failures across interconnected cloud services.

The framework integrates Graph Neural Networks (GNNs), Graph Attention Networks (GATv2), and Gated Recurrent Units (GRUs) to learn spatial dependencies and temporal patterns within cloud infrastructure.

Unlike fixed-size cloud dependency models, CloudGraph AI supports variable-size directed graphs containing between 5 and 100 services across five different network topology families.

The framework includes architectural ablation, independent model evaluation, computational scalability analysis, unseen architecture generalization, and an interactive Streamlit dashboard.

---

## Performance Highlights

| Performance Indicator | Result |
|---|---:|
| Total synthetic scenarios | 480 |
| Independent test scenarios | 100 |
| Supported service counts | 5–100 |
| Unique graph sizes | 96 |
| Network topology families | 5 |
| Operational defect categories | 6 |
| Independent test graph sequences | 3,900 |
| Independent test service observations | 212,706 |
| Current defect detection accuracy | 99.28% |
| Future cascade prediction accuracy | 98.92% |
| Current defect detection F1 | 63.86% |
| Future cascade prediction F1 | 44.50% |
| Current defect average precision | 66.33% |
| Future cascade average precision | 38.46% |
| Dynamic model parameters | 14,060 |
| Mean batched forward time per graph | 0.694 ms |

All results are obtained from synthetic cloud scenarios.

Due to class imbalance, accuracy should be interpreted alongside precision, recall, F1 score, average precision, and baseline performance.

---

## Problem Statement

Modern cloud infrastructures consist of interconnected services that continuously exchange data and process requests.

A defect originating in one cloud service can propagate to dependent services, resulting in:

- Corrupted data transmission.
- Increased response latency.
- Request overload.
- Service unavailability.
- Stale data propagation.
- Resource exhaustion.
- Reduced operational reliability.

Monitoring individual services independently may fail to capture the relationships responsible for cascading failures.

CloudGraph AI investigates how graph-based deep learning and temporal intelligence can support dependency-aware defect detection and predictive cascade analysis.

---

## Key Features

- Multi-label current defect detection.
- Future cascade prediction.
- Dynamic cloud dependency graph modeling.
- Variable-size architectures containing 5–100 services.
- Support for 96 distinct service counts.
- Five different network topology families.
- Graph attention-based dependency learning.
- GRU-based temporal learning.
- Multi-task prediction architecture.
- Architectural ablation against graph-free models.
- Independent held-out model evaluation.
- Computational scalability analysis.
- Unseen topology generalization.
- Unseen service count evaluation.
- Interactive Streamlit research dashboard.

---

## Research Objectives

1. Detect current operational defects across interconnected cloud services.
2. Predict potential future cascading defects.
3. Model variable-size cloud dependency architectures.
4. Investigate the contribution of graph-based learning.
5. Compare spatial and temporal neural network architectures.
6. Evaluate performance across multiple network topologies.
7. Measure computational scalability.
8. Evaluate generalization to unseen cloud architectures.

---

## System Architecture

```mermaid
flowchart TD
    A["Dynamic Cloud Scenario Generation"] --> B["Variable-Size Dependency Graphs"]
    A --> C["Synthetic Operational Telemetry"]
    B --> D["Graph and Temporal Dataset"]
    C --> D
    D --> E["Feature Preprocessing"]
    E --> F["GATv2 Spatial Learning"]
    F --> G["GRU Temporal Learning"]
    G --> H["Current Defect Detection"]
    G --> I["Future Cascade Prediction"]
    H --> J["Independent Evaluation"]
    I --> J
    J --> K["Cloud Intelligence Dashboard"]
```

---

## Dynamic Cloud Dependency Graph

Cloud services are represented as nodes, while directed edges represent potential dependency-based fault propagation.

Unlike fixed-size dependency models, the framework supports different numbers of nodes and dependency relationships.

### Example Cloud Dependency Graph

```mermaid
flowchart TD
    A["Database"] --> D["Application Server"]
    B["Cache"] --> D
    C["Storage"] --> D
    D --> E["API Gateway"]
    F["Authentication"] --> D
    G["Message Queue"] --> H["Worker"]
    H --> D
```

The above graph is an illustrative example rather than a fixed system architecture.

### Example Cloud Service Types

| Service | Function |
|---|---|
| Database | Persistent structured data management |
| Cache | Fast temporary data access |
| Storage | File and object storage |
| Application Server | Business logic and request processing |
| API Gateway | Request routing and external communication |
| Authentication | Identity and access management |
| Message Queue | Asynchronous message transmission |
| Worker | Background task processing |

The model learns dependency-aware relationships between interconnected services.

---

## Dynamic Dataset

CloudGraph AI uses synthetically generated operational telemetry and fault propagation scenarios across variable-size directed cloud dependency graphs.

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
| Future positive labels across dataset splits | 32,109 |

Training, validation, and testing are separated at the scenario level.

### Supported Network Topologies

| Topology | Description |
|---|---|
| Chain | Sequential service dependencies |
| Tree | Hierarchical dependency relationships |
| Star | Multiple services connected through a central service |
| Random | Irregular dependency relationships |
| Hybrid | Combination of different dependency structures |

The hybrid topology family is excluded from training and validation to evaluate unseen-topology generalization.

### Supported Defect Categories

| Defect | Description |
|---|---|
| Corrupted Payload | Invalid or damaged transmitted data |
| High Latency | Excessive service response time |
| Request Overload | Abnormally high request volume |
| Service Failure | Service unavailability or failed operations |
| Stale Data | Outdated data reaching dependent services |
| Resource Exhaustion | Insufficient computing resources |

The multi-label framework allows multiple defect categories to be associated with a single service observation.

---

## Model Architecture

### Graph Attention Network — GATv2

GATv2 learns spatial relationships between interconnected cloud services.

Instead of treating every neighboring service equally, the attention mechanism learns the relative importance of connected service representations.

This supports dependency-aware defect detection and future cascade prediction.

### Gated Recurrent Unit — GRU

The GRU processes historical service representations to identify temporal patterns associated with evolving operational defects.

Temporal learning allows the framework to incorporate historical behavior rather than relying exclusively on individual observations.

### Multi-Task Learning

The framework supports two prediction tasks:

1. Current multi-label defect detection.
2. Future multi-label cascade prediction.

The architecture supports variable-size dependency graphs without requiring a separate model for each service count.

### Dynamic Model Configuration

| Parameter | Configuration |
|---|---|
| Graph architecture | GATv2 |
| Temporal architecture | GRU |
| Input features | 16 |
| Historical window | 6 hours |
| Defect categories | 6 |
| Supported service counts | 5–100 |
| Trainable parameters | 14,060 |
| Training epochs | 20 |
| Best validation epoch | 20 |

---

## Architectural Ablation Study

Four neural network architectures were evaluated to investigate the contribution of graph-based and temporal learning.

| Model | Graph Learning | Temporal Learning |
|---|---|---|
| MLP | No | No |
| GRU | No | Yes |
| GATv2 | Yes | No |
| GATv2 + GRU | Yes | Yes |

### Ablation Validation Results

| Model | Parameters | Current F1 | Current AP | Future F1 | Future AP |
|---|---:|---:|---:|---:|---:|
| MLP | 10,156 | 55.49% | 55.26% | 5.39% | 2.34% |
| GRU | 35,116 | 56.67% | 55.69% | 5.93% | 2.38% |
| GATv2 | 27,308 | 58.39% | 58.74% | 42.83% | 33.84% |
| GATv2 + GRU | 52,268 | 60.12% | 60.82% | 42.91% | 32.77% |

### Computational Complexity

| Model | Parameters | Training Time | Validation Forward Time |
|---|---:|---:|---:|
| MLP | 10,156 | 247.04 s | 0.1004 s |
| GRU | 35,116 | 281.67 s | 0.7460 s |
| GATv2 | 27,308 | 493.08 s | 0.5468 s |
| GATv2 + GRU | 52,268 | 877.39 s | 1.3359 s |

### Ablation Findings

- Graph-based architectures substantially outperform graph-free architectures in future cascade prediction on the validation benchmark.
- GATv2 + GRU achieves the highest current defect F1 score.
- GATv2 + GRU achieves the highest future cascade F1 score among the evaluated architectures.
- GATv2 alone achieves higher future average precision than GATv2 + GRU.
- The additional contribution of GRU to future cascade prediction remains inconclusive.
- Combining spatial and temporal learning introduces additional computational complexity.

The ablation study uses a single-seed fixed-architecture validation benchmark.

These results are separate from the independent dynamic-graph evaluation. The ablation models and final dynamic model have different parameter configurations.

---

## Dynamic Model Validation Performance

| Metric | Current Defect Detection | Future Cascade Prediction |
|---|---:|---:|
| Accuracy | 99.73% | 99.59% |
| Precision | 80.98% | 49.95% |
| Recall | 69.58% | 55.56% |
| F1 Score | 74.71% | 52.19% |
| Average Precision | 77.07% | 45.18% |

Validation results are reported separately from independent test results.

---

## Independent Dynamic Model Evaluation

The trained dynamic model was evaluated on held-out synthetic scenarios without retraining, threshold optimization, or normalization refitting.

### Independent Test Dataset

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

The future cascade prediction accuracy is slightly below the all-negative baseline.

However, the all-negative baseline cannot identify positive cascade events.

Precision, recall, F1 score, and average precision provide more informative measurements of predictive performance.

---

## Topology-Wise Evaluation

The dynamic model is evaluated across five different network topology families.

| Topology | Test Scenarios | Current F1 | Future F1 | Future AP |
|---|---:|---:|---:|---:|
| Chain | 20 | 77.50% | 52.91% | 47.21% |
| Tree | 20 | 76.89% | 53.66% | 47.71% |
| Star | 20 | 74.70% | 38.12% | 45.92% |
| Random | 20 | 66.21% | 44.09% | 38.34% |
| Hybrid (Unseen) | 20 | 55.16% | 40.56% | 36.70% |

### Topology-Wise Computational Performance

| Topology | Mean Forward Time per Graph |
|---|---:|
| Chain | 0.7432 ms |
| Tree | 0.5147 ms |
| Star | 0.6432 ms |
| Random | 0.7662 ms |
| Hybrid | 0.8043 ms |

The framework demonstrates the ability to process different dependency structures within the synthetic evaluation environment.

The hybrid topology results provide preliminary evidence of generalization to an architecture family excluded from training and validation.

---

## Scalability Analysis

The dynamic model is evaluated across different service count ranges.

| Service Count | Scenarios | Current F1 | Future F1 | Future AP | Forward Time / Graph |
|---|---:|---:|---:|---:|---:|
| 5–10 | 6 | 59.20% | 32.14% | 37.03% | 0.3168 ms |
| 11–20 | 8 | 46.51% | 34.21% | 38.22% | 0.2946 ms |
| 21–50 | 31 | 73.16% | 51.54% | 45.77% | 0.5446 ms |
| 51–75 | 31 | 60.27% | 42.16% | 37.72% | 0.7757 ms |
| 76–100 | 24 | 62.34% | 41.43% | 35.06% | 1.0102 ms |

### Scalability Findings

- The framework supports variable-size graphs without requiring a separate model for each service count.
- Graphs containing up to 100 services are evaluated.
- Computational forward time generally increases with graph size.
- Predictive performance varies across service count groups.
- Scalability beyond 100 services remains untested.

Reported execution times represent average batched model forward time on CPU.

These measurements exclude preprocessing, network communication, dashboard rendering, and deployment overhead.

---

## Unseen Architecture Generalization

The framework evaluates generalization to previously unseen topology families and service counts.

| Metric | Unseen Topology | Unseen Service Counts |
|---|---:|---:|
| Test scenarios | 20 | 4 |
| Current F1 | 55.16% | 72.31% |
| Future F1 | 40.56% | 41.49% |
| Future AP | 36.70% | 51.83% |
| Forward Time / Graph | 0.8043 ms | 0.8002 ms |

These results demonstrate preliminary generalization within the synthetic benchmark without model retraining.

The unseen service count evaluation contains only four scenarios and requires further validation.

---

## Research Contributions

- Variable-size cloud dependency graph modeling.
- Support for 96 distinct service counts.
- Multi-topology synthetic fault propagation.
- Spatial-temporal operational defect prediction.
- Dependency-aware future cascade prediction.
- Architectural ablation against graph-free models.
- Independent unseen-topology evaluation.
- Unseen service count evaluation.
- Computational scalability benchmarking.
- Interactive cloud intelligence visualization.

The research contribution is the integration and evaluation of these capabilities rather than a claim that individual techniques are entirely new.

---

## Interactive Dashboard

CloudGraph AI provides an interactive Streamlit dashboard containing seven analytical sections.

### 1. Dynamic Cloud Intelligence

Provides an overview of the dynamic cloud dataset, independent evaluation results, model architecture, and research contributions.

![Cloud Intelligence](screenshots_v43/cloud_graph_ai_V4.3.png)

### 2. GNN Ablation Study

Compares graph-free, graph-based, and spatial-temporal neural network architectures.

![GNN Analysis](screenshots_v43/gnn_analysis_pt1.png)

![Model Complexity](screenshots_v43/gnn_ablation_pt2.png)

### 3. Dynamic Dependency Graph

Visualizes variable-size cloud dependency graphs, service relationships, and synthetic defect conditions.

![Graph Configuration](screenshots_v43/dependancy_pt1.png)

![Dynamic Dependency Graph](screenshots_v43/dependancy_graph.png)

![Service Status](screenshots_v43/dependancy_pt2.png)

Graph colors represent synthetic ground-truth labels rather than live model predictions.

### 4. Multiple Topology Evaluation

Displays model performance across chain, tree, star, random, and hybrid network architectures.

![Topology Analysis](screenshots_v43/topology_analysis.png)

### 5. Scalability Analysis

Displays predictive performance and computational forward time across different service count ranges.

![Scalability Analysis](screenshots_v43/scalability_analysis_pt1.png)

### 6. Unseen Architecture Generalization

Displays evaluation results for previously unseen topology families and service counts.

![Generalization](screenshots_v43/generalization.png)

### 7. Independent Model Performance

Displays independent test performance, classification metrics, and baseline comparisons.

![Model Performance](screenshots_v43/model_perfomance.png)

The dashboard visualizes saved synthetic evaluation outputs rather than performing live production cloud inference.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| Pandas | Data processing |
| NumPy | Numerical computation |
| Scikit-learn | Evaluation and preprocessing |
| PyTorch | Deep learning |
| PyTorch Geometric | Graph Neural Networks |
| GATv2 | Graph attention learning |
| GRU | Temporal sequence learning |
| NetworkX | Graph representation |
| Matplotlib | Graph and performance visualization |
| Streamlit | Interactive dashboard |
| Git | Version control |
| Git LFS | Repository large-file management |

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
│           ├── test/
│           ├── config.json
│           └── scenarios.json
│
├── experiments/
│   └── v43/
│       ├── ablation/
│       │   └── seed_42/
│       │       └── ablation_comparison.csv
│       ├── dynamic/
│       └── dynamic_test/
│           ├── test_summary.json
│           ├── topology_comparison.csv
│           ├── scalability_comparison.csv
│           └── generalization_comparison.csv
│
├── screenshots_v43/
│
├── app_v43.py
├── generate_dynamic_dataset_v43.py
├── train_ablation_v43.py
├── train_dynamic_v43.py
├── evaluate_dynamic_v43.py
├── requirements.txt
├── .gitignore
├── .gitattributes
└── README.md
```

The structure highlights the principal final-version implementation files and experimental outputs.

Additional development files may be retained in the repository for reproducibility.

---

## Installation and Execution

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

### Step 4: Launch CloudGraph AI

```powershell
.\venv\Scripts\python.exe -m streamlit run app_v43.py --server.port 8504
```

### Step 5: Open the Dashboard

Open the following address in your browser:

http://localhost:8504

The dashboard uses saved synthetic evaluation outputs.

No paid cloud service or external paid API is required.

A clean-clone installation has not been independently verified.

---

## Experimental Reproducibility

The repository includes scripts for:

- Dynamic synthetic dataset generation.
- Architectural ablation experiments.
- Dynamic graph model training.
- Independent dynamic model evaluation.
- Interactive dashboard visualization.

The trained model and saved evaluation results allow the dashboard to be launched without repeating the training process.

---

## Research Integrity

- Training, validation, and testing scenarios are separated.
- Model selection uses validation data.
- Held-out test data is not used for model optimization.
- Trained model checkpoints are preserved during independent evaluation.
- Test-based threshold optimization is not performed.
- Normalization parameters are not refitted using test data.
- Validation and independent test results are reported separately.
- Baseline comparisons are included where applicable.
- Class imbalance is explicitly acknowledged.
- Experimental limitations are clearly documented.
- Synthetic evaluation is distinguished from real-world validation.

---

## Limitations

- The framework is evaluated using synthetic cloud telemetry.
- Real-world production infrastructure validation is pending.
- Future cascade prediction is affected by significant class imbalance.
- Future cascade recall remains limited.
- Architectural ablation uses a single random seed.
- Independent testing of all ablation models remains future work.
- The additional contribution of GRU over GATv2 remains inconclusive.
- Unseen service count evaluation contains only four scenarios.
- Scalability beyond 100 services has not been established.
- Dashboard graph colors represent synthetic ground-truth labels.
- Multi-series dashboard charts should not be interpreted as summed performance scores.
- The dashboard displays saved evaluation outputs rather than live cloud inference.
- Reported computational times exclude end-to-end deployment overhead.
- The framework is a research prototype and is not production-ready.

---

## Future Scope

- Integration with real-world cloud monitoring platforms.
- Automatic dependency graph construction from live telemetry.
- Real-time graph inference and operational defect detection.
- Improved rare-event cascade prediction.
- Improved precision and recall.
- Additional classical machine learning baselines.
- Multi-seed independent ablation experiments.
- Larger and more complex cloud architectures.
- Adaptive graph learning.
- Integration with cloud cost management platforms.
- Integration of predictive payload protection.
- Automated preventive intervention recommendations.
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
| Dynamic model training | Completed |
| Independent dynamic model evaluation | Completed |
| Topology-wise evaluation | Completed |
| Scalability analysis | Completed |
| Unseen architecture evaluation | Completed |
| Interactive Streamlit dashboard | Completed |
| Real-world cloud validation | Future Work |
| Production deployment | Future Work |

---

## Conclusion

CloudGraph AI demonstrates the potential of combining graph-based deep learning and temporal intelligence for proactive cloud reliability research.

The framework supports variable-size cloud dependency graphs containing between 5 and 100 services across five different topology families.

Independent synthetic evaluation includes 100 held-out scenarios, 3,900 graph sequences, and 212,706 service observations.

The architectural ablation study demonstrates the importance of graph-based learning for future cascade prediction within the evaluated validation benchmark.

The framework achieves a current defect detection F1 score of 63.86% and a future cascade prediction F1 score of 44.50% on the independent dynamic test dataset.

The scalability and unseen-architecture evaluations provide preliminary evidence of the framework's ability to process heterogeneous cloud dependency structures.

CloudGraph AI provides a research foundation for predictive cloud reliability, dynamic dependency intelligence, operational defect detection, and future cascade analysis.

---

## Author

**Niranjan A**

GitHub: https://github.com/niranjanamarapu

Repository: https://github.com/niranjanamarapu/CloudGraphAI

---

CloudGraph AI | Graph Neural Networks | GATv2 | GRU | Machine Learning | Cloud Intelligence | AIOps | Predictive Analytics | Dynamic Graph Learning
