
# CloudGraph AI

### Dynamic Cloud Defect Detection and Predictive Cascade Intelligence Using Graph Neural Networks

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-000000?logo=nextdotjs&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white)
![Architecture](https://img.shields.io/badge/Architecture-GATv2%20%2B%20GRU-purple)
![Version](https://img.shields.io/badge/Version-4.3-green)
![Status](https://img.shields.io/badge/Status-Research_Prototype-orange)

---

## Live Interactive Demo

Explore CloudGraph AI through a publicly deployed web application featuring custom cloud architectures, dynamic dependency graphs, predictive cascade analysis, service-level predictions, and comprehensive model performance evaluation.

**[Launch CloudGraph AI](https://cloud-graph-ai.vercel.app/)**

**[Backend API Documentation](https://cloudgraph-ai-api.onrender.com/docs)**

The application uses a Next.js frontend deployed on Vercel and a FastAPI backend deployed on Render.

The backend performs on-demand inference using trained GATv2 + GRU model weights on dynamically generated synthetic cloud telemetry.

The application does not require users to download datasets, install dependencies, or retrain the model to explore its capabilities.

---

## Project Overview

CloudGraph AI is a predictive cloud intelligence research framework designed to detect operational defects and predict future cascading failures across interconnected cloud services.

The framework integrates Graph Neural Networks (GNNs), Graph Attention Networks (GATv2), and Gated Recurrent Units (GRUs) to learn spatial dependencies and temporal patterns within cloud infrastructure.

Unlike fixed-size cloud dependency models, CloudGraph AI supports variable-size directed graphs containing between 5 and 100 services across five different network topology families.

The framework includes architectural ablation, independent model evaluation, computational scalability analysis, unseen architecture generalization, and a publicly deployed full-stack web application.

The interactive application enables users to generate custom cloud infrastructure configurations and obtain model predictions without repeating the training process.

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
| Historical observation window | 6 hours |
| Future prediction horizon | 4 hours |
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
- Four-hour future cascade prediction.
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
- Custom infrastructure generation.
- On-demand trained model inference.
- Interactive hierarchical dependency graphs.
- Automatic dependency-aware graph layout.
- Service-level defect and prediction score inspection.
- Publicly deployed Next.js frontend.
- FastAPI-based model inference backend.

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
9. Enable interactive infrastructure simulation and trained model inference through a publicly accessible application.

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
    J --> K["Trained Model and Evaluation Results"]
    K --> L["FastAPI Inference Backend"]
    L --> M["Next.js Web Application"]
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
| Training scenarios | 300 |
| Validation scenarios | 80 |
| Independent test scenarios | 100 |
| Minimum services | 5 |
| Maximum services | 100 |
| Unique service counts | 96 |
| Topology families | 5 |
| Simulation duration | 48 hours |
| Input features | 16 |
| Historical window | 6 hours |
| Prediction horizon | 4 hours |
| Defect categories | 6 |
| Future positive labels across dataset splits | 32,109 |

Training, validation, and testing are separated at the scenario level.

### Operational Telemetry Features

| Feature | Description |
|---|---|
| CPU Utilization | Computational resource usage |
| Request Volume | Number of incoming service requests |
| Latency | Service response time |
| Error Rate | Frequency of operational errors |
| Availability | Operational service availability |
| Payload Validity | Validity of transmitted data |
| Payload Age | Freshness of transmitted data |
| Operational Cost | Synthetic service operating cost |
| Service Identity | Eight one-hot encoded service identity features |

The eight operational features and eight service identity features form a 16-dimensional input representation for each service.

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

The proposed architecture combines graph attention-based spatial learning and recurrent temporal learning.

```mermaid
flowchart TD
    A["16-Dimensional Service Features"] --> B["Feature Projection"]
    B --> C["GATv2 Layer 1"]
    C --> D["GATv2 Layer 2"]
    D --> E["GRU Temporal Encoder"]
    E --> F["Current Defect Prediction Head"]
    E --> G["Future Cascade Prediction Head"]
    F --> G
    F --> H["Six Current Defect Outputs"]
    G --> I["Six Future Cascade Outputs"]
```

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

The future prediction head incorporates the learned temporal representation and current defect prediction scores.

The architecture supports variable-size dependency graphs without requiring a separate model for each service count.

### Dynamic Model Configuration

| Parameter | Configuration |
|---|---|
| Graph architecture | GATv2 |
| Temporal architecture | GRU |
| Input features | 16 |
| Hidden dimension | 32 |
| Graph attention layers | 2 |
| Attention heads | 4 |
| Historical window | 6 hours |
| Prediction horizon | 4 hours |
| Defect categories | 6 |
| Supported service counts | 5–100 |
| Trainable parameters | 14,060 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Training epochs | 20 |
| Best validation epoch | 20 |
| Classification strategy | Multi-label classification |
| Learning strategy | Multi-task learning |
| Threshold selection | Validation-based per-defect thresholds |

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

Precision, recall, F1 score, and average precision are macro-averaged across defect categories.

Accuracy is calculated across flattened binary label decisions.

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

These measurements exclude preprocessing, network communication, frontend rendering, and deployment overhead.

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

The evaluation groups may overlap.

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
- Dynamic infrastructure generation and on-demand model inference.
- Interactive cloud intelligence visualization through a publicly deployed full-stack application.

The research contribution is the integration and evaluation of these capabilities rather than a claim that individual techniques are entirely new.

---

## Full-Stack Application Architecture

CloudGraph AI uses a decoupled frontend and backend architecture.

The frontend provides infrastructure configuration, interactive graph visualization, and research analytics.

The backend handles synthetic infrastructure generation, feature preprocessing, trained model inference, and prediction response generation.

```mermaid
flowchart TD
    A["User Browser"] --> B["Next.js Frontend - Vercel"]
    B -->|"HTTPS POST Request"| C["FastAPI Backend - Render"]
    C --> D["Dynamic Infrastructure Generator"]
    D --> E["Synthetic Operational Telemetry"]
    E --> F["Feature Preprocessing"]
    F --> G["Trained GATv2 + GRU Model"]
    G --> H["Current Defect Predictions"]
    G --> I["Future Cascade Predictions"]
    H --> J["JSON Prediction Response"]
    I --> J
    J --> B
    B --> K["Interactive Dependency Graph"]
    B --> L["Service-Level Prediction Analysis"]
```

### Deployment Configuration

| Component | Configuration |
|---|---|
| Frontend | Next.js |
| Frontend language | TypeScript |
| User interface styling | Tailwind CSS |
| Backend | FastAPI |
| API server | Uvicorn |
| Model inference | PyTorch and PyTorch Geometric |
| Graph generation | NetworkX |
| Interactive graph visualization | React Flow |
| Hierarchical graph layout | Dagre |
| Research charts | Recharts |
| Frontend hosting | Vercel |
| Backend hosting | Render |
| Communication | HTTPS REST API |
| Data source | Synthetic cloud telemetry |
| Historical window | 6 hours |
| Prediction horizon | 4 hours |
| Supported services | 5–100 |

### Dynamic Infrastructure Configuration

Users can configure custom infrastructure scenarios using the following parameters.

| Parameter | Supported Configuration |
|---|---|
| Number of services | 5–100 |
| Network topology | Chain, Tree, Star, Random, Hybrid |
| Simulation seed | 0–999999 |
| Observation hour | 5–43 |

The backend generates the corresponding synthetic infrastructure and operational telemetry.

The trained model then performs current defect detection and future cascade prediction without retraining.

### Interactive Dependency Visualization

The dependency graph automatically arranges cloud services according to their directed relationships.

The visualization supports service selection, graph navigation, zooming, and individual prediction inspection.

| Node Color | Interpretation |
|---|---|
| Red | One or more current defects predicted |
| Orange | Future cascade predicted without a current defect |
| Green | No current or future defect predicted |

Graph colors represent trained model predictions on synthetic telemetry rather than synthetic ground-truth labels.

Current and future affected-service counts may overlap.

Service-level model scores are not calibrated probabilities.

---

## Public API

The inference backend is publicly accessible at:

https://cloudgraph-ai-api.onrender.com/

Interactive API documentation:

https://cloudgraph-ai-api.onrender.com/docs

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | API information |
| GET | /health | Backend health status |
| GET | /docs | Interactive API documentation |
| POST | /predict | Dynamic infrastructure generation and model inference |

### Example Prediction Request

Send a POST request to:

https://cloudgraph-ai-api.onrender.com/predict

```json
{
  "services": 8,
  "topology": "chain",
  "seed": 42,
  "hour": 20
}
```

### Prediction Response

The API returns:

- Number of infrastructure services.
- Selected network topology.
- Number of dependency relationships.
- Simulation seed and observation hour.
- Prediction horizon.
- Number of services with predicted current defects.
- Number of services with predicted future cascades.
- Number of services without predicted defects.
- Service-level current defect predictions.
- Service-level future cascade predictions.
- Service-level model scores.
- Infrastructure graph nodes.
- Directed dependency edges.

The backend loads existing trained model weights and normalization parameters.

No model retraining is required for individual prediction requests.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core machine learning implementation |
| Pandas | Data processing |
| NumPy | Numerical computation |
| Scikit-learn | Evaluation and preprocessing |
| PyTorch | Deep learning |
| PyTorch Geometric | Graph Neural Networks |
| GATv2 | Graph attention learning |
| GRU | Temporal sequence learning |
| NetworkX | Graph representation and generation |
| Matplotlib | Experimental visualization |
| Next.js | Frontend web application |
| React | Interactive user interface |
| TypeScript | Frontend development |
| Tailwind CSS | User interface styling |
| React Flow | Interactive dependency visualization |
| Dagre | Hierarchical graph layout |
| Recharts | Research data visualization |
| FastAPI | Backend model inference API |
| Uvicorn | API server |
| Vercel | Frontend deployment |
| Render | Backend deployment |
| Git | Version control |
| Git LFS | Repository large-file management |
| GitHub | Source code and research documentation |

---

## Repository Structure

```text
CloudGraphAI/
│
├── frontend/
│   ├── src/
│   │   └── app/
│   │       ├── page.tsx
│   │       ├── DependencyGraph.tsx
│   │       ├── layout.tsx
│   │       └── globals.css
│   ├── public/
│   ├── package.json
│   ├── package-lock.json
│   ├── next.config.ts
│   └── tsconfig.json
│
├── deployment/
│   ├── api.py
│   ├── custom_generator.py
│   └── custom_inference.py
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
│       │   ├── best_model.pth
│       │   └── normalization.npz
│       └── dynamic_test/
│           ├── test_summary.json
│           ├── topology_comparison.csv
│           ├── scalability_comparison.csv
│           └── generalization_comparison.csv
│
├── generate_dynamic_dataset_v43.py
├── train_ablation_v43.py
├── train_dynamic_v43.py
├── evaluate_dynamic_v43.py
├── requirements-api.txt
├── render.yaml
├── .gitignore
├── .gitattributes
└── README.md
```

The structure highlights the principal final-version implementation files, deployment components, trained model artifacts, and experimental outputs.

Additional historical development files may be retained in the repository for reproducibility.

---

## Installation and Execution

The publicly deployed application can be accessed directly without local installation:

https://cloud-graph-ai.vercel.app/

The following instructions are provided for developers and researchers who wish to execute the application locally.

### Prerequisites

- Python 3.10
- Node.js compatible with the frontend's Next.js version
- npm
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

### Step 3: Install Backend Dependencies

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements-api.txt
```

### Step 4: Start the FastAPI Backend

```powershell
.\venv\Scripts\python.exe -m uvicorn deployment.api:app --host 127.0.0.1 --port 8000
```

Local API documentation:

http://127.0.0.1:8000/docs

Backend health endpoint:

http://127.0.0.1:8000/health

Keep the backend terminal running.

### Step 5: Install Frontend Dependencies

Open a separate terminal from the project directory.

```powershell
cd frontend
npm.cmd install
```

### Step 6: Start the Next.js Frontend

```powershell
npm.cmd run dev
```

### Step 7: Open the Application

http://localhost:3000

The frontend connects to the local Python API by default.

The trained model checkpoint and normalization parameters must be available in their expected repository locations.

A clean-clone installation has not been independently verified.

---

## Cloud Deployment

### Frontend Deployment

The frontend is deployed on Vercel using the Next.js framework.

| Configuration | Value |
|---|---|
| Framework | Next.js |
| Root directory | frontend |
| Hosting platform | Vercel |
| Deployment environment | Production |
| Live application | https://cloud-graph-ai.vercel.app/ |

The following environment variable connects the frontend to the deployed backend.

```env
NEXT_PUBLIC_API_URL=https://cloudgraph-ai-api.onrender.com
```

### Backend Deployment

The backend is deployed on Render as a Python web service.

| Configuration | Value |
|---|---|
| Framework | FastAPI |
| Runtime | Python 3.10 |
| Hosting platform | Render |
| Dependency file | requirements-api.txt |
| Deployment configuration | render.yaml |
| Health endpoint | /health |
| Public backend | https://cloudgraph-ai-api.onrender.com/ |

Backend build command:

```bash
pip install -r requirements-api.txt
```

Backend start command:

```bash
python -m uvicorn deployment.api:app --host 0.0.0.0 --port $PORT
```

The current deployment uses free hosting plans.

Backend cold-start delays and hosting resource limitations may apply.

---

## Experimental Reproducibility

The repository includes scripts for:

- Dynamic synthetic dataset generation.
- Architectural ablation experiments.
- Dynamic graph model training.
- Independent dynamic model evaluation.
- Custom infrastructure generation.
- Trained model inference.
- Interactive dependency graph visualization.

### Principal Research Scripts

| File | Purpose |
|---|---|
| generate_dynamic_dataset_v43.py | Generate dynamic synthetic infrastructure datasets |
| train_ablation_v43.py | Train and compare ablation architectures |
| train_dynamic_v43.py | Train the final dynamic GATv2 + GRU model |
| evaluate_dynamic_v43.py | Evaluate the trained model on independent scenarios |
| deployment/custom_generator.py | Generate custom infrastructure scenarios |
| deployment/custom_inference.py | Load trained weights and perform model inference |
| deployment/api.py | Expose model inference through a REST API |

### Preserved Model Artifacts

| Artifact | Purpose |
|---|---|
| best_model.pth | Trained dynamic model checkpoint |
| normalization.npz | Training-derived feature normalization parameters |
| ablation_comparison.csv | Architectural ablation results |
| test_summary.json | Independent model evaluation summary |
| topology_comparison.csv | Topology-wise evaluation results |
| scalability_comparison.csv | Infrastructure scalability results |
| generalization_comparison.csv | Unseen architecture evaluation results |

The trained model and saved evaluation results allow the application to be launched without repeating the training process.

The research analytics use saved experimental results, while custom infrastructure predictions are generated through on-demand backend inference.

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
- Deployment inference uses existing trained model weights.
- Interactive prediction results are distinguished from saved experimental evaluation results.
- Computational model forward time is distinguished from end-to-end application response time.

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
- Interactive dependency graph predictions are based on synthetic telemetry rather than live production cloud data.
- Model prediction scores are not calibrated probabilities.
- Multi-series research charts should not be interpreted as summed performance scores.
- Reported computational times exclude end-to-end deployment overhead.
- Free-tier backend hosting may introduce cold-start delays and resource limitations.
- Maximum-size inference performance on the publicly hosted backend requires further verification.
- The public inference API is intended for research demonstration and has not undergone production-level security or load testing.
- The framework is a research prototype and is not production-ready.

---

## Future Scope

- Integration with real-world cloud monitoring platforms.
- Automatic dependency graph construction from live telemetry.
- Real-time graph inference using production cloud telemetry.
- Improved rare-event cascade prediction.
- Improved precision and recall.
- Additional classical machine learning baselines.
- Multi-seed independent ablation experiments.
- Larger and more complex cloud architectures.
- Adaptive graph learning.
- Explainable graph-based root cause identification.
- Prediction score calibration.
- Integration with cloud cost management platforms.
- Integration of predictive payload protection.
- Automated preventive intervention recommendations.
- Production-level scalability and performance testing.
- Production-grade API security and access management.
- Evaluation using real distributed-system telemetry.

---

## Conclusion

CloudGraph AI demonstrates the potential of combining graph-based deep learning and temporal intelligence for proactive cloud reliability research.

The framework supports variable-size cloud dependency graphs containing between 5 and 100 services across five different topology families.

Independent synthetic evaluation includes 100 held-out scenarios, 3,900 graph sequences, and 212,706 service observations.

The architectural ablation study demonstrates the importance of graph-based learning for future cascade prediction within the evaluated validation benchmark.

The framework achieves a current defect detection F1 score of 63.86% and a future cascade prediction F1 score of 44.50% on the independent dynamic test dataset.

The scalability and unseen-architecture evaluations provide preliminary evidence of the framework's ability to process heterogeneous cloud dependency structures.

The publicly deployed Next.js and FastAPI application extends the research framework into an interactive platform capable of custom infrastructure generation, trained model inference, and dependency-aware prediction visualization.

CloudGraph AI provides a research foundation for predictive cloud reliability, dynamic dependency intelligence, operational defect detection, and future cascade analysis.

---

## Author

**Niranjan A**

GitHub: https://github.com/niranjanamarapu

Repository: https://github.com/niranjanamarapu/CloudGraphAI

Live Application: https://cloud-graph-ai.vercel.app/

API Documentation: https://cloudgraph-ai-api.onrender.com/docs

---

CloudGraph AI | Graph Neural Networks | GATv2 | GRU | Machine Learning | Cloud Intelligence | AIOps | Predictive Analytics | Dynamic Graph Learning
