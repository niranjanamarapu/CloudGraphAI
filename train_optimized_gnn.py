
import copy
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    average_precision_score
)

# ==================================================
# REPRODUCIBILITY
# ==================================================

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# ==================================================
# LOAD ENHANCED DATASETS
# ==================================================

train = pd.read_csv("data/train_enhanced.csv")
test = pd.read_csv("data/test_enhanced.csv")

# ==================================================
# CLOUD SERVICES AND DEPENDENCIES
# ==================================================

services = [
    "API_Gateway",
    "Application_Server",
    "Database",
    "Cache",
    "Storage"
]

edge_index = torch.tensor([
    [2, 3, 4, 1],
    [1, 1, 1, 0]
], dtype=torch.long)

# ==================================================
# FEATURE SELECTION
# ==================================================

metrics = [
    "cpu_usage",
    "requests",
    "latency_ms",
    "cost_usd"
]

features = metrics.copy()

for metric in metrics:

    features.extend([
        f"{metric}_lag1",
        f"{metric}_change",
        f"{metric}_rolling_mean",
        f"{metric}_rolling_std",
        f"upstream_{metric}_max"
    ])

numeric_features = features.copy()

for service in services:

    column = f"service_{service}"

    train[column] = (
        train["service"] == service
    ).astype(int)

    test[column] = (
        test["service"] == service
    ).astype(int)

    features.append(column)

print("Total input features:", len(features))

# ==================================================
# SCENARIO-BASED VALIDATION SPLIT
# ==================================================

scenario_ids = sorted(
    train["scenario_id"].unique()
)

train_ids, val_ids = train_test_split(
    scenario_ids,
    test_size=0.2,
    random_state=42
)

training = train[
    train["scenario_id"].isin(train_ids)
].copy()

validation = train[
    train["scenario_id"].isin(val_ids)
].copy()

testing = test.copy()

# ==================================================
# FEATURE SCALING
# ==================================================

scaler = StandardScaler()

for frame in [training, validation, testing]:
    frame[numeric_features] = (
        frame[numeric_features].astype(float)
    )

training[numeric_features] = (
    scaler.fit_transform(
        training[numeric_features]
    )
)

validation[numeric_features] = (
    scaler.transform(
        validation[numeric_features]
    )
)

testing[numeric_features] = (
    scaler.transform(
        testing[numeric_features]
    )
)

# ==================================================
# CONVERT DATA INTO CLOUD GRAPHS
# ==================================================

def create_graphs(df):

    graphs = []

    for (scenario, hour), group in df.groupby(
        ["scenario_id", "hour"]
    ):

        if (
            len(group) != len(services)
            or set(group["service"]) != set(services)
        ):
            raise ValueError(
                f"Incomplete graph: {scenario}, {hour}"
            )

        group = (
            group.set_index("service")
            .loc[services]
            .reset_index()
        )

        x = torch.tensor(
            group[features].to_numpy(
                dtype=np.float32
            ),
            dtype=torch.float32
        )

        y = torch.tensor(
            group["future_cascade_risk"].values,
            dtype=torch.float32
        )

        mask = torch.tensor(
            group["anomaly"].values == 0,
            dtype=torch.bool
        )

        graph = Data(
            x=x,
            edge_index=edge_index,
            y=y,
            mask=mask
        )

        graphs.append(graph)

    return graphs


train_graphs = create_graphs(training)
val_graphs = create_graphs(validation)
test_graphs = create_graphs(testing)

print("\nTraining graphs:", len(train_graphs))
print("Validation graphs:", len(val_graphs))
print("Testing graphs:", len(test_graphs))

train_loader = DataLoader(
    train_graphs,
    batch_size=64,
    shuffle=True
)

val_loader = DataLoader(
    val_graphs,
    batch_size=64,
    shuffle=False
)

test_loader = DataLoader(
    test_graphs,
    batch_size=64,
    shuffle=False
)

# ==================================================
# OPTIMIZED GNN ARCHITECTURE
# ==================================================

class OptimizedGNN(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        self.conv1 = GCNConv(input_dim, 64)
        self.conv2 = GCNConv(64, 64)

        self.norm1 = nn.LayerNorm(64)
        self.norm2 = nn.LayerNorm(64)

        self.fc1 = nn.Linear(64, 32)
        self.fc2 = nn.Linear(32, 1)

        self.dropout = nn.Dropout(0.25)

    def forward(self, x, edge_index):

        h1 = self.conv1(x, edge_index)
        h1 = self.norm1(h1)
        h1 = F.relu(h1)

        h2 = self.conv2(
            self.dropout(h1),
            edge_index
        )

        h2 = self.norm2(h2)

        # Residual connection
        h2 = F.relu(h2 + h1)

        h2 = self.dropout(h2)

        output = self.fc1(h2)
        output = F.relu(output)
        output = self.dropout(output)

        output = self.fc2(output)

        return output.squeeze(-1)


model = OptimizedGNN(
    len(features)
).to(device)

# ==================================================
# CLASS IMBALANCE HANDLING
# ==================================================

all_labels = torch.cat([
    graph.y[graph.mask]
    for graph in train_graphs
])

positive = (all_labels == 1).sum().item()
negative = (all_labels == 0).sum().item()

if positive == 0 or negative == 0:
    raise ValueError(
        "Training requires both target classes."
    )

pos_weight = negative / positive

print("\nPositive training samples:", positive)
print("Negative training samples:", negative)
print("Positive class weight:", pos_weight)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor(
        [pos_weight],
        dtype=torch.float32,
        device=device
    )
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=0.0001
)

# ==================================================
# EVALUATION FUNCTION
# ==================================================

def evaluate(loader):

    model.eval()

    scores = []
    labels = []

    with torch.no_grad():

        for batch in loader:

            batch = batch.to(device)

            logits = model(
                batch.x,
                batch.edge_index
            )

            probabilities = torch.sigmoid(
                logits[batch.mask]
            )

            scores.extend(
                probabilities.cpu().numpy()
            )

            labels.extend(
                batch.y[batch.mask].cpu().numpy()
            )

    return (
        np.asarray(labels, dtype=int),
        np.asarray(scores)
    )


# ==================================================
# THRESHOLD OPTIMIZATION
# ==================================================

def optimize_threshold(labels, scores):

    best_threshold = 0.5
    best_f1 = -1

    for threshold in np.arange(
        0.05, 0.96, 0.01
    ):

        predictions = (
            scores >= threshold
        ).astype(int)

        score = f1_score(
            labels,
            predictions,
            zero_division=0
        )

        if score > best_f1:

            best_f1 = score
            best_threshold = threshold

    return best_threshold, best_f1


# ==================================================
# TRAINING WITH EARLY STOPPING
# ==================================================

epochs = 100
patience = 15

best_val_ap = -1
best_state = None
best_epoch = 0
wait = 0

train_losses = []
val_f1_scores = []
val_ap_scores = []

print("\nTraining optimized GNN...\n")

for epoch in range(1, epochs + 1):

    model.train()

    total_loss = 0
    total_samples = 0

    for batch in train_loader:

        batch = batch.to(device)

        if batch.mask.sum().item() == 0:
            continue

        optimizer.zero_grad()

        logits = model(
            batch.x,
            batch.edge_index
        )

        loss = criterion(
            logits[batch.mask],
            batch.y[batch.mask]
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        optimizer.step()

        count = batch.mask.sum().item()

        total_loss += loss.item() * count
        total_samples += count

    avg_loss = total_loss / max(
        total_samples, 1
    )

    val_labels, val_scores = evaluate(
        val_loader
    )

    threshold, val_f1 = optimize_threshold(
        val_labels,
        val_scores
    )

    val_ap = average_precision_score(
        val_labels,
        val_scores
    )

    train_losses.append(avg_loss)
    val_f1_scores.append(val_f1)
    val_ap_scores.append(val_ap)

    print(
        f"Epoch {epoch:03d} | "
        f"Loss: {avg_loss:.4f} | "
        f"Val F1: {val_f1:.4f} | "
        f"Val AP: {val_ap:.4f}"
    )

    if val_ap > best_val_ap:

        best_val_ap = val_ap

        best_state = copy.deepcopy(
            model.state_dict()
        )

        best_epoch = epoch
        wait = 0

    else:

        wait += 1

    if wait >= patience:

        print("\nEarly stopping activated.")
        break

# ==================================================
# RESTORE BEST MODEL
# ==================================================

model.load_state_dict(best_state)

val_labels, val_scores = evaluate(
    val_loader
)

best_threshold, best_val_f1 = (
    optimize_threshold(
        val_labels,
        val_scores
    )
)

print("\nBest epoch:", best_epoch)

print(
    "Best threshold:",
    round(best_threshold, 2)
)

print(
    "Validation F1:",
    round(best_val_f1 * 100, 2),
    "%"
)

# ==================================================
# TEST DATA EVALUATION
# ==================================================

y_test, test_scores = evaluate(
    test_loader
)

y_pred = (
    test_scores >= best_threshold
).astype(int)

accuracy = accuracy_score(
    y_test, y_pred
)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

ap = average_precision_score(
    y_test, test_scores
)

print("\nOPTIMIZED GNN RESULTS")
print("-" * 40)

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1-score:  {f1 * 100:.2f}%")
print(f"Average Precision: {ap * 100:.2f}%")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

print("\nConfusion Matrix:")
print(cm)

# ==================================================
# SAVE OPTIMIZED MODEL
# ==================================================

torch.save(
    {
        "model_state_dict": {
            key: value.detach().cpu()
            for key, value in
            model.state_dict().items()
        },
        "threshold": float(best_threshold),
        "features": features,
        "numeric_features": numeric_features,
        "services": services,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "input_dim": len(features),
        "hidden_dim": 64,
        "best_epoch": best_epoch,
        "train_scenarios": [
            int(x) for x in train_ids
        ],
        "validation_scenarios": [
            int(x) for x in val_ids
        ]
    },
    "data/optimized_gnn_model.pth"
)

# ==================================================
# SAVE MODEL PERFORMANCE
# ==================================================

results = pd.DataFrame([{
    "model": "Optimized GNN",
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "average_precision": ap
}])

results.to_csv(
    "data/optimized_gnn_results.csv",
    index=False
)

# ==================================================
# CONFUSION MATRIX
# ==================================================

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Future Risk"]
)

disp.plot(cmap="Blues")

plt.title("Optimized GNN Confusion Matrix")
plt.tight_layout()

plt.savefig(
    "data/optimized_gnn_confusion_matrix.png",
    dpi=300
)

# ==================================================
# TRAINING LOSS GRAPH
# ==================================================

plt.figure(figsize=(9, 5))

plt.plot(
    range(1, len(train_losses) + 1),
    train_losses,
    label="Training Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Optimized GNN Training Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "data/optimized_gnn_training_loss.png",
    dpi=300
)

# ==================================================
# VALIDATION PERFORMANCE GRAPH
# ==================================================

plt.figure(figsize=(9, 5))

plt.plot(
    val_f1_scores,
    label="Validation F1"
)

plt.plot(
    val_ap_scores,
    label="Validation Average Precision"
)

plt.xlabel("Epoch (zero-based)")
plt.ylabel("Score")
plt.title("Optimized GNN Validation Performance")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "data/optimized_gnn_validation.png",
    dpi=300
)

print("\nModel and results saved successfully.")

plt.show()
