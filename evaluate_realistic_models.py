
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve
)

# ==================================================
# CONFIGURATION
# ==================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

TARGET = "future_cascade_risk"

# ==================================================
# LOAD UNSEEN TEST DATASET
# ==================================================

test = pd.read_csv(
    "data/realistic_test_enhanced.csv",
    low_memory=False
)

test = test.sort_values(
    ["scenario_id", "hour", "service"]
).reset_index(drop=True)

print("\nFINAL TEST DATASET")
print("=" * 45)

print(
    "Unseen scenarios:",
    test["scenario_id"].nunique()
)

print("Total observations:", len(test))

# ==================================================
# LOAD RANDOM FOREST V2
# ==================================================

rf_checkpoint = joblib.load(
    "data/realistic_rf_model.pkl"
)

rf_model = rf_checkpoint["model"]
rf_features = rf_checkpoint["features"]
rf_threshold = rf_checkpoint["threshold"]

assert rf_checkpoint["target"] == TARGET

print("\nRandom Forest V2 loaded.")
print("RF threshold:", rf_threshold)

# ==================================================
# LOAD GNN V2
# ==================================================

gnn_checkpoint = torch.load(
    "data/realistic_gnn_model.pth",
    map_location="cpu"
)

gnn_features = gnn_checkpoint["features"]
numeric_features = gnn_checkpoint["numeric_features"]
services = gnn_checkpoint["services"]
edge_index = gnn_checkpoint["edge_index"]
gnn_threshold = gnn_checkpoint["threshold"]

assert gnn_checkpoint["target"] == TARGET
assert rf_features == gnn_features

# ==================================================
# RECREATE ORIGINAL GNN ARCHITECTURE
# ==================================================

class RealisticGNN(nn.Module):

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

        h2 = F.relu(h2 + h1)
        h2 = self.dropout(h2)

        output = self.fc1(h2)
        output = F.relu(output)
        output = self.dropout(output)
        output = self.fc2(output)

        return output.squeeze(-1)


gnn_model = RealisticGNN(
    len(gnn_features)
).to(device)

gnn_model.load_state_dict(
    gnn_checkpoint["model_state_dict"]
)

gnn_model.eval()

print("\nGNN V2 loaded.")
print("GNN threshold:", gnn_threshold)

# ==================================================
# RANDOM FOREST TEST PREDICTIONS
# ==================================================

test["rf_score"] = rf_model.predict_proba(
    test[rf_features]
)[:, 1]

test["rf_prediction"] = (
    test["rf_score"] >= rf_threshold
).astype(int)

# ==================================================
# APPLY SAVED GNN SCALING PARAMETERS
# ==================================================

gnn_test = test.copy()

means = np.asarray(
    gnn_checkpoint["scaler_mean"]
)

scales = np.asarray(
    gnn_checkpoint["scaler_scale"]
)

gnn_test[numeric_features] = (
    (
        gnn_test[numeric_features]
        .to_numpy(dtype=float) - means
    ) / scales
)

# ==================================================
# CREATE TEST GRAPHS
# ==================================================

graphs = []
graph_keys = []

for (scenario, hour), group in gnn_test.groupby(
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
        group[gnn_features].to_numpy(
            dtype=np.float32
        ),
        dtype=torch.float32
    )

    graphs.append(
        Data(
            x=x,
            edge_index=edge_index
        )
    )

    for service in services:

        graph_keys.append({
            "scenario_id": scenario,
            "hour": hour,
            "service": service
        })

loader = DataLoader(
    graphs,
    batch_size=128,
    shuffle=False
)

print("\nTest graphs:", len(graphs))

# ==================================================
# GNN TEST PREDICTIONS
# ==================================================

gnn_scores = []

with torch.no_grad():

    for batch in loader:

        batch = batch.to(device)

        logits = gnn_model(
            batch.x,
            batch.edge_index
        )

        scores = torch.sigmoid(logits)

        gnn_scores.extend(
            scores.cpu().numpy()
        )

gnn_predictions = pd.DataFrame(
    graph_keys
)

gnn_predictions["gnn_score"] = gnn_scores

gnn_predictions["gnn_prediction"] = (
    gnn_predictions["gnn_score"]
    >= gnn_threshold
).astype(int)

# Match both model predictions by service and time

test = test.merge(
    gnn_predictions,
    on=["scenario_id", "hour", "service"],
    how="left",
    validate="one_to_one"
)

assert test["gnn_score"].notna().all()

# ==================================================
# SELECT CURRENTLY NORMAL SERVICES
# ==================================================

evaluation = test[
    test["anomaly"] == 0
].copy()

y_true = evaluation[TARGET].astype(int)

print("\nTEST CLASS DISTRIBUTION")
print(y_true.value_counts())

print(
    "Cascade risk prevalence:",
    round(y_true.mean() * 100, 2),
    "%"
)

# ==================================================
# PERFORMANCE EVALUATION FUNCTION
# ==================================================

def calculate_results(
    name, labels, predictions, scores
):

    cm = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    results = {
        "model": name,

        "accuracy": accuracy_score(
            labels, predictions
        ),

        "precision": precision_score(
            labels,
            predictions,
            zero_division=0
        ),

        "recall": recall_score(
            labels,
            predictions,
            zero_division=0
        ),

        "f1_score": f1_score(
            labels,
            predictions,
            zero_division=0
        ),

        "average_precision": average_precision_score(
            labels, scores
        ),

        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp
    }

    print("\n" + name)
    print("=" * 45)

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "average_precision"
    ]:

        print(
            f"{metric}: "
            f"{results[metric] * 100:.2f}%"
        )

    print("\nConfusion Matrix:")
    print(cm)

    return results, cm


# ==================================================
# MAJORITY CLASS BASELINE
# ==================================================

baseline_predictions = np.zeros(
    len(y_true),
    dtype=int
)

baseline_scores = np.zeros(
    len(y_true)
)

baseline_results, baseline_cm = calculate_results(
    "No-Risk Baseline",
    y_true,
    baseline_predictions,
    baseline_scores
)

# ==================================================
# RANDOM FOREST FINAL RESULTS
# ==================================================

rf_results, rf_cm = calculate_results(
    "Random Forest V2",
    y_true,
    evaluation["rf_prediction"],
    evaluation["rf_score"]
)

# ==================================================
# GNN FINAL RESULTS
# ==================================================

gnn_results, gnn_cm = calculate_results(
    "GNN V2",
    y_true,
    evaluation["gnn_prediction"],
    evaluation["gnn_score"]
)

# ==================================================
# SAVE FINAL TEST RESULTS
# ==================================================

results = pd.DataFrame([
    baseline_results,
    rf_results,
    gnn_results
])

results.to_csv(
    "data/realistic_final_test_results.csv",
    index=False
)

prediction_columns = [
    "scenario_id",
    "hour",
    "service",
    "anomaly",
    TARGET,
    "rf_score",
    "rf_prediction",
    "gnn_score",
    "gnn_prediction"
]

test[prediction_columns].to_csv(
    "data/realistic_final_test_predictions.csv",
    index=False
)

# ==================================================
# GRAPH 1: FINAL MODEL COMPARISON
# ==================================================

metrics = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "average_precision"
]

comparison = results.set_index(
    "model"
)[metrics] * 100

ax = comparison.T.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("CloudGraph AI - Final Test Comparison")
plt.ylabel("Performance (%)")
plt.xlabel("Evaluation Metric")
plt.xticks(rotation=15)
plt.ylim(0, 110)
plt.grid(axis="y", alpha=0.3)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.1f",
        fontsize=8
    )

plt.tight_layout()

plt.savefig(
    "data/realistic_final_comparison.png",
    dpi=300
)

# ==================================================
# GRAPH 2: CONFUSION MATRIX COMPARISON
# ==================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5)
)

for ax, cm, name in [
    (axes[0], rf_cm, "Random Forest V2"),
    (axes[1], gnn_cm, "GNN V2")
]:

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "No Risk",
            "Cascade Risk"
        ]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(name)

fig.suptitle(
    "Final Test Confusion Matrices"
)

plt.tight_layout()

plt.savefig(
    "data/realistic_final_confusion_matrices.png",
    dpi=300
)

# ==================================================
# GRAPH 3: PRECISION-RECALL COMPARISON
# ==================================================

plt.figure(figsize=(9, 6))

for name, column in [
    ("Random Forest V2", "rf_score"),
    ("GNN V2", "gnn_score")
]:

    precision, recall, _ = (
        precision_recall_curve(
            y_true,
            evaluation[column]
        )
    )

    ap = average_precision_score(
        y_true,
        evaluation[column]
    )

    plt.plot(
        recall,
        precision,
        label=f"{name} (AP={ap:.3f})"
    )

plt.axhline(
    y_true.mean(),
    linestyle="--",
    color="gray",
    label="Positive class prevalence"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Final Test Precision-Recall Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "data/realistic_final_precision_recall.png",
    dpi=300
)

# ==================================================
# GRAPH 4: VALIDATION VS TEST PERFORMANCE
# ==================================================

rf_val = pd.read_csv(
    "data/realistic_rf_validation_results.csv"
)

gnn_val = pd.read_csv(
    "data/realistic_gnn_validation_results.csv"
)

validation_results = pd.concat(
    [rf_val, gnn_val],
    ignore_index=True
)

validation_results["evaluation"] = "Validation"

test_results = results[
    results["model"] != "No-Risk Baseline"
].copy()

test_results["evaluation"] = "Test"

generalization = pd.concat(
    [
        validation_results,
        test_results
    ],
    ignore_index=True
)

generalization.to_csv(
    "data/realistic_generalization_results.csv",
    index=False
)

pivot = generalization.pivot(
    index="model",
    columns="evaluation",
    values="f1_score"
) * 100

ax = pivot.plot(
    kind="bar",
    figsize=(8, 5)
)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.2f"
    )

plt.title("Validation vs Unseen Test F1-score")
plt.ylabel("F1-score (%)")
plt.xlabel("Model")
plt.xticks(rotation=0)
plt.ylim(0, 110)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "data/realistic_generalization.png",
    dpi=300
)

# ==================================================
# FINAL SUMMARY
# ==================================================

print("\nFINAL MODEL COMPARISON")
print("=" * 60)

summary = results[
    ["model"] + metrics
].copy()

summary[metrics] *= 100

print(
    summary.round(2).to_string(
        index=False
    )
)

print("\nAll test results saved successfully.")

print("No models were retrained.")
print("No classification thresholds were changed.")

print(
    "\nFINAL MODEL TESTING COMPLETED!"
)

plt.show()
