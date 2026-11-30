
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Cloud services in fixed order
services = [
    "API_Gateway",
    "Application_Server",
    "Database",
    "Cache",
    "Storage"
]

features = [
    "cpu_usage_scaled",
    "requests_scaled",
    "latency_ms_scaled",
    "cost_usd_scaled"
]

# Graph connections
# Database -> Application Server
# Cache -> Application Server
# Storage -> Application Server
# Application Server -> API Gateway

edge_index = torch.tensor([
    [2, 3, 4, 1],
    [1, 1, 1, 0]
], dtype=torch.long)

# Load datasets
train_df = pd.read_csv("data/train_data.csv")
test_df = pd.read_csv("data/test_data.csv")

# Create separate validation scenarios
train_ids, val_ids = train_test_split(
    train_df["scenario_id"].unique(),
    test_size=0.2,
    random_state=42
)

val_df = train_df[
    train_df["scenario_id"].isin(val_ids)
].copy()

train_df = train_df[
    train_df["scenario_id"].isin(train_ids)
].copy()

# Convert hourly records into graphs
def create_graphs(df):

    graphs = []

    for _, group in df.groupby(
        ["scenario_id", "hour"]
    ):

        group = group.set_index(
            "service"
        ).loc[services]

        x = torch.tensor(
            group[features].values,
            dtype=torch.float32
        )

        y = torch.tensor(
            group["future_cascade_risk"].values,
            dtype=torch.float32
        )

        # Evaluate only currently normal services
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


train_graphs = create_graphs(train_df)
val_graphs = create_graphs(val_df)
test_graphs = create_graphs(test_df)

print("Training graphs:", len(train_graphs))
print("Validation graphs:", len(val_graphs))
print("Testing graphs:", len(test_graphs))

# Create data loaders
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

# Define the GNN model
class CloudGNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = GCNConv(4, 32)
        self.conv2 = GCNConv(32, 32)
        self.output = nn.Linear(32, 1)

    def forward(self, x, edge_index):

        x = self.conv1(x, edge_index)
        x = torch.relu(x)

        x = self.conv2(x, edge_index)
        x = torch.relu(x)

        x = self.output(x)

        return x.squeeze(-1)


model = CloudGNN()

# Calculate class imbalance weight
normal_train = train_df[
    train_df["anomaly"] == 0
]

positive = int(
    normal_train["future_cascade_risk"].sum()
)

negative = len(normal_train) - positive

weight = negative / max(positive, 1)

print("\nPositive training records:", positive)
print("Negative training records:", negative)
print("Positive class weight:", round(weight, 2))

# Weighted loss function
criterion = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor(
        [weight], dtype=torch.float32
    )
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# Train the model
EPOCHS = 50
loss_history = []

print("\nTraining Graph Neural Network...")

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0

    for batch in train_loader:

        optimizer.zero_grad()

        logits = model(
            batch.x,
            batch.edge_index
        )

        if not batch.mask.any():
            continue

        loss = criterion(
            logits[batch.mask],
            batch.y[batch.mask]
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    loss_history.append(average_loss)

    if (epoch + 1) % 5 == 0:

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"| Loss: {average_loss:.4f}"
        )


# Obtain prediction scores
def get_predictions(loader):

    model.eval()

    probabilities = []
    labels = []

    with torch.no_grad():

        for batch in loader:

            logits = model(
                batch.x,
                batch.edge_index
            )

            probs = torch.sigmoid(
                logits[batch.mask]
            )

            probabilities.extend(
                probs.cpu().numpy()
            )

            labels.extend(
                batch.y[batch.mask].cpu().numpy()
            )

    return (
        np.array(probabilities),
        np.array(labels)
    )


# Select threshold using validation data
val_probs, val_labels = get_predictions(
    val_loader
)

best_threshold = 0.5
best_f1 = -1

for threshold in np.arange(0.05, 1.0, 0.05):

    predictions = (
        val_probs >= threshold
    ).astype(int)

    score = f1_score(
        val_labels,
        predictions,
        zero_division=0
    )

    if score > best_f1:

        best_f1 = score
        best_threshold = float(threshold)

print(
    "\nSelected threshold:",
    round(best_threshold, 2)
)

# Final evaluation on unseen test scenarios
test_probs, y_test = get_predictions(
    test_loader
)

y_pred = (
    test_probs >= best_threshold
).astype(int)

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

print("\n--- GNN MODEL RESULTS ---")

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1 Score:  {f1 * 100:.2f}%")

print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["No Risk", "Future Risk"],
    zero_division=0
))

cm = confusion_matrix(
    y_test, y_pred, labels=[0, 1]
)

print("\nConfusion Matrix:")
print(cm)

# Save model and prediction threshold
torch.save({
    "model_state_dict": model.state_dict(),
    "threshold": best_threshold,
    "services": services,
    "features": features
}, "data/gnn_model.pth")

# Save evaluation results
results = pd.DataFrame([{
    "model": "GNN",
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1
}])

results.to_csv(
    "data/gnn_results.csv",
    index=False
)

# Training loss graph
plt.figure(figsize=(8, 5))

plt.plot(
    range(1, EPOCHS + 1),
    loss_history
)

plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("GNN Training Loss")
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "data/gnn_training_loss.png",
    dpi=200
)

# Confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Risk", "Future Risk"]
)

display.plot(cmap="Blues")

plt.title("GNN - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    "data/gnn_confusion_matrix.png",
    dpi=200
)

print("\nGNN model and results saved successfully!")

plt.show()
