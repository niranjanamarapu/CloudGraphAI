
from pathlib import Path
import json
import copy
import random

import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch_geometric.nn import GATv2Conv

from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    f1_score
)


# =====================================================
# 1. CONFIGURATION
# =====================================================

DATA = Path("data/v42/temporal")
OUT = Path("experiments/v42/multitask_gat_gru")

OUT.mkdir(parents=True, exist_ok=True)

config = json.loads(
    (DATA / "config.json").read_text()
)

FEATURES = config["features"]
SERVICES = config["services"]
DEFECTS = config["defects"]

WINDOW = config["window"]
SEED = config["seed"]

INPUT_DIM = len(FEATURES)
NUM_NODES = len(SERVICES)
NUM_DEFECTS = len(DEFECTS)

HIDDEN = 64
HEADS = 4
DROPOUT = 0.20

BATCH_SIZE = 128
EPOCHS = 60
PATIENCE = 15
LEARNING_RATE = 0.001

CURRENT_LOSS_WEIGHT = 0.5

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

edges = torch.tensor(
    np.load(DATA / "edge_index.npy"),
    dtype=torch.long,
    device=DEVICE
)

print("=" * 65)
print("CLOUDGRAPH AI V4.2 - MULTITASK GATv2 + GRU")
print("=" * 65)

print("Device:", DEVICE)
print("Input features:", INPUT_DIM)
print("Historical window:", WINDOW)
print("Prediction horizon:", config["horizon"])
print("Defect categories:", NUM_DEFECTS)


# =====================================================
# 2. TEMPORAL DATASET
# =====================================================

class MultiTaskDataset(Dataset):

    def __init__(self, split):

        with np.load(DATA / f"{split}.npz") as d:

            self.x = torch.from_numpy(
                d["x"].astype(np.float32)
            )

            self.current = torch.from_numpy(
                d["current_defects"].astype(np.float32)
            )

            self.future = torch.from_numpy(
                d["future_cascade"].astype(np.float32)
            )

            self.anchors = d["anchor_hours"].astype(int)
            self.scenario_ids = d["scenario_ids"]

        self.num_anchors = len(self.anchors)

        assert self.current.shape == self.future.shape

        assert self.x.shape[-1] == INPUT_DIM

        assert self.current.shape[1] == self.num_anchors

        assert self.anchors.min() >= WINDOW - 1

        assert self.anchors.max() < self.x.shape[1]

        assert torch.isfinite(self.x).all()

        assert (
            (self.current == 0) |
            (self.current == 1)
        ).all()

        assert (
            (self.future == 0) |
            (self.future == 1)
        ).all()

        print(
            split.upper(),
            "| Scenarios:", len(self.x),
            "| Samples:", len(self)
        )

    def __len__(self):

        return len(self.x) * self.num_anchors

    def __getitem__(self, index):

        scenario = index // self.num_anchors

        position = index % self.num_anchors

        hour = self.anchors[position]

        start = hour - WINDOW + 1

        sequence = self.x[
            scenario,
            start:hour + 1
        ]

        current_target = self.current[
            scenario,
            position
        ]

        future_target = self.future[
            scenario,
            position
        ]

        return (
            sequence,
            current_target,
            future_target
        )


train_data = MultiTaskDataset("train")
val_data = MultiTaskDataset("validation")

assert not (
    set(train_data.scenario_ids)
    & set(val_data.scenario_ids)
)

print("Scenario overlap: 0")

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# =====================================================
# 3. MULTITASK ARCHITECTURE
# =====================================================

class MultiTaskGATGRU(nn.Module):

    def __init__(self):

        super().__init__()

        self.input_projection = nn.Linear(
            INPUT_DIM,
            HIDDEN
        )

        self.gat1 = GATv2Conv(
            HIDDEN,
            HIDDEN // HEADS,
            heads=HEADS,
            concat=True,
            dropout=DROPOUT
        )

        self.gat2 = GATv2Conv(
            HIDDEN,
            HIDDEN // HEADS,
            heads=HEADS,
            concat=True,
            dropout=DROPOUT
        )

        self.norm1 = nn.LayerNorm(HIDDEN)
        self.norm2 = nn.LayerNorm(HIDDEN)

        self.dropout = nn.Dropout(DROPOUT)

        self.gru = nn.GRU(
            input_size=HIDDEN,
            hidden_size=HIDDEN,
            batch_first=True
        )

        # Task 1: Current defect detection

        self.current_head = nn.Sequential(
            nn.Linear(HIDDEN, 32),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(32, NUM_DEFECTS)
        )

        # Task 2: Future cascade prediction

        self.future_head = nn.Sequential(
            nn.Linear(
                HIDDEN + 2 * NUM_DEFECTS,
                HIDDEN
            ),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN, NUM_DEFECTS)
        )

    def forward(self, x, edge_index):

        b, t, n, f = x.shape

        h = self.input_projection(
            x.reshape(b * t * n, f)
        )

        # Independent graph for every hour.

        offsets = (
            torch.arange(
                b * t,
                device=x.device
            ) * n
        )

        batched_edges = (
            edge_index[None, :, :]
            + offsets[:, None, None]
        ).permute(1, 0, 2).reshape(2, -1)

        h = self.dropout(
            self.norm1(
                h + self.gat1(h, batched_edges)
            ).relu()
        )

        h = self.dropout(
            self.norm2(
                h + self.gat2(h, batched_edges)
            ).relu()
        )

        # Temporal sequence for every service.

        h = h.reshape(
            b, t, n, HIDDEN
        )

        sequence = h.permute(
            0, 2, 1, 3
        ).reshape(
            b * n, t, HIDDEN
        )

        _, hidden = self.gru(sequence)

        embedding = hidden[-1].reshape(
            b, n, HIDDEN
        )

        # Current defect prediction.

        current_logits = self.current_head(
            embedding
        )

        current_scores = torch.sigmoid(
            current_logits
        )

        # Aggregate predicted upstream defects.

        upstream_scores = []

        for destination in range(n):

            sources = edge_index[
                0,
                edge_index[1] == destination
            ]

            sources = torch.unique(
                sources[sources != destination]
            )

            if sources.numel() > 0:

                score = current_scores[
                    :, sources, :
                ].amax(dim=1)

            else:

                score = torch.zeros_like(
                    current_scores[:, destination]
                )

            upstream_scores.append(score)

        upstream_scores = torch.stack(
            upstream_scores,
            dim=1
        )

        # Only predicted defect scores are used.
        # Ground-truth labels never enter the model.

        combined = torch.cat(
            [
                embedding,
                current_scores,
                upstream_scores
            ],
            dim=-1
        )

        future_logits = self.future_head(
            combined
        )

        return current_logits, future_logits


model = MultiTaskGATGRU().to(DEVICE)

print(
    "Trainable parameters:",
    sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
)


# =====================================================
# 4. CLASS IMBALANCE HANDLING
# =====================================================

def calculate_weights(targets):

    positives = targets.sum(
        dim=(0, 1, 2)
    )

    total = (
        targets.numel() // NUM_DEFECTS
    )

    negatives = total - positives

    weights = torch.sqrt(
        negatives / positives.clamp(min=1)
    )

    return weights.clamp(
        min=1,
        max=100
    ).to(DEVICE)


current_weights = calculate_weights(
    train_data.current
)

future_weights = calculate_weights(
    train_data.future
)

print("Current defect weights:", current_weights)
print("Future cascade weights:", future_weights)

current_criterion = nn.BCEWithLogitsLoss(
    pos_weight=current_weights
)

future_criterion = nn.BCEWithLogitsLoss(
    pos_weight=future_weights
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=5
)


# =====================================================
# 5. VALIDATION METRICS
# =====================================================

def evaluate_scores(y, scores):

    rows = []
    thresholds = []

    for i, defect in enumerate(DEFECTS):

        actual = y[:, i]
        predicted = scores[:, i]

        ap = average_precision_score(
            actual,
            predicted
        )

        precision, recall, candidates = (
            precision_recall_curve(
                actual,
                predicted
            )
        )

        f1_values = (
            2 * precision[:-1] * recall[:-1]
            / (
                precision[:-1]
                + recall[:-1]
                + 1e-12
            )
        )

        best_index = int(
            np.argmax(f1_values)
        )

        threshold = float(
            candidates[best_index]
        )

        thresholds.append(threshold)

        binary = (
            predicted >= threshold
        ).astype(int)

        rows.append({
            "defect": defect,
            "average_precision": ap,
            "threshold": threshold,
            "f1": f1_score(
                actual,
                binary,
                zero_division=0
            )
        })

    table = pd.DataFrame(rows)

    binary_all = (
        scores >= np.array(thresholds)
    ).astype(int)

    return {
        "macro_ap": float(
            table["average_precision"].mean()
        ),
        "micro_ap": float(
            average_precision_score(
                y.ravel(),
                scores.ravel()
            )
        ),
        "macro_f1": float(
            table["f1"].mean()
        ),
        "micro_f1": float(
            f1_score(
                y.ravel(),
                binary_all.ravel(),
                zero_division=0
            )
        ),
        "thresholds": thresholds,
        "table": table
    }


# =====================================================
# 6. VALIDATION FUNCTION
# =====================================================

@torch.no_grad()
def validate():

    model.eval()

    current_targets = []
    current_scores = []

    future_targets = []
    future_scores = []

    for x, yc, yf in val_loader:

        x = x.to(DEVICE)

        pc, pf = model(x, edges)

        current_targets.append(
            yc.reshape(-1, NUM_DEFECTS).numpy()
        )

        future_targets.append(
            yf.reshape(-1, NUM_DEFECTS).numpy()
        )

        current_scores.append(
            torch.sigmoid(pc).cpu().reshape(
                -1, NUM_DEFECTS
            ).numpy()
        )

        future_scores.append(
            torch.sigmoid(pf).cpu().reshape(
                -1, NUM_DEFECTS
            ).numpy()
        )

    current_results = evaluate_scores(
        np.concatenate(current_targets),
        np.concatenate(current_scores)
    )

    future_results = evaluate_scores(
        np.concatenate(future_targets),
        np.concatenate(future_scores)
    )

    return current_results, future_results


# =====================================================
# 7. ARCHITECTURE SMOKE TEST
# =====================================================

x, yc, yf = next(iter(train_loader))

x = x[:2].to(DEVICE)
yc = yc[:2].to(DEVICE)
yf = yf[:2].to(DEVICE)

pc, pf = model(x, edges)

assert pc.shape == yc.shape
assert pf.shape == yf.shape

loss = (
    future_criterion(pf, yf)
    + CURRENT_LOSS_WEIGHT
    * current_criterion(pc, yc)
)

loss.backward()

gru_gradient = sum(
    p.grad.norm().item()
    for p in model.gru.parameters()
    if p.grad is not None
)

assert gru_gradient > 0

optimizer.zero_grad(set_to_none=True)

print("Current output shape:", tuple(pc.shape))
print("Future output shape:", tuple(pf.shape))
print("GRU gradient:", gru_gradient)
print("Multitask architecture test: PASSED")


# =====================================================
# 8. TRAINING
# =====================================================

best_ap = -1
best_epoch = 0
wait = 0

history = []

print("\nTRAINING STARTED")

for epoch in range(1, EPOCHS + 1):

    model.train()

    previous_weights = (
        model.input_projection.weight
        .detach().clone()
    )

    total_loss = 0
    total_current_loss = 0
    total_future_loss = 0
    total_gradient = 0

    for x, yc, yf in train_loader:

        x = x.to(DEVICE)
        yc = yc.to(DEVICE)
        yf = yf.to(DEVICE)

        optimizer.zero_grad(
            set_to_none=True
        )

        pc, pf = model(x, edges)

        current_loss = current_criterion(
            pc, yc
        )

        future_loss = future_criterion(
            pf, yf
        )

        loss = (
            future_loss
            + CURRENT_LOSS_WEIGHT
            * current_loss
        )

        if not torch.isfinite(loss):

            raise RuntimeError(
                "Nonfinite training loss"
            )

        loss.backward()

        gradient = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        optimizer.step()

        total_loss += loss.item()
        total_current_loss += current_loss.item()
        total_future_loss += future_loss.item()
        total_gradient += float(gradient)

    batches = len(train_loader)

    weight_change = (
        model.input_projection.weight.detach()
        - previous_weights
    ).abs().mean().item()

    current_result, future_result = validate()

    current_ap = current_result["macro_ap"]
    future_ap = future_result["macro_ap"]

    scheduler.step(future_ap)

    row = {
        "epoch": epoch,
        "training_loss": total_loss / batches,
        "current_loss": total_current_loss / batches,
        "future_loss": total_future_loss / batches,
        "current_macro_ap": current_ap,
        "current_macro_f1": current_result["macro_f1"],
        "future_macro_ap": future_ap,
        "future_micro_ap": future_result["micro_ap"],
        "future_macro_f1": future_result["macro_f1"],
        "future_micro_f1": future_result["micro_f1"],
        "gradient_norm": total_gradient / batches,
        "weight_change": weight_change,
        "learning_rate": optimizer.param_groups[0]["lr"]
    }

    history.append(row)

    pd.DataFrame(history).to_csv(
        OUT / "history.csv",
        index=False
    )

    print(
        f"Epoch {epoch:03d} "
        f"| Loss {row['training_loss']:.5f} "
        f"| Current AP {current_ap:.4f} "
        f"| Future AP {future_ap:.4f} "
        f"| Future F1 {future_result['macro_f1']:.4f} "
        f"| Grad {row['gradient_norm']:.6f} "
        f"| Weight change {weight_change:.8f}",
        flush=True
    )

    if future_ap > best_ap + 1e-6:

        best_ap = future_ap
        best_epoch = epoch
        wait = 0

        torch.save(
            {
                "model_state_dict": copy.deepcopy(
                    model.state_dict()
                ),
                "epoch": epoch,
                "features": FEATURES,
                "services": SERVICES,
                "defects": DEFECTS,
                "window": WINDOW,
                "horizon": config["horizon"],
                "hidden": HIDDEN,
                "heads": HEADS,
                "dropout": DROPOUT,
                "current_thresholds":
                    current_result["thresholds"],
                "future_thresholds":
                    future_result["thresholds"],
                "future_macro_ap": future_ap,
                "future_micro_ap":
                    future_result["micro_ap"],
                "future_macro_f1":
                    future_result["macro_f1"],
                "future_micro_f1":
                    future_result["micro_f1"]
            },
            OUT / "best_model.pth"
        )

        current_result["table"].to_csv(
            OUT / "current_validation_metrics.csv",
            index=False
        )

        future_result["table"].to_csv(
            OUT / "future_validation_metrics.csv",
            index=False
        )

    else:

        wait += 1

    if wait >= PATIENCE:

        print("\nEarly stopping activated")
        break


# =====================================================
# 9. FINAL VALIDATION RESULTS
# =====================================================

checkpoint = torch.load(
    OUT / "best_model.pth",
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

current_result, future_result = validate()

print("\n" + "=" * 65)
print("CURRENT DEFECT CLASSIFICATION")
print("=" * 65)

print(
    current_result["table"]
    .round(4)
    .to_string(index=False)
)

print(
    "Current macro AP:",
    round(current_result["macro_ap"], 4)
)

print(
    "Current macro F1:",
    round(current_result["macro_f1"], 4)
)

print("\n" + "=" * 65)
print("FUTURE CASCADE PREDICTION")
print("=" * 65)

print(
    future_result["table"]
    .round(4)
    .to_string(index=False)
)

print(
    "Future macro AP:",
    round(future_result["macro_ap"], 4)
)

print(
    "Future micro AP:",
    round(future_result["micro_ap"], 4)
)

print(
    "Future macro F1:",
    round(future_result["macro_f1"], 4)
)

print(
    "Future micro F1:",
    round(future_result["micro_f1"], 4)
)

print("Best epoch:", best_epoch)
print("Completed epochs:", len(history))

print("\nOriginal models preserved")
print("Original datasets unchanged")
print("Test dataset not accessed")
print("No oracle labels used as model inputs")
print("Results saved in:", OUT)

print("\nMULTITASK GATv2 + GRU TRAINING COMPLETED")

