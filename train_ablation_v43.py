from pathlib import Path
import json
import random
import time
import argparse

import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch_geometric.nn import GATv2Conv

from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)

# =====================================================
# 1. CONFIGURATION
# =====================================================

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--smoke", action="store_true")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

DATA = Path("data/v42/temporal_enhanced")
OUT = Path("experiments/v43/ablation")

if args.smoke:
    OUT = OUT / "smoke"
else:
    OUT = OUT / f"seed_{args.seed}"

OUT.mkdir(parents=True, exist_ok=True)

config = json.loads(
    (DATA / "config.json").read_text()
)

FEATURES = config["features"]
DEFECTS = config["defects"]
WINDOW = config["window"]

NUM_DEFECTS = len(DEFECTS)

# Remove upstream engineered features from ALL models
# to isolate the contribution of graph learning.

KEEP = [
    i for i, name in enumerate(FEATURES)
    if "_upstream_" not in name
]

INPUT_DIM = len(KEEP)

HIDDEN = 64
HEADS = 4
DROPOUT = 0.20

BATCH_SIZE = 128
EPOCHS = 1 if args.smoke else args.epochs
PATIENCE = 8
SEED = args.seed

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
print("CLOUDGRAPH AI V4.3 - ABLATION STUDY")
print("=" * 65)

print("Device:", DEVICE)
print("Original features:", len(FEATURES))
print("Controlled features:", INPUT_DIM)
print("Historical window:", WINDOW)
print("Prediction horizon:", config["horizon"])
print("Epochs:", EPOCHS)

# =====================================================
# 2. DATASET
# =====================================================

class AblationDataset(Dataset):

    def __init__(self, split):

        with np.load(DATA / f"{split}.npz") as d:

            self.x = torch.from_numpy(
                d["x"][..., KEEP].astype(np.float32)
            )

            self.current = torch.from_numpy(
                d["current_defects"].astype(np.float32)
            )

            self.future = torch.from_numpy(
                d["future_cascade"].astype(np.float32)
            )

            self.anchors = d["anchor_hours"].astype(int)
            self.scenario_ids = d["scenario_ids"]

        if args.smoke:
            self.x = self.x[:8]
            self.current = self.current[:8]
            self.future = self.future[:8]
            self.scenario_ids = self.scenario_ids[:8]

        self.num_anchors = len(self.anchors)

        assert torch.isfinite(self.x).all()
        assert self.current.shape == self.future.shape
        assert self.anchors.min() >= WINDOW - 1
        assert self.anchors.max() < self.x.shape[1]
        assert self.current.shape[1] == self.num_anchors
        assert self.current.shape[-1] == NUM_DEFECTS

        print(
            split,
            "| Scenarios:", len(self.x),
            "| Samples:", len(self)
        )

    def __len__(self):

        return len(self.x) * self.num_anchors

    def __getitem__(self, index):

        scenario = index // self.num_anchors
        position = index % self.num_anchors

        hour = self.anchors[position]

        x = self.x[
            scenario,
            hour - WINDOW + 1:hour + 1
        ]

        return (
            x,
            self.current[scenario, position],
            self.future[scenario, position]
        )


train_data = AblationDataset("train")
val_data = AblationDataset("validation")

assert not (
    set(train_data.scenario_ids)
    & set(val_data.scenario_ids)
)

print("Scenario overlap: 0")

val_loader = DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# =====================================================
# 3. UNIFIED ABLATION ARCHITECTURE
# =====================================================

class AblationModel(nn.Module):

    def __init__(self, use_graph, use_gru):

        super().__init__()

        self.use_graph = use_graph
        self.use_gru = use_gru

        self.projection = nn.Linear(
            INPUT_DIM, HIDDEN
        )

        self.dropout = nn.Dropout(DROPOUT)

        if use_graph:

            self.gat1 = GATv2Conv(
                HIDDEN,
                HIDDEN // HEADS,
                heads=HEADS,
                dropout=DROPOUT
            )

            self.gat2 = GATv2Conv(
                HIDDEN,
                HIDDEN // HEADS,
                heads=HEADS,
                dropout=DROPOUT
            )

            self.norm1 = nn.LayerNorm(HIDDEN)
            self.norm2 = nn.LayerNorm(HIDDEN)

        if use_gru:

            self.gru = nn.GRU(
                HIDDEN,
                HIDDEN,
                batch_first=True
            )

        self.current_head = nn.Sequential(
            nn.Linear(HIDDEN, 32),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(32, NUM_DEFECTS)
        )

        self.future_head = nn.Sequential(
            nn.Linear(
                HIDDEN + NUM_DEFECTS,
                HIDDEN
            ),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN, NUM_DEFECTS)
        )

    def forward(self, x, edge_index):

        if not self.use_gru:
            x = x[:, -1:, :, :]

        b, t, n, f = x.shape

        h = self.projection(
            x.reshape(b * t * n, f)
        ).relu()

        if self.use_graph:

            offsets = (
                torch.arange(
                    b * t,
                    device=x.device
                ) * n
            )

            batched_edges = (
                edge_index[None, :, :]
                + offsets[:, None, None]
            ).permute(
                1, 0, 2
            ).reshape(2, -1)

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

        h = h.reshape(b, t, n, HIDDEN)

        if self.use_gru:

            sequence = h.permute(
                0, 2, 1, 3
            ).reshape(
                b * n, t, HIDDEN
            )

            _, hidden = self.gru(sequence)

            embedding = hidden[-1].reshape(
                b, n, HIDDEN
            )

        else:

            embedding = h[:, -1]

        current = self.current_head(embedding)

        combined = torch.cat(
            [
                embedding,
                torch.sigmoid(current)
            ],
            dim=-1
        )

        future = self.future_head(combined)

        return current, future


# =====================================================
# 4. CLASS IMBALANCE
# =====================================================

def calculate_weights(targets):

    positives = targets.sum(dim=(0, 1, 2))

    total = targets.numel() // NUM_DEFECTS

    negatives = total - positives

    return torch.sqrt(
        negatives / positives.clamp(min=1)
    ).clamp(
        min=1,
        max=100
    ).to(DEVICE)


current_loss_fn = nn.BCEWithLogitsLoss(
    pos_weight=calculate_weights(
        train_data.current
    )
)

future_loss_fn = nn.BCEWithLogitsLoss(
    pos_weight=calculate_weights(
        train_data.future
    )
)

# =====================================================
# 5. METRICS
# =====================================================

def calculate_metrics(y, scores):

    thresholds = []
    ap_values = []

    for i in range(NUM_DEFECTS):

        actual = y[:, i]
        predicted = scores[:, i]

        if actual.sum() == 0:

            thresholds.append(1.0)
            ap_values.append(0.0)
            continue

        ap_values.append(
            average_precision_score(
                actual, predicted
            )
        )

        precision, recall, candidates = (
            precision_recall_curve(
                actual, predicted
            )
        )

        f1 = (
            2 * precision[:-1] * recall[:-1]
            / (
                precision[:-1]
                + recall[:-1]
                + 1e-12
            )
        )

        thresholds.append(
            float(candidates[np.argmax(f1)])
        )

    binary = (
        scores >= np.array(thresholds)
    ).astype(int)

    return {
        "accuracy": accuracy_score(
            y.ravel(), binary.ravel()
        ),
        "precision": precision_score(
            y, binary,
            average="macro",
            zero_division=0
        ),
        "recall": recall_score(
            y, binary,
            average="macro",
            zero_division=0
        ),
        "f1": f1_score(
            y, binary,
            average="macro",
            zero_division=0
        ),
        "ap": float(np.mean(ap_values)),
        "thresholds": thresholds
    }


# =====================================================
# 6. VALIDATION
# =====================================================

@torch.no_grad()
def evaluate(model):

    model.eval()

    yc_all = []
    yf_all = []
    pc_all = []
    pf_all = []

    inference_time = 0.0

    for x, yc, yf in val_loader:

        x = x.to(DEVICE)

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()

        pc, pf = model(x, edges)

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        inference_time += (
            time.perf_counter() - start
        )

        yc_all.append(
            yc.reshape(-1, NUM_DEFECTS).numpy()
        )

        yf_all.append(
            yf.reshape(-1, NUM_DEFECTS).numpy()
        )

        pc_all.append(
            torch.sigmoid(pc).cpu()
            .reshape(-1, NUM_DEFECTS).numpy()
        )

        pf_all.append(
            torch.sigmoid(pf).cpu()
            .reshape(-1, NUM_DEFECTS).numpy()
        )

    current = calculate_metrics(
        np.concatenate(yc_all),
        np.concatenate(pc_all)
    )

    future = calculate_metrics(
        np.concatenate(yf_all),
        np.concatenate(pf_all)
    )

    return current, future, inference_time


# =====================================================
# 7. TRAIN ALL FOUR MODELS
# =====================================================

MODELS = {
    "MLP": (False, False),
    "GRU": (False, True),
    "GATv2": (True, False),
    "GATv2_GRU": (True, True)
}

results = []

for name, settings in MODELS.items():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED)
    )

    model = AblationModel(
        *settings
    ).to(DEVICE)

    model_dir = OUT / name
    model_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.0001
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=5
        )
    )

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\n" + "=" * 65)
    print("TRAINING:", name)
    print("Parameters:", parameters)
    print("=" * 65)

    best_ap = -1
    wait = 0
    history = []

    start_training = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):

        model.train()

        total_loss = 0.0

        for x, yc, yf in train_loader:

            x = x.to(DEVICE)
            yc = yc.to(DEVICE)
            yf = yf.to(DEVICE)

            optimizer.zero_grad()

            pc, pf = model(x, edges)

            assert pc.shape == yc.shape
            assert pf.shape == yf.shape

            loss = (
                future_loss_fn(pf, yf)
                + 0.5 * current_loss_fn(pc, yc)
            )

            assert torch.isfinite(loss)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0
            )

            optimizer.step()

            total_loss += loss.item()

        current, future, inference = evaluate(
            model
        )

        scheduler.step(future["ap"])

        history.append({
            "epoch": epoch,
            "loss": total_loss / len(train_loader),
            "current_f1": current["f1"],
            "current_ap": current["ap"],
            "future_f1": future["f1"],
            "future_ap": future["ap"]
        })

        pd.DataFrame(history).to_csv(
            model_dir / "history.csv",
            index=False
        )

        print(
            f"Epoch {epoch:03d} "
            f"| Current F1 {current['f1']:.4f} "
            f"| Future F1 {future['f1']:.4f} "
            f"| Future AP {future['ap']:.4f}",
            flush=True
        )

        if future["ap"] > best_ap + 1e-6:

            best_ap = future["ap"]
            wait = 0

            torch.save(
                {
                    "model_state_dict":
                        model.state_dict(),
                    "epoch": epoch,
                    "features": [
                        FEATURES[i] for i in KEEP
                    ],
                    "current_thresholds":
                        current["thresholds"],
                    "future_thresholds":
                        future["thresholds"]
                },
                model_dir / "best_model.pth"
            )

        else:

            wait += 1

        if wait >= PATIENCE:

            print("Early stopping")
            break

    training_time = (
        time.perf_counter() - start_training
    )

    checkpoint = torch.load(
        model_dir / "best_model.pth",
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    current, future, inference = evaluate(model)

    row = {
        "model": name,
        "parameters": parameters,
        "best_epoch": checkpoint["epoch"],
        "training_seconds": training_time,
        "validation_forward_seconds": inference
    }

    for task, metrics in [
        ("current", current),
        ("future", future)
    ]:

        for metric, value in metrics.items():

            if metric != "thresholds":

                row[f"{task}_{metric}"] = value

    results.append(row)

    pd.DataFrame(results).to_csv(
        OUT / "ablation_comparison.csv",
        index=False
    )

# =====================================================
# 8. FINAL COMPARISON
# =====================================================

comparison = pd.DataFrame(results)

print("\n" + "=" * 65)
print("FINAL ABLATION COMPARISON")
print("=" * 65)

print(
    comparison[
        [
            "model",
            "parameters",
            "current_f1",
            "current_ap",
            "future_f1",
            "future_ap",
            "training_seconds"
        ]
    ].round(4).to_string(index=False)
)

print("\nResults saved:", OUT)
print("Original V4.2 files unchanged")
print("Test dataset not accessed")
print("ABLATION STUDY COMPLETED")