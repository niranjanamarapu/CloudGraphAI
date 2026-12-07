from pathlib import Path
import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import torch

from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv

from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

parser = argparse.ArgumentParser()
parser.add_argument("--smoke", action="store_true")
parser.add_argument("--epochs", type=int, default=20)
args = parser.parse_args()

DATA = Path("data/v43/dynamic")
OUT = Path("experiments/v43/dynamic")

if args.smoke:
    DATA = DATA / "smoke"
    OUT = OUT / "smoke"

OUT.mkdir(parents=True, exist_ok=True)

config = json.loads(
    (DATA / "config.json").read_text()
)

WINDOW = config["window"]
INPUT_DIM = config["input_dim"]
DEFECTS = config["defects"]

HIDDEN = 32
HEADS = 4
DROPOUT = 0.15

BATCH_SIZE = 16
EPOCHS = 1 if args.smoke else args.epochs
PATIENCE = 5
SEED = 43

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("=" * 60)
print("CLOUDGRAPH AI V4.3 - DYNAMIC MODEL")
print("=" * 60)
print("Device:", DEVICE)
print("Input features:", INPUT_DIM)
print("Historical window:", WINDOW)
print("Epochs:", EPOCHS)

# ==========================================
# 2. LOAD VARIABLE-SIZE SCENARIOS
# ==========================================

def load_scenarios(split):

    scenarios = []

    for path in sorted(
        (DATA / split).glob("scenario_*.npz")
    ):

        with np.load(path) as d:

            scenarios.append({
                "id": int(path.stem.split("_")[-1]),
                "x": d["x"].astype(np.float32),
                "edges": d["edge_index"],
                "current": d["current"],
                "future": d["future"],
                "anchors": d["anchors"]
            })

    assert len(scenarios) == config["splits"][split]

    print(split, "scenarios:", len(scenarios))

    return scenarios


train = load_scenarios("train")
validation = load_scenarios("validation")

assert not (
    {s["id"] for s in train}
    & {s["id"] for s in validation}
)

# ==========================================
# 3. TRAINING-ONLY NORMALIZATION
# ==========================================

raw_train = np.concatenate([
    s["x"][..., :8].reshape(-1, 8)
    for s in train
])

mean = raw_train.mean(axis=0)
std = raw_train.std(axis=0)

std = np.maximum(std, 1e-6)

del raw_train

np.savez(
    OUT / "normalization.npz",
    mean=mean,
    std=std
)


def normalize(scenarios):

    for s in scenarios:

        s["x"][..., :8] = (
            s["x"][..., :8] - mean
        ) / std

        assert np.isfinite(s["x"]).all()


normalize(train)
normalize(validation)

# ==========================================
# 4. DYNAMIC GRAPH DATASET
# ==========================================

class DynamicDataset(torch.utils.data.Dataset):

    def __init__(self, scenarios):

        self.scenarios = scenarios

        self.indices = [
            (i, j)
            for i, s in enumerate(scenarios)
            for j in range(len(s["anchors"]))
        ]

    def __len__(self):

        return len(self.indices)

    def __getitem__(self, index):

        i, j = self.indices[index]

        s = self.scenarios[i]
        hour = int(s["anchors"][j])

        sequence = s["x"][
            hour - WINDOW + 1:hour + 1
        ]

        # Shape: nodes, time, features

        sequence = np.transpose(
            sequence, (1, 0, 2)
        ).copy()

        return Data(
            x=torch.from_numpy(sequence),
            edge_index=torch.from_numpy(
                s["edges"]
            ).long(),
            yc=torch.from_numpy(
                s["current"][j]
            ).float(),
            yf=torch.from_numpy(
                s["future"][j]
            ).float(),
            scenario_id=torch.tensor([s["id"]])
        )


train_data = DynamicDataset(train)
val_data = DynamicDataset(validation)

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Training graphs:", len(train_data))
print("Validation graphs:", len(val_data))

# ==========================================
# 5. SIZE-INDEPENDENT MODEL
# ==========================================

class DynamicGATGRU(nn.Module):

    def __init__(self):

        super().__init__()

        self.projection = nn.Linear(
            INPUT_DIM, HIDDEN
        )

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

        self.dropout = nn.Dropout(DROPOUT)

        self.gru = nn.GRU(
            HIDDEN,
            HIDDEN,
            batch_first=True
        )

        self.current_head = nn.Sequential(
            nn.Linear(HIDDEN, 32),
            nn.ReLU(),
            nn.Linear(32, 6)
        )

        self.future_head = nn.Sequential(
            nn.Linear(HIDDEN + 6, HIDDEN),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN, 6)
        )

    def forward(self, x, edge_index):

        n, t, f = x.shape

        h = self.projection(x).relu()

        # Independent graph for every hour.

        h = h.permute(
            1, 0, 2
        ).reshape(t * n, HIDDEN)

        offsets = (
            torch.arange(
                t, device=x.device
            ) * n
        )

        temporal_edges = (
            edge_index[None, :, :]
            + offsets[:, None, None]
        ).permute(
            1, 0, 2
        ).reshape(2, -1)

        h = self.dropout(
            self.norm1(
                h + self.gat1(
                    h, temporal_edges
                )
            ).relu()
        )

        h = self.dropout(
            self.norm2(
                h + self.gat2(
                    h, temporal_edges
                )
            ).relu()
        )

        h = h.reshape(
            t, n, HIDDEN
        ).permute(
            1, 0, 2
        ).contiguous()

        _, hidden = self.gru(h)

        embedding = hidden[-1]

        current = self.current_head(
            embedding
        )

        future = self.future_head(
            torch.cat([
                embedding,
                torch.sigmoid(current)
            ], dim=-1)
        )

        return current, future


model = DynamicGATGRU().to(DEVICE)

print(
    "Trainable parameters:",
    sum(p.numel() for p in model.parameters())
)

# ==========================================
# 6. CLASS IMBALANCE
# ==========================================

def class_weights(key):

    positive = np.zeros(6)
    total = 0

    for s in train:

        y = s[key].reshape(-1, 6)

        positive += y.sum(axis=0)
        total += len(y)

    weights = np.sqrt(
        (total - positive)
        / np.maximum(positive, 1)
    )

    return torch.tensor(
        np.clip(weights, 1, 100),
        dtype=torch.float32,
        device=DEVICE
    )


current_loss = nn.BCEWithLogitsLoss(
    pos_weight=class_weights("current")
)

future_loss = nn.BCEWithLogitsLoss(
    pos_weight=class_weights("future")
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=0.0001
)

# ==========================================
# 7. EVALUATION METRICS
# ==========================================

def metrics(y, scores, thresholds=None):

    ap = []

    for i in range(6):

        ap.append(
            average_precision_score(
                y[:, i], scores[:, i]
            )
            if y[:, i].sum() > 0
            else 0.0
        )

    if thresholds is None:

        thresholds = []

        for i in range(6):

            if y[:, i].sum() == 0:

                thresholds.append(1.1)
                continue

            p, r, candidates = (
                precision_recall_curve(
                    y[:, i], scores[:, i]
                )
            )

            f1 = (
                2 * p[:-1] * r[:-1]
                / (p[:-1] + r[:-1] + 1e-12)
            )

            thresholds.append(
                float(candidates[np.argmax(f1)])
            )

    binary = (
        scores >= np.array(thresholds)
    ).astype(int)

    return {
        "accuracy": float(
            accuracy_score(
                y.ravel(), binary.ravel()
            )
        ),
        "precision": float(
            precision_score(
                y, binary,
                average="macro",
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y, binary,
                average="macro",
                zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y, binary,
                average="macro",
                zero_division=0
            )
        ),
        "ap": float(np.mean(ap)),
        "thresholds": thresholds
    }


@torch.no_grad()
def predict(loader):

    model.eval()

    yc_all, yf_all = [], []
    pc_all, pf_all = [], []

    for batch in loader:

        batch = batch.to(DEVICE)

        pc, pf = model(
            batch.x, batch.edge_index
        )

        yc_all.append(batch.yc.cpu().numpy())
        yf_all.append(batch.yf.cpu().numpy())

        pc_all.append(
            torch.sigmoid(pc).cpu().numpy()
        )

        pf_all.append(
            torch.sigmoid(pf).cpu().numpy()
        )

    return tuple(
        np.concatenate(a)
        for a in [
            yc_all, yf_all,
            pc_all, pf_all
        ]
    )


# ==========================================
# 8. TRAINING
# ==========================================

best_ap = -1
wait = 0
history = []

start = time.perf_counter()

for epoch in range(1, EPOCHS + 1):

    model.train()

    total_loss = 0

    for batch in train_loader:

        batch = batch.to(DEVICE)

        optimizer.zero_grad()

        pc, pf = model(
            batch.x, batch.edge_index
        )

        assert pc.shape == batch.yc.shape
        assert pf.shape == batch.yf.shape

        loss = (
            future_loss(pf, batch.yf)
            + 0.5 * current_loss(
                pc, batch.yc
            )
        )

        assert torch.isfinite(loss)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 5.0
        )

        optimizer.step()

        total_loss += loss.item()

    yc, yf, pc, pf = predict(val_loader)

    current = metrics(yc, pc)
    future = metrics(yf, pf)

    row = {
        "epoch": epoch,
        "loss": total_loss / len(train_loader),
        "current_f1": current["f1"],
        "current_ap": current["ap"],
        "future_f1": future["f1"],
        "future_ap": future["ap"]
    }

    history.append(row)

    pd.DataFrame(history).to_csv(
        OUT / "history.csv",
        index=False
    )

    print(
        f"Epoch {epoch:02d} "
        f"| Loss {row['loss']:.4f} "
        f"| Current F1 {current['f1']:.4f} "
        f"| Future F1 {future['f1']:.4f} "
        f"| Future AP {future['ap']:.4f}",
        flush=True
    )

    if future["ap"] > best_ap + 1e-6:

        best_ap = future["ap"]
        wait = 0

        torch.save({
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "current_thresholds":
                current["thresholds"],
            "future_thresholds":
                future["thresholds"]
        }, OUT / "best_model.pth")

    else:

        wait += 1

    if wait >= PATIENCE:

        print("Early stopping")
        break


# ==========================================
# 9. FINAL VALIDATION
# ==========================================

checkpoint = torch.load(
    OUT / "best_model.pth",
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

yc, yf, pc, pf = predict(val_loader)

current = metrics(
    yc, pc,
    checkpoint["current_thresholds"]
)

future = metrics(
    yf, pf,
    checkpoint["future_thresholds"]
)

summary = {
    "best_epoch": checkpoint["epoch"],
    "training_seconds":
        time.perf_counter() - start,
    "current": current,
    "future": future
}

(OUT / "validation_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\nFINAL VALIDATION RESULTS")

for name, result in [
    ("Current defect detection", current),
    ("Future cascade prediction", future)
]:

    print("\n", name)

    for key, value in result.items():

        if key != "thresholds":
            print(key, round(value, 4))

print("\nBest epoch:", checkpoint["epoch"])
print("Results saved:", OUT)
print("Test dataset not accessed")
print("DYNAMIC MODEL TRAINING COMPLETED")