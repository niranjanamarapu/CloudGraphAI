
from pathlib import Path
import argparse
import json
import random

import numpy as np
import pandas as pd
import torch

from torch import nn
from torch_geometric.nn import GATv2Conv
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    f1_score
)

# =====================================================
# CONFIGURATION
# =====================================================

DATA = Path("data/v42/temporal")
OUT = Path("experiments/v42/gat_baseline")


# =====================================================
# DATASET LOADING
# =====================================================

class Windows(Dataset):

    def __init__(self, split):

        with np.load(DATA / f"{split}.npz") as d:

            self.x = torch.from_numpy(d["x"])

            self.y = torch.from_numpy(
                d["future_cascade"].astype("float32")
            )

            self.hours = d["anchor_hours"]

        self.n = len(self.hours)

    def __len__(self):

        return len(self.x) * self.n

    def __getitem__(self, i):

        s, j = divmod(i, self.n)

        return (
            self.x[s, self.hours[j]],
            self.y[s, j]
        )


# =====================================================
# GATv2 BASELINE ARCHITECTURE
# =====================================================

class GATBaseline(nn.Module):

    def __init__(
        self,
        features=8,
        hidden=64,
        defects=6
    ):

        super().__init__()

        self.project = nn.Linear(
            features,
            hidden
        )

        self.gat1 = GATv2Conv(
            hidden,
            hidden // 4,
            heads=4
        )

        self.gat2 = GATv2Conv(
            hidden,
            hidden // 4,
            heads=4
        )

        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)

        self.drop = nn.Dropout(0.15)

        self.head = nn.Linear(
            hidden,
            defects
        )

    def forward(self, x, edges):

        b, n, f = x.shape

        e = (
            edges[None]
            + torch.arange(
                b,
                device=x.device
            )[:, None, None] * n
        ).permute(1, 0, 2).reshape(2, -1)

        h = self.project(
            x.reshape(b * n, f)
        ).relu()

        h = self.drop(
            self.norm1(
                h + self.gat1(h, e)
            ).relu()
        )

        h = self.drop(
            self.norm2(
                h + self.gat2(h, e)
            ).relu()
        )

        return self.head(h).reshape(b, n, -1)


# =====================================================
# TRAINING
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=100
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=256
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=15
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4
    )

    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    torch.set_num_threads(args.threads)

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("CLOUDGRAPH AI V4.2 - GATv2 BASELINE")
    print("=" * 65)

    # -------------------------------------------------
    # LOAD CONFIGURATION AND GRAPH
    # -------------------------------------------------

    cfg = json.loads(
        (DATA / "config.json").read_text()
    )

    edges = torch.from_numpy(
        np.load(DATA / "edge_index.npy")
    ).long()

    train = Windows("train")
    val = Windows("validation")

    tr = DataLoader(
        train,
        batch_size=args.batch_size,
        shuffle=True
    )

    va = DataLoader(
        val,
        batch_size=args.batch_size
    )

    model = GATBaseline(
        len(cfg["features"]),
        64,
        len(cfg["defects"])
    )

    # -------------------------------------------------
    # CLASS IMBALANCE HANDLING
    # -------------------------------------------------

    pos = train.y.sum((0, 1, 2))

    neg = (
        train.y.numel() / len(pos)
        - pos
    )

    assert (pos > 0).all(), (
        "Missing positive training class"
    )

    weights = (neg / pos).sqrt()

    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=weights
    )

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.0001
    )

    best = -1.0
    stale = 0
    history = []

    print("Training samples:", len(train))
    print("Validation samples:", len(val))

    print(
        "Training positives per defect:",
        pos.tolist(),
        flush=True
    )

    print(
        "Positive class weights:",
        weights.tolist()
    )

    print(
        "Trainable parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )
    )

    print("\nTRAINING STARTED\n", flush=True)

    # -------------------------------------------------
    # EPOCH LOOP
    # -------------------------------------------------

    for epoch in range(1, args.epochs + 1):

        model.train()

        before = [
            v.detach().clone()
            for v in model.parameters()
        ]

        total = 0.0
        grad = 0.0

        for x, y in tr:

            opt.zero_grad()

            predictions = model(x, edges)

            loss = loss_fn(
                predictions,
                y
            )

            loss.backward()

            grad += float(
                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    5.0
                )
            )

            opt.step()

            total += loss.item() * len(x)

        # ---------------------------------------------
        # ACTUAL WEIGHT CHANGE MONITORING
        # ---------------------------------------------

        delta = sum(
            float(
                (v.detach() - old).abs().sum()
            )
            for v, old in zip(
                model.parameters(),
                before
            )
        ) / sum(
            v.numel()
            for v in model.parameters()
        )

        # ---------------------------------------------
        # VALIDATION
        # ---------------------------------------------

        model.eval()

        ys = []
        ps = []

        vl = 0.0

        with torch.no_grad():

            for x, y in va:

                z = model(x, edges)

                vl += (
                    loss_fn(z, y).item()
                    * len(x)
                )

                ys.append(y.numpy())

                ps.append(
                    z.sigmoid().numpy()
                )

        y = np.concatenate(ys).reshape(
            -1,
            len(pos)
        )

        s = np.concatenate(ps).reshape(
            -1,
            len(pos)
        )

        # ---------------------------------------------
        # VALIDATION METRICS
        # ---------------------------------------------

        ap = float(
            average_precision_score(
                y,
                s,
                average="micro"
            )
        )

        precision, recall, thresholds = (
            precision_recall_curve(
                y.ravel(),
                s.ravel()
            )
        )

        f = (
            2 * precision[:-1] * recall[:-1]
            / np.maximum(
                precision[:-1] + recall[:-1],
                1e-12
            )
        )

        k = int(f.argmax())

        threshold = float(thresholds[k])

        f1 = float(f[k])

        # ---------------------------------------------
        # SAVE TRAINING HISTORY
        # ---------------------------------------------

        row = {
            "epoch": epoch,
            "training_loss": total / len(train),
            "validation_loss": vl / len(val),
            "validation_micro_ap": ap,
            "validation_micro_f1": f1,
            "threshold": threshold,
            "gradient_norm": grad / len(tr),
            "mean_weight_change": delta
        }

        history.append(row)

        pd.DataFrame(history).to_csv(
            OUT / "history.csv",
            index=False
        )

        print(
            f"Epoch {epoch:03d} | "
            f"Loss {row['training_loss']:.5f} | "
            f"Val AP {ap:.4f} | "
            f"F1 {f1:.4f} | "
            f"Grad {row['gradient_norm']:.6f} | "
            f"Weight change {delta:.8f}",
            flush=True
        )

        # ---------------------------------------------
        # SAVE BEST MODEL
        # ---------------------------------------------

        if ap > best + 1e-5:

            best = ap
            stale = 0

            torch.save(
                {
                    "model_state_dict":
                        model.state_dict(),

                    "features":
                        cfg["features"],

                    "defects":
                        cfg["defects"],

                    "hidden": 64,

                    "threshold": threshold,

                    "epoch": epoch,

                    "validation_ap": ap
                },
                OUT / "best_model.pth"
            )

            metrics = pd.DataFrame({
                "defect": cfg["defects"],

                "average_precision":
                    average_precision_score(
                        y,
                        s,
                        average=None
                    ),

                "f1":
                    f1_score(
                        y,
                        s >= threshold,
                        average=None,
                        zero_division=0
                    )
            })

            metrics.to_csv(
                OUT / "best_validation_metrics.csv",
                index=False
            )

        else:

            stale += 1

        # ---------------------------------------------
        # EARLY STOPPING
        # ---------------------------------------------

        if stale >= args.patience:

            print(
                "\nEarly stopping activated",
                flush=True
            )

            break

    print("\n" + "=" * 65)
    print("GATv2 BASELINE TRAINING COMPLETED")
    print("=" * 65)

    print("Best validation AP:", best)
    print("Completed epochs:", len(history))
    print("Test split untouched")
    print("Results saved in:", OUT)
    print("=" * 65)


if __name__ == "__main__":

    main()

