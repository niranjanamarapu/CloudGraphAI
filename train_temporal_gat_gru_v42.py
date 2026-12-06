
from pathlib import Path

import numpy as np
import torch

from torch import nn
from torch.utils.data import Dataset

import train_gat_baseline_v42 as baseline


# =====================================================
# CONFIGURATION
# =====================================================

DATA = Path("data/v42/temporal")

OUT = Path(
    "experiments/v42/temporal_gat_gru"
)

WINDOW = 6


# =====================================================
# TEMPORAL DATASET
# =====================================================

class TemporalWindows(Dataset):

    def __init__(self, split):

        with np.load(DATA / f"{split}.npz") as d:

            self.x = torch.from_numpy(
                d["x"].astype("float32")
            )

            self.y = torch.from_numpy(
                d["future_cascade"].astype("float32")
            )

            self.hours = d["anchor_hours"]

        self.n = len(self.hours)

        assert self.hours.min() >= WINDOW - 1

        assert self.hours.max() < self.x.shape[1]

        assert self.y.shape[:2] == (
            len(self.x),
            self.n
        )

        assert torch.isfinite(self.x).all()

        assert (
            (self.y == 0) | (self.y == 1)
        ).all()

    def __len__(self):

        return len(self.x) * self.n

    def __getitem__(self, i):

        scenario, j = divmod(i, self.n)

        hour = int(self.hours[j])

        start = hour - WINDOW + 1

        sequence = self.x[
            scenario,
            start:hour + 1
        ]

        target = self.y[scenario, j]

        return sequence, target


# =====================================================
# TEMPORAL GATv2 + GRU ARCHITECTURE
# =====================================================

class TemporalGATGRU(baseline.GATBaseline):

    def __init__(
        self,
        features=8,
        hidden=64,
        defects=6
    ):

        super().__init__(
            features,
            hidden,
            defects
        )

        self.gru = nn.GRU(
            input_size=features,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True
        )

        self.project = nn.Identity()

        self.temporal_norm = nn.LayerNorm(
            hidden
        )

    def forward(self, x, edges):

        # Input:
        # Batch x Hours x Services x Features

        b, t, n, f = x.shape

        # ---------------------------------------------
        # 1. TEMPORAL LEARNING
        # ---------------------------------------------

        sequence = x.permute(
            0, 2, 1, 3
        ).reshape(
            b * n, t, f
        )

        # Each service has its own
        # six-hour input sequence.

        _, hidden = self.gru(sequence)

        h = hidden[-1]

        h = self.temporal_norm(h)

        # ---------------------------------------------
        # 2. BATCHED GRAPH CONSTRUCTION
        # ---------------------------------------------

        e = (
            edges[None]
            + torch.arange(
                b,
                device=x.device
            )[:, None, None] * n
        ).permute(
            1, 0, 2
        ).reshape(2, -1)

        # ---------------------------------------------
        # 3. FIRST GRAPH ATTENTION LAYER
        # ---------------------------------------------

        h = self.drop(
            self.norm1(
                h + self.gat1(h, e)
            ).relu()
        )

        # ---------------------------------------------
        # 4. SECOND GRAPH ATTENTION LAYER
        # ---------------------------------------------

        h = self.drop(
            self.norm2(
                h + self.gat2(h, e)
            ).relu()
        )

        # ---------------------------------------------
        # 5. DEFECT-SPECIFIC PREDICTION
        # ---------------------------------------------

        logits = self.head(h)

        return logits.reshape(
            b, n, -1
        )


# =====================================================
# MODEL AND DATASET SMOKE TEST
# =====================================================

def smoke_test():

    print("=" * 65)
    print("CLOUDGRAPH AI V4.2 - TEMPORAL GATv2 + GRU")
    print("=" * 65)

    dataset = TemporalWindows("train")

    x, y = dataset[0]

    edges = torch.from_numpy(
        np.load(DATA / "edge_index.npy")
    ).long()

    model = TemporalGATGRU(
        features=x.shape[-1],
        hidden=64,
        defects=y.shape[-1]
    )

    prediction = model(
        x.unsqueeze(0),
        edges
    )

    assert prediction.shape == (
        1, 5, 6
    )

    assert torch.isfinite(prediction).all()

    # Verify gradient flow through GRU

    loss = nn.BCEWithLogitsLoss()(
        prediction,
        y.unsqueeze(0)
    )

    loss.backward()

    gru_gradient = sum(
        p.grad.abs().sum().item()
        for p in model.gru.parameters()
        if p.grad is not None
    )

    assert gru_gradient > 0

    print("Historical input shape:", tuple(x.shape))

    print("Target shape:", tuple(y.shape))

    print("Prediction shape:", tuple(prediction.shape))

    print("GRU gradient:", gru_gradient)

    print("Temporal architecture test: PASSED")

    print(
        "Trainable parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )
    )

    print("=" * 65)


# =====================================================
# TRAINING
# =====================================================

def main():

    smoke_test()

    # Reuse baseline training pipeline.
    # Original baseline files remain unchanged.

    baseline.Windows = TemporalWindows

    baseline.GATBaseline = TemporalGATGRU

    baseline.OUT = OUT

    baseline.main()

    print("\n" + "=" * 65)

    print("TEMPORAL GATv2 + GRU TRAINING COMPLETED")

    print("Historical window:", WINDOW)

    print("Prediction horizon: 4 hours")

    print("Original baseline preserved")

    print("Test dataset untouched")

    print("Results saved in:", OUT)

    print("=" * 65)


if __name__ == "__main__":

    main()

