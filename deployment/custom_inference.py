
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GATv2Conv

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "experiments/v43/dynamic"

INPUT_DIM = 16
HIDDEN = 32
HEADS = 4
DROPOUT = 0.15
WINDOW = 6


class DynamicGATGRU(nn.Module):

    def __init__(self):
        super().__init__()

        self.projection = nn.Linear(INPUT_DIM, HIDDEN)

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

        h = h.permute(
            1, 0, 2
        ).reshape(t * n, HIDDEN)

        offsets = torch.arange(
            t, device=x.device
        ) * n

        temporal_edges = (
            edge_index[None, :, :]
            + offsets[:, None, None]
        ).permute(
            1, 0, 2
        ).reshape(2, -1)

        h = self.dropout(
            self.norm1(
                h + self.gat1(h, temporal_edges)
            ).relu()
        )

        h = self.dropout(
            self.norm2(
                h + self.gat2(h, temporal_edges)
            ).relu()
        )

        h = h.reshape(
            t, n, HIDDEN
        ).permute(
            1, 0, 2
        ).contiguous()

        _, hidden = self.gru(h)

        embedding = hidden[-1]

        current = self.current_head(embedding)

        future = self.future_head(
            torch.cat([
                embedding,
                torch.sigmoid(current)
            ], dim=-1)
        )

        return current, future


def load_model():

    model = DynamicGATGRU()

    checkpoint = torch.load(
        MODEL_DIR / "best_model.pth",
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    with np.load(
        MODEL_DIR / "normalization.npz"
    ) as data:

        mean = data["mean"].copy()
        std = data["std"].copy()

    return (
        model,
        mean,
        std,
        np.asarray(
            checkpoint["current_thresholds"]
        ),
        np.asarray(
            checkpoint["future_thresholds"]
        )
    )


@torch.inference_mode()
def predict_scenario(data, hour, resources):

    model, mean, std, ct, ft = resources

    hour = int(hour)

    sequence = data["x"][
        hour - WINDOW + 1:hour + 1
    ].astype(np.float32).copy()

    sequence[..., :8] = (
        sequence[..., :8] - mean
    ) / std

    sequence = np.transpose(
        sequence, (1, 0, 2)
    ).copy()

    x = torch.from_numpy(sequence)

    edges = torch.from_numpy(
        data["edge_index"]
    ).long()

    current, future = model(x, edges)

    current_scores = torch.sigmoid(
        current
    ).cpu().numpy()

    future_scores = torch.sigmoid(
        future
    ).cpu().numpy()

    return {
        "current_scores": current_scores,
        "future_scores": future_scores,
        "current_predictions": current_scores >= ct,
        "future_predictions": future_scores >= ft
    }
