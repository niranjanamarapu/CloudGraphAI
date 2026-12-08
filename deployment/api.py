from functools import lru_cache
from typing import Literal

import numpy as np

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from deployment.custom_generator import simulate, TYPES, DEFECTS
from deployment.custom_inference import load_model, predict_scenario


app = FastAPI(
    title="CloudGraph AI API",
    version="4.3"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_model():
    return load_model()


class PredictionRequest(BaseModel):

    services: int = Field(default=8, ge=5, le=100)

    topology: Literal[
        "chain",
        "tree",
        "star",
        "random",
        "hybrid"
    ] = "chain"

    seed: int = Field(default=42, ge=0, le=999999)

    hour: int = Field(default=20, ge=5, le=43)


@app.get("/")
def home():
    return {
        "project": "CloudGraph AI",
        "version": "4.3",
        "status": "API running"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict(request: PredictionRequest):

    rng = np.random.default_rng(request.seed)

    data = simulate(
        request.services,
        request.topology,
        rng
    )

    results = predict_scenario(
        data,
        request.hour,
        get_model()
    )

    current = results["current_predictions"]
    future = results["future_predictions"]

    current_scores = results["current_scores"]
    future_scores = results["future_scores"]

    nodes = []

    for i in range(request.services):

        current_defects = [
            DEFECTS[j]
            for j in range(len(DEFECTS))
            if current[i, j]
        ]

        future_defects = [
            DEFECTS[j]
            for j in range(len(DEFECTS))
            if future[i, j]
        ]

        if current_defects:
            status = "critical"
        elif future_defects:
            status = "warning"
        else:
            status = "normal"

        nodes.append({
            "id": str(i),
            "label": TYPES[int(data["service_types"][i])],
            "status": status,
            "current_defects": current_defects,
            "future_defects": future_defects,
            "current_score": round(
                float(current_scores[i].max()) * 100, 2
            ),
            "future_score": round(
                float(future_scores[i].max()) * 100, 2
            )
        })

    edges = []

    for i, (source, target) in enumerate(
        data["edge_index"].T.tolist()
    ):

        edges.append({
            "id": f"edge-{i}",
            "source": str(source),
            "target": str(target)
        })

    return {
        "services": request.services,
        "topology": request.topology,
        "seed": request.seed,
        "hour": request.hour,
        "prediction_horizon": 4,
        "dependencies": len(edges),
        "current_defects": int(
            current.any(axis=1).sum()
        ),
        "future_cascades": int(
            future.any(axis=1).sum()
        ),
        "normal_services": int(
            (~current.any(axis=1) &
             ~future.any(axis=1)).sum()
        ),
        "nodes": nodes,
        "edges": edges,
        "data_source": "Synthetic telemetry",
        "model": "GATv2 + GRU"
    }