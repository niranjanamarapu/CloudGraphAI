from pathlib import Path
import json

import pandas as pd
import streamlit as st
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt

from custom_generator import simulate
from custom_inference import load_model, predict_scenario

st.set_page_config(
    page_title="CloudGraph AI V4.3",
    page_icon="☁️",
    layout="wide"
)

ROOT = Path("experiments/v43")
DATA = Path("data/v43/dynamic")
TEST = ROOT / "dynamic_test"

ablation = pd.read_csv(
    ROOT / "ablation/seed_42/ablation_comparison.csv"
)

topology = pd.read_csv(
    TEST / "topology_comparison.csv"
)

scalability = pd.read_csv(
    TEST / "scalability_comparison.csv"
)

generalization = pd.read_csv(
    TEST / "generalization_comparison.csv"
)

summary = json.loads(
    (TEST / "test_summary.json").read_text()
)

scenarios = pd.DataFrame(
    json.loads(
        (DATA / "scenarios.json").read_text()
    )
)

config = json.loads(
    (DATA / "config.json").read_text()
)

st.sidebar.title("CloudGraph AI")
st.sidebar.caption("Version 4.3")

page = st.sidebar.radio(
    "Navigation",
    [
        "Cloud Intelligence",
        "GNN Ablation Study",
        "Dynamic Dependency Graph",
        "Topology Analytics",
        "Scalability Analytics",
        "Generalization",
        "Model Performance"
    ]
)

st.sidebar.divider()
st.sidebar.caption(
    "Synthetic research benchmark"
)

st.sidebar.caption(
    "GATv2 + GRU | PyTorch Geometric"
)

st.title("CloudGraph AI V4.3")

st.caption(
    "Dynamic Cloud Defect Prediction "
    "and Cascade Intelligence"
)


def show_percent(value):
    return f"{value * 100:.2f}%"


def display_metrics(prefix):

    columns = st.columns(5)

    for column, key, label in zip(
        columns,
        ["accuracy", "precision", "recall", "f1", "ap"],
        ["Accuracy", "Precision", "Recall", "Macro F1", "Macro AP"]
    ):

        column.metric(
            label,
            show_percent(summary[f"{prefix}_{key}"])
        )


# ==========================================
# PAGE 1 - CLOUD INTELLIGENCE
# ==========================================

if page == "Cloud Intelligence":

    st.header("Dynamic Cloud Intelligence")

    a, b, c, d = st.columns(4)

    a.metric("Total Scenarios", len(scenarios))

    b.metric(
        "Unique Graph Sizes",
        scenarios["services"].nunique()
    )

    c.metric(
        "Topology Families",
        scenarios["topology"].nunique()
    )

    d.metric(
        "Maximum Services",
        int(scenarios["services"].max())
    )

    st.subheader("Independent Evaluation")

    a, b, c, d = st.columns(4)

    a.metric(
        "Test Scenarios",
        summary["scenarios"]
    )

    b.metric(
        "Graph Sequences",
        f"{summary['graphs']:,}"
    )

    c.metric(
        "Service Observations",
        f"{summary['service_observations']:,}"
    )

    d.metric(
        "Forward Time / Graph",
        f"{summary['mean_forward_ms_per_graph']:.3f} ms"
    )

    st.subheader("Current Defect Detection")
    display_metrics("current")

    st.subheader("Future Cascade Prediction")
    display_metrics("future")

    st.subheader("V4.3 Research Contributions")

    st.markdown("""
    - Controlled four-model architectural ablation.
    - Variable-size directed dependency graphs.
    - Multiple cloud topology families.
    - Multi-hop synthetic fault propagation.
    - Independent unseen-topology evaluation.
    - Graph-size-independent model architecture.
    """)

    st.info(
        "Research prototype evaluated using synthetic telemetry."
    )


# ==========================================
# PAGE 2 - ABLATION
# ==========================================

elif page == "Dynamic Dependency Graph":

    st.header("Dynamic Cloud Dependency Graph")

    mode = st.radio(
        "Simulation Mode",
        ["Custom Simulation", "Existing Benchmark"],
        horizontal=True
    )

    if mode == "Custom Simulation":

        st.subheader("Configure Your Cloud Architecture")

        a, b, c = st.columns(3)

        with a:
            service_count = int(st.number_input(
                "Number of services",
                min_value=5,
                max_value=100,
                value=8,
                step=1
            ))

        with b:
            topology_name = st.selectbox(
                "Network Topology",
                ["chain", "tree", "star", "random", "hybrid"]
            )

        with c:
            seed = int(st.number_input(
                "Simulation Seed",
                min_value=0,
                max_value=999999,
                value=42,
                step=1
            ))

        @st.cache_data
        def generate_custom(n, topology, seed):
            return simulate(
                n,
                topology,
                np.random.default_rng(seed)
            )

        data = generate_custom(
            service_count,
            topology_name,
            seed
        )

        hour = st.select_slider(
            "Simulation Hour",
            options=data["anchors"].tolist(),
            value=20
        )

        @st.cache_resource
        def get_model_resources():
            return load_model()

        with st.spinner("Running GATv2 + GRU inference..."):

            resources = get_model_resources()

            result = predict_scenario(
                data,
                hour,
                resources
            )

        edges = data["edge_index"]
        service_types = data["service_types"]

        current_predictions = result["current_predictions"]
        future_predictions = result["future_predictions"]

        current_active = current_predictions.any(axis=1)
        future_active = future_predictions.any(axis=1)

        current_scores = result["current_scores"]
        future_scores = result["future_scores"]

        st.success(
            f"Model inference completed for "
            f"{service_count} cloud services."
        )

        st.caption(
            "Predictions generated using the trained "
            "GATv2 + GRU model and synthetic telemetry."
        )

    else:

        split = st.selectbox(
            "Dataset",
            ["test", "validation", "train"]
        )

        available = scenarios[
            scenarios["split"] == split
        ]

        topology_name = st.selectbox(
            "Topology",
            sorted(available["topology"].unique())
        )

        available = available[
            available["topology"] == topology_name
        ]

        service_count = int(st.selectbox(
            "Number of services",
            sorted(available["services"].unique())
        ))

        available = available[
            available["services"] == service_count
        ]

        sid = st.selectbox(
            "Scenario ID",
            available["scenario_id"].tolist()
        )

        path = DATA / split / f"scenario_{sid}.npz"

        with np.load(path) as d:

            edges = d["edge_index"]
            service_types = d["service_types"]
            current = d["current"]
            future = d["future"]
            anchors = d["anchors"]

        hour = st.select_slider(
            "Simulation Hour",
            options=anchors.tolist()
        )

        position = int(
            np.where(anchors == hour)[0][0]
        )

        current_active = current[position].any(axis=1)
        future_active = future[position].any(axis=1)

        current_predictions = current[position].astype(bool)
        future_predictions = future[position].astype(bool)

        st.warning(
            "Benchmark mode displays synthetic "
            "ground-truth labels."
        )

    # ==========================================
    # GRAPH VISUALIZATION
    # ==========================================

    graph = nx.DiGraph()

    graph.add_nodes_from(range(service_count))

    graph.add_edges_from(edges.T.tolist())

    colors = [
        "#ef4444" if current_active[i]
        else "#f59e0b" if future_active[i]
        else "#22c55e"
        for i in graph.nodes()
    ]

    a, b, c, d = st.columns(4)

    a.metric(
        "Services",
        graph.number_of_nodes()
    )

    b.metric(
        "Dependencies",
        graph.number_of_edges()
    )

    c.metric(
        "Current Defects",
        int(current_active.sum())
    )

    d.metric(
        "Future Cascades",
        int(future_active.sum())
    )

    fig, ax = plt.subplots(figsize=(12, 8))

    pos = nx.spring_layout(
        graph,
        seed=42
    )

    nx.draw_networkx(
        graph,
        pos,
        ax=ax,
        node_color=colors,
        node_size=450 if service_count < 30 else 150,
        font_size=8,
        arrows=True,
        arrowsize=12,
        edge_color="#94a3b8",
        with_labels=service_count <= 50
    )

    ax.axis("off")

    st.pyplot(fig)

    plt.close(fig)

    st.markdown(
        "🟢 No detected defect or cascade | "
        "🔴 Current defect | "
        "🟠 Future cascade"
    )

    # ==========================================
    # SERVICE LEVEL ANALYSIS
    # ==========================================

    st.subheader("Service-Level Intelligence")

    defects = config["defects"]

    table = pd.DataFrame({

        "Service ID": range(service_count),

        "Service Type": [
            config["service_types"][int(i)]
            for i in service_types
        ],

        "Current Defects": [
            ", ".join(
                defects[j]
                for j in range(len(defects))
                if current_predictions[i, j]
            ) or "None"
            for i in range(service_count)
        ],

        "Future Cascades": [
            ", ".join(
                defects[j]
                for j in range(len(defects))
                if future_predictions[i, j]
            ) or "None"
            for i in range(service_count)
        ]
    })

    if mode == "Custom Simulation":

        table["Maximum Current Score"] = (
            current_scores.max(axis=1) * 100
        ).round(2)

        table["Maximum Future Score"] = (
            future_scores.max(axis=1) * 100
        ).round(2)

    st.dataframe(
        table,
        width="stretch"
    )

    if mode == "Custom Simulation":

        st.info(
            "Future predictions cover the next four hours. "
            "Model scores are not calibrated probabilities. "
            "This simulation uses synthetic telemetry."
        )


# ==========================================
# PAGE 4 - TOPOLOGY
# ==========================================

elif page == "Topology Analytics":

    st.header("Multiple Topology Evaluation")

    st.dataframe(topology, width="stretch")

    st.subheader("Topology-wise F1 Score")

    st.bar_chart(
        topology.set_index("group")[
            ["current_f1", "future_f1"]
        ]
    )

    st.subheader("Future Average Precision")

    st.bar_chart(
        topology.set_index("group")[
            "future_ap"
        ]
    )

    st.info(
        "Hybrid topology was excluded from "
        "training and validation."
    )


# ==========================================
# PAGE 5 - SCALABILITY
# ==========================================

elif page == "Scalability Analytics":

    st.header("Graph Scalability Evaluation")

    st.dataframe(
        scalability,
        width="stretch"
    )

    st.subheader("Prediction Performance")

    st.bar_chart(
        scalability.set_index("group")[
            ["current_f1", "future_f1"]
        ]
    )

    st.subheader("Forward Time per Graph (ms)")

    st.bar_chart(
        scalability.set_index("group")[
            "mean_forward_ms_per_graph"
        ]
    )

    st.caption(
        "Measured batched model forward time. "
        "Excludes preprocessing and deployment overhead."
    )

    st.subheader("Dataset Service Count Distribution")

    st.bar_chart(
        scenarios["services"]
        .value_counts()
        .sort_index()
    )


# ==========================================
# PAGE 6 - GENERALIZATION
# ==========================================

elif page == "Generalization":

    st.header("Unseen Architecture Evaluation")

    st.dataframe(
        generalization,
        width="stretch"
    )

    st.bar_chart(
        generalization.set_index("group")[
            ["current_f1", "future_f1", "future_ap"]
        ]
    )

    st.success(
        "Independent evaluation used frozen "
        "model weights, thresholds and normalization."
    )

    st.warning(
        "Unseen-size evaluation contains only four "
        "scenarios. Generalization beyond the tested "
        "range is not established."
    )


# ==========================================
# PAGE 7 - MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.header("Independent Model Performance")

    st.subheader("Current Defect Detection")
    display_metrics("current")

    st.subheader("Future Cascade Prediction")
    display_metrics("future")

    comparison = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "Macro F1",
            "Macro AP"
        ],
        "Current": [
            summary[f"current_{key}"]
            for key in [
                "accuracy", "precision",
                "recall", "f1", "ap"
            ]
        ],
        "Future": [
            summary[f"future_{key}"]
            for key in [
                "accuracy", "precision",
                "recall", "f1", "ap"
            ]
        ]
    })

    st.bar_chart(
        comparison.set_index("Metric")
    )

    st.subheader("All-Negative Accuracy Baseline")

    st.dataframe(
        pd.DataFrame({
            "Task": ["Current", "Future"],
            "Model Accuracy": [
                summary["current_accuracy"],
                summary["future_accuracy"]
            ],
            "Negative Baseline": [
                summary["current_negative_baseline"],
                summary["future_negative_baseline"]
            ]
        }),
        width="stretch"
    )

    st.warning(
        "Class imbalance makes accuracy alone "
        "an insufficient performance indicator."
    )

    st.json(summary)