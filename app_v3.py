
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="CloudGraph AI",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATA = Path("experiments/independent_test")

# ==================================================
# PROFESSIONAL DASHBOARD STYLING
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
    color: #E2E8F0;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stMetric"] {
    background-color: #172235;
    border: 1px solid #26364D;
    padding: 20px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #60A5FA;
}

h1, h2, h3 {
    color: #F1F5F9;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 15px;
}

.stTabs [data-baseweb="tab"] {
    padding: 12px;
}

.block-container {
    padding-top: 2rem;
}

</style>
""", unsafe_allow_html=True)

# ==================================================
# LOAD INDEPENDENT EVALUATION RESULTS
# ==================================================

@st.cache_data
def load_data():

    predictions = pd.read_csv(
        DATA / "final_operational_predictions.csv",
        low_memory=False
    )

    metrics = pd.read_csv(
        DATA / "final_operational_metrics.csv"
    )

    summary = pd.read_csv(
        DATA / "final_operational_summary.csv"
    )

    return predictions, metrics, summary


try:

    df, metrics, summary = load_data()

except Exception as error:

    st.error(f"Unable to load evaluation files: {error}")
    st.stop()

# ==================================================
# CONFIGURATION
# ==================================================

SERVICES = [
    "Database",
    "Cache",
    "Storage",
    "Application_Server",
    "API_Gateway"
]

EDGES = [
    ("Database", "Application_Server"),
    ("Cache", "Application_Server"),
    ("Storage", "Application_Server"),
    ("Application_Server", "API_Gateway")
]

COLORS = {
    "Currently Abnormal": "#EF4444",
    "Future Cascade Risk": "#F59E0B",
    "No Warning": "#22C55E"
}

RECOMMENDATIONS = {
    "Database":
        "Investigate slow queries, connection pools "
        "and database retry loops.",

    "Cache":
        "Investigate cache misses, eviction rates "
        "and cache memory utilization.",

    "Storage":
        "Inspect storage latency, I/O bottlenecks "
        "and unnecessary read/write operations.",

    "Application_Server":
        "Investigate CPU utilization, application "
        "errors and inefficient request processing.",

    "API_Gateway":
        "Inspect API traffic spikes, rate limits "
        "and excessive request retries."
}

COST_COLUMNS = [
    f"predicted_cost_{h}h"
    for h in range(1, 5)
]

def show_line_chart(data, xlabel, ylabel, colors):
    fig, ax = plt.subplots(figsize=(10, 3.8))
    fig.patch.set_facecolor("#111827")
    ax.set_facecolor("#111827")
    for i, column in enumerate(data.columns):
        ax.plot(data.index, data[column], label=column,
                color=colors[i % len(colors)], linewidth=2.2,
                marker="o" if len(data) <= 5 else None)
    ax.set_xlabel(xlabel, color="#E2E8F0")
    ax.set_ylabel(ylabel, color="#E2E8F0")
    ax.tick_params(colors="#E2E8F0")
    ax.grid(axis="y", alpha=0.18)
    ax.set_ylim(bottom=0)
    if xlabel == "Recovery rate (%)":
        ax.set_xticks(np.arange(0, 101, 10))
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22),
              ncol=2, frameon=False, labelcolor="#E2E8F0")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("☁️ CloudGraph AI")

st.sidebar.caption(
    "Predictive Cloud Cost Intelligence"
)

st.sidebar.divider()

st.sidebar.subheader("Simulation Controls")

scenarios = sorted(
    df["scenario_id"].unique().tolist()
)

default_scenario = (
    scenarios.index(10155)
    if 10155 in scenarios
    else 0
)

scenario = st.sidebar.selectbox(
    "Cloud Scenario",
    scenarios,
    index=default_scenario
)

scenario_data = df[
    df["scenario_id"] == scenario
]

hours = sorted(
    scenario_data["hour"].unique().tolist()
)

default_hour = (
    hours.index(20)
    if 20 in hours
    else 0
)

hour = st.sidebar.selectbox(
    "Observation Hour",
    hours,
    index=default_hour
)

recovery_rate = st.sidebar.slider(
    "Assumed Recovery Rate (%)",
    min_value=0,
    max_value=100,
    value=75,
    step=5
)

st.sidebar.divider()

st.sidebar.info(
    "Independent synthetic test environment. "
    "This dashboard replays saved model predictions."
)

st.sidebar.caption("Model Version: V3")
st.sidebar.caption("Forecast Horizon: 4 Hours")
st.sidebar.caption("Cloud Services: 5")

# ==================================================
# SELECT CURRENT CLOUD SNAPSHOT
# ==================================================

current = scenario_data[
    scenario_data["hour"] == hour
].copy()

if current.empty:

    st.warning("No data available for this snapshot.")
    st.stop()

current["display_service"] = (
    current["service"].str.replace("_", " ")
)

# ==================================================
# CALCULATE EXECUTIVE METRICS
# ==================================================

current_cost = current["cost_usd"].sum()

forecast_cost = current[
    "four_hour_predicted_cost"
].sum()

abnormal_count = int(
    current["predicted_anomaly"].sum()
)

warning_count = int(
    current["operational_warning"].sum()
)

current["simulated_savings"] = (
    current["potential_excess_cost"]
    * recovery_rate / 100
)

potential_savings = current[
    "simulated_savings"
].sum()

optimized_cost = (
    forecast_cost - potential_savings
)

reduction = (
    potential_savings / forecast_cost * 100
    if forecast_cost > 0
    else 0
)

# ==================================================
# ROOT CAUSE IDENTIFICATION
# ==================================================

root_candidates = current[
    current["predicted_root"] == 1
].sort_values(
    "root_score",
    ascending=False
)

if not root_candidates.empty:

    root_service = root_candidates.iloc[0]["service"]

    root_score = float(
        root_candidates.iloc[0]["root_score"]
    )

    recommendation = RECOMMENDATIONS.get(
        root_service,
        "Investigate the affected service."
    )

else:

    root_service = "None"
    root_score = 0.0

    recommendation = (
        "No root cause identified above "
        "the trained decision threshold."
    )

# ==================================================
# DASHBOARD HEADER
# ==================================================

st.title("☁️ CloudGraph AI")

st.markdown(
    "### Predictive Cloud Cost Cascade Intelligence"
)

st.caption(
    "Graph Neural Networks · Machine Learning · "
    "Root Cause Analysis · Cost Forecasting"
)

st.divider()

# ==================================================
# EXECUTIVE OVERVIEW
# ==================================================

st.subheader("Executive Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Current Hourly Cost",
    f"${current_cost:.2f}"
)

c2.metric(
    "Four-Hour Forecast",
    f"${forecast_cost:.2f}"
)

c3.metric(
    "Potential Savings",
    f"${potential_savings:.2f}"
)

c4.metric(
    "Simulated Cost Reduction",
    f"{reduction:.2f}%"
)

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Cloud Services",
    len(current)
)

c2.metric(
    "Abnormal Services",
    abnormal_count
)

c3.metric(
    "Predictive Warnings",
    warning_count
)

c4.metric(
    "Probable Root Cause",
    root_service.replace("_", " ")
)

st.divider()

# ==================================================
# DASHBOARD TABS
# ==================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Cloud Intelligence",
    "Predictive Alerts",
    "Cost Forecasting",
    "Prevention Simulator",
    "Model Analytics"
])

# ==================================================
# TAB 1: CLOUD INTELLIGENCE
# ==================================================

with tab1:

    left, right = st.columns([1.5, 1])

    with left:

        st.subheader("Cloud Dependency Graph")

        G = nx.DiGraph()

        G.add_nodes_from(SERVICES)
        G.add_edges_from(EDGES)

        positions = {
            "Database": (-1.5, 2),
            "Cache": (0, 2),
            "Storage": (1.5, 2),
            "Application_Server": (0, 0.8),
            "API_Gateway": (0, -0.5)
        }

        status_map = current.set_index(
            "service"
        )["status"].to_dict()

        node_colors = [
            COLORS.get(
                status_map.get(node),
                "#64748B"
            )
            for node in G.nodes()
        ]

        fig, ax = plt.subplots(
            figsize=(9, 5)
        )

        fig.patch.set_facecolor("#111827")
        ax.set_facecolor("#111827")

        nx.draw_networkx_nodes(
            G,
            positions,
            node_color=node_colors,
            node_size=3400,
            edgecolors="white",
            linewidths=1.5,
            ax=ax
        )

        nx.draw_networkx_edges(
            G,
            positions,
            edge_color="#94A3B8",
            width=2,
            arrows=True,
            arrowsize=22,
            node_size=3400,
            ax=ax
        )

        labels = {
            node: node.replace("_", "\n")
            for node in G.nodes()
        }

        nx.draw_networkx_labels(
            G,
            positions,
            labels=labels,
            font_color="white",
            font_size=9,
            font_weight="bold",
            ax=ax
        )

        ax.set_xlim(-2.2, 2.2)
        ax.set_ylim(-1.1, 2.6)
        ax.axis("off")

        st.pyplot(fig)
        plt.close(fig)

        st.markdown(
            "🔴 Currently Abnormal &nbsp;&nbsp; "
            "🟠 Future Cascade Risk &nbsp;&nbsp; "
            "🟢 No Warning"
        )

        st.caption(
            "Arrows represent the simulated "
            "fault propagation direction."
        )

    with right:

        st.subheader("Root Cause Intelligence")

        if root_service != "None":

            st.error(
                f"Probable source: "
                f"{root_service.replace('_', ' ')}"
            )

            st.metric(
                "Root Cause Model Score",
                f"{root_score:.3f}"
            )

            st.markdown("#### Recommended Investigation")

            st.warning(recommendation)

        else:

            st.success(
                "No root cause identified."
            )

        st.markdown("#### Service Health")

        for _, row in current.iterrows():

            status = row["status"]

            if status == "Currently Abnormal":
                symbol = "🔴"

            elif status == "Future Cascade Risk":
                symbol = "🟠"

            else:
                symbol = "🟢"

            st.write(
                f"{symbol} **{row['display_service']}**"
                f" — {status}"
            )

    st.subheader("Current Service Metrics")

    service_table = current[[
        "display_service",
        "cpu_usage",
        "requests",
        "latency_ms",
        "cost_usd",
        "status"
    ]].copy()

    service_table.columns = [
        "Service",
        "CPU Usage (%)",
        "Requests",
        "Latency (ms)",
        "Hourly Cost ($)",
        "Status"
    ]

    st.dataframe(
        service_table.round(2),
        use_container_width=True,
        hide_index=True
    )

# ==================================================
# TAB 2: PREDICTIVE ALERTS
# ==================================================

with tab2:

    st.subheader("Predictive Cascade Warnings")

    alerts = current[
        current["operational_warning"] == 1
    ].sort_values(
        "gnn_score",
        ascending=False
    )

    if alerts.empty:

        st.success(
            "No future cascade warnings issued "
            "for this snapshot."
        )

    else:

        for _, row in alerts.iterrows():

            timing = int(row["operational_timing"]) if pd.notna(row["operational_timing"]) else 0

            with st.container():

                st.warning(
                    f"Future cascade risk: "
                    f"{row['display_service']}"
                )

                a, b, c = st.columns(3)

                a.metric(
                    "GNN Risk Score",
                    f"{row['gnn_score']:.3f}"
                )

                b.metric(
                    "Estimated Impact",
                    f"In {timing} hour(s)"
                    if timing > 0
                    else "Uncertain"
                )

                c.metric(
                    "Four-Hour Forecast Cost",
                    f"${row['four_hour_predicted_cost']:.2f}"
                )

                st.divider()

    st.subheader("Service-Level Prediction Summary")

    prediction_table = current[[
        "display_service",
        "anomaly_score",
        "gnn_score",
        "operational_timing",
        "status"
    ]].copy()

    def impact_label(row):
        if row["status"] == "Currently Abnormal":
            return "Already affected"
        if row["status"] == "Future Cascade Risk":
            timing = row["operational_timing"]
            if pd.notna(timing) and timing > 0:
                return f"In {int(timing)} hour(s)"
            return "Timing uncertain"
        return "No warning"

    prediction_table["operational_timing"] = prediction_table.apply(
        impact_label, axis=1
    )

    prediction_table.columns = [
        "Service",
        "Anomaly Score",
        "GNN Risk Score",
        "Estimated Impact",
        "Status"
    ]

    st.dataframe(
        prediction_table.round(3),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Model scores are not guaranteed or "
        "calibrated probabilities."
    )

# ==================================================
# TAB 3: COST FORECASTING
# ==================================================

with tab3:

    st.subheader("Four-Hour Cloud Cost Forecast")

    predicted_totals = [
        current[column].sum()
        for column in COST_COLUMNS
    ]

    forecast = pd.DataFrame({

        "Forecasted Cost": [
            current_cost
        ] + predicted_totals,

        "Persistence Baseline": [
            current_cost
        ] * 5

    }, index=[
        "0h Current",
        "1h Ahead",
        "2h Ahead",
        "3h Ahead",
        "4h Ahead"
    ])

    show_line_chart(forecast, 'Forecast horizon', 'Hourly cost ($)', ['#60A5FA', '#94A3B8'])

    st.subheader("Service-Level Cost Forecast")

    cost_table = current[[
        "display_service",
        "cost_usd"
    ] + COST_COLUMNS].copy()

    cost_table.columns = [
        "Service",
        "Current Cost ($)",
        "+1 Hour ($)",
        "+2 Hours ($)",
        "+3 Hours ($)",
        "+4 Hours ($)"
    ]

    st.dataframe(
        cost_table.round(3),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Individual Service Forecast")

    selected_service = st.selectbox(
        "Select Cloud Service",
        current["service"].tolist(),
        format_func=lambda x: x.replace("_", " ")
    )

    selected = current[
        current["service"] == selected_service
    ].iloc[0]

    individual_forecast = pd.DataFrame({

        "Predicted Cost": [
            selected["cost_usd"]
        ] + [
            selected[column]
            for column in COST_COLUMNS
        ]

    }, index=[
        "0h Current",
        "1h Ahead",
        "2h Ahead",
        "3h Ahead",
        "4h Ahead"
    ])

    show_line_chart(individual_forecast, 'Forecast horizon', 'Hourly cost ($)', ['#60A5FA'])

# ==================================================
# TAB 4: PREVENTION SIMULATOR
# ==================================================

with tab4:

    st.subheader("Preventive Action Simulator")

    st.info(
        "Adjust the assumed recovery rate in "
        "the sidebar to simulate potential savings."
    )

    a, b, c = st.columns(3)

    a.metric(
        "Without Action",
        f"${forecast_cost:.2f}"
    )

    b.metric(
        "With Simulated Action",
        f"${optimized_cost:.2f}"
    )

    c.metric(
        "Potential Savings",
        f"${potential_savings:.2f}"
    )

    without_action = []
    with_action = []

    for column in COST_COLUMNS:

        original = current[column].sum()

        excess = np.maximum(
            current[column]
            - current["reference_cost"],
            0
        )

        savings = (
            excess
            * current["operational_warning"]
            * recovery_rate / 100
        ).sum()

        without_action.append(original)

        with_action.append(
            original - savings
        )

    simulation_chart = pd.DataFrame({

        "Without Action": without_action,

        "With Simulated Action": with_action

    }, index=[
        "+1 Hour",
        "+2 Hours",
        "+3 Hours",
        "+4 Hours"
    ])

    show_line_chart(simulation_chart, 'Forecast horizon', 'Hourly cost ($)', ['#F59E0B', '#22C55E'])

    st.subheader("Recovery Sensitivity Analysis")

    rates = np.arange(0, 101, 5)

    total_excess = current[
        "potential_excess_cost"
    ].sum()

    sensitivity = pd.DataFrame({

        "Without Action": [
            forecast_cost
        ] * len(rates),

        "With Simulated Action": [
            forecast_cost
            - total_excess * rate / 100
            for rate in rates
        ]

    }, index=rates)

    sensitivity.index.name = "Recovery Rate (%)"

    show_line_chart(sensitivity, 'Recovery rate (%)', 'Four-hour cost ($)', ['#F59E0B', '#22C55E'])

    st.subheader("Service-Level Savings")

    savings_table = current[[
        "display_service",
        "four_hour_predicted_cost",
        "potential_excess_cost",
        "simulated_savings"
    ]].copy()

    savings_table.columns = [
        "Service",
        "Forecast Cost ($)",
        "Potential Excess ($)",
        "Simulated Savings ($)"
    ]

    st.dataframe(
        savings_table.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        "Savings are hypothetical estimates based "
        "on training reference costs and an assumed "
        "recovery rate. They are not measured "
        "cloud expenditure reductions."
    )

# ==================================================
# TAB 5: MODEL ANALYTICS
# ==================================================

with tab5:

    st.subheader("Independent Model Evaluation")

    result = summary.iloc[0]

    a, b, c = st.columns(3)

    a.metric(
        "Independent Scenarios",
        int(result["independent_scenarios"])
    )

    b.metric(
        "Independent Observations",
        f"{int(result['independent_records']):,}"
    )

    c.metric(
        "Cloud Snapshots",
        df[["scenario_id", "hour"]]
        .drop_duplicates().shape[0]
    )

    st.subheader("Classification Performance")

    performance = metrics.set_index(
        "component"
    )[[
        "precision",
        "recall",
        "f1_score"
    ]] * 100

    fig, ax = plt.subplots(figsize=(10, 4.5))
    fig.patch.set_facecolor("#111827")
    ax.set_facecolor("#111827")
    x = np.arange(len(performance))
    width = 0.24
    for i, (column, label, color) in enumerate([
        ("precision", "Precision", "#60A5FA"),
        ("recall", "Recall", "#F59E0B"),
        ("f1_score", "F1-score", "#22C55E")
    ]):
        bars = ax.bar(x + (i - 1) * width, performance[column],
                      width, label=label, color=color)
        ax.bar_label(bars, fmt="%.1f%%", padding=3, color="#E2E8F0", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([str(v).replace("Operational Cascade Prediction", "Cascade Prediction") for v in performance.index])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Performance (%)", color="#E2E8F0")
    ax.tick_params(colors="#E2E8F0")
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3,
              facecolor="#111827", labelcolor="#E2E8F0", frameon=False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Cascade recall and F1-score are especially important because cascade-risk observations are rare.")

    display_metrics = metrics.copy()

    for column in [
        "accuracy",
        "precision",
        "recall",
        "f1_score"
    ]:

        display_metrics[column] = (
            display_metrics[column] * 100
        ).map(lambda x: f"{x:.2f}%")

    st.dataframe(
        display_metrics,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Root Cause and Cost Intelligence")

    a, b, c = st.columns(3)

    a.metric(
        "Root Cause Accuracy",
        f"{result['root_cause_accuracy'] * 100:.2f}%"
    )

    b.metric(
        "Root Cause False Alarm Rate",
        f"{result['root_false_alarm_rate'] * 100:.2f}%"
    )

    c.metric(
        "Cost Forecast Error Reduction",
        f"{result['cost_mae_improvement_percent']:.2f}%"
    )

    a, b, c = st.columns(3)

    a.metric(
        "Cost Forecast MAE",
        f"${result['cost_mae']:.4f}"
    )

    b.metric(
        "Baseline Cost MAE",
        f"${result['baseline_cost_mae']:.4f}"
    )

    c.metric(
        "Detected-Case Timing MAE",
        f"{result['detected_case_timing_mae']:.3f} h"
    )

    st.subheader("End-to-End Cascade Performance")

    a, b, c = st.columns(3)

    a.metric(
        "Actual Risk Observations",
        int(result["actual_cascade_cases"])
    )

    b.metric(
        "Detected Risk Observations",
        int(result["detected_cascade_cases"])
    )

    c.metric(
        "Missed Risk Observations",
        int(result["missed_cascade_cases"])
    )

    a, b, c = st.columns(3)

    a.metric(
        "Exact Timing Accuracy",
        f"{result['exact_timing_accuracy'] * 100:.2f}%"
    )

    b.metric(
        "Within One Hour",
        f"{result['within_one_hour_accuracy'] * 100:.2f}%"
    )

    c.metric(
        "False Cascade Warnings",
        int(result["false_warnings"])
    )

    st.caption(
        "End-to-end timing accuracy includes missed "
        "cascade-risk observations in the denominator."
    )

    st.subheader("Evaluation Graphs")

    graph_files = [

        "final_operational_performance.png",

        "final_operational_confusion.png",

        "final_operational_timing.png",

        "cost_independent_cascade_mae.png"

    ]

    graph_columns = st.columns(2)

    for i, filename in enumerate(graph_files):

        path = DATA / filename

        if path.exists():

            with graph_columns[i % 2]:

                st.image(
                    str(path),
                    use_container_width=True
                )

    st.info(
        "Evaluation uses independently generated "
        "synthetic scenarios with frozen models. "
        "Real-world cloud performance has not "
        "yet been established."
    )

# ==================================================
# EXPORT REPORT
# ==================================================

st.divider()

st.subheader("Export Cloud Intelligence Report")

export_columns = [
    "scenario_id",
    "hour",
    "service",
    "cpu_usage",
    "requests",
    "latency_ms",
    "cost_usd",
    "anomaly_score",
    "gnn_score",
    "root_score",
    "predicted_anomaly",
    "operational_warning",
    "predicted_root",
    "operational_timing",
    "status",
    "four_hour_predicted_cost",
    "simulated_savings"
] + COST_COLUMNS

export_data = current[
    export_columns
].copy()

st.download_button(

    label="Download Cloud Analysis CSV",

    data=export_data.to_csv(
        index=False
    ).encode("utf-8"),

    file_name=(
        f"cloudgraph_scenario_{scenario}"
        f"_hour_{hour}.csv"
    ),

    mime="text/csv"

)

st.divider()

st.caption(
    "CloudGraph AI V3 | Predictive Cloud Cost "
    "Cascade Detection and Prevention | "
    "Independent Synthetic Evaluation"
)
