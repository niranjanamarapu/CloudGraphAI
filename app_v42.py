import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="CloudGraph AI V4.2",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path("experiments/v42/operational_integration")

SERVICES = [
    "Database",
    "Cache",
    "Storage",
    "Application_Server",
    "API_Gateway"
]

DEFECTS = [
    "corrupted_payload",
    "high_latency",
    "request_overload",
    "service_failure",
    "stale_data",
    "resource_exhaustion"
]

EDGES = [
    ("Database", "Application_Server"),
    ("Cache", "Application_Server"),
    ("Storage", "Application_Server"),
    ("Application_Server", "API_Gateway")
]

COLORS = {
    "NO_WARNING": "#22c55e",
    "CURRENT_DEFECT_WARNING": "#ef4444",
    "FUTURE_CASCADE_WARNING": "#f59e0b",
    "AI_PREDICTION_UNAVAILABLE": "#94a3b8",
    "ALLOW": "#22c55e",
    "BLOCK": "#ef4444",
    "QUARANTINE": "#f59e0b"
}

# ============================================================
# 2. DASHBOARD STYLING
# ============================================================

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
[data-testid="stMetric"] {
    border: 1px solid #64748b55;
    border-radius: 12px;
    padding: 16px;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# 3. LOAD DATA
# ============================================================

@st.cache_data
def load_data():

    with open(ROOT / "integration_summary.json") as f:
        summary = json.load(f)

    return {
        "summary": summary,
        "services": pd.read_csv(
            ROOT / "integrated_service_status.csv"
        ),
        "payloads": pd.read_csv(
            ROOT / "integrated_payload_decisions.csv"
        ),
        "scenarios": pd.read_csv(
            ROOT / "scenario_summary.csv"
        ),
        "model": pd.read_csv(
            ROOT / "model_performance.csv"
        ),
        "current": pd.read_csv(
            ROOT / "current_defect_metrics.csv"
        ),
        "future": pd.read_csv(
            ROOT / "future_cascade_metrics.csv"
        ),
        "warning": pd.read_csv(
            ROOT / "warning_performance.csv"
        ),
        "protection": pd.read_csv(
            ROOT / "protection_performance.csv"
        ),
        "timing": pd.read_csv(
            ROOT / "timing_performance.csv"
        ),
        "timing_predictions": pd.read_csv(
            ROOT / "timing_evaluation_predictions.csv"
        )
    }


try:
    data = load_data()

except Exception as e:
    st.error(f"Unable to load integration files: {e}")
    st.stop()

summary = data["summary"]
services = data["services"]
payloads = data["payloads"]

warning = data["warning"].iloc[0]
protection = data["protection"].iloc[0]

# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def number(value):
    return f"{int(value):,}"


def percentage(value):
    return f"{float(value):.2f}%"


def pretty(value):
    return str(value).replace("_", " ").title()


def metric_grid(items):

    cols = st.columns(len(items))

    for col, (label, value) in zip(cols, items):
        col.metric(label, value)


def show_table(df):

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )


def download_table(df, filename):

    st.download_button(
        "Download CSV",
        df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv"
    )


def action_chart(df):

    counts = (
        df["action"]
        .value_counts()
        .rename_axis("action")
        .reset_index(name="count")
    )

    fig = px.pie(
        counts,
        names="action",
        values="count",
        hole=0.65,
        color="action",
        color_discrete_map=COLORS
    )

    return fig


# ============================================================
# 5. SIDEBAR
# ============================================================

st.sidebar.title("☁️ CloudGraph AI")

st.sidebar.caption(
    "V4.2 | Predictive Cloud Intelligence"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Cloud Intelligence",
        "Dependency Graph",
        "Predictive Alerts",
        "Payload Protection",
        "Post-Recovery Intelligence",
        "Fault Timing Analytics",
        "Model Performance"
    ]
)

st.sidebar.divider()

scenario_ids = sorted(
    services["scenario_id"].unique().tolist()
)

scenario = st.sidebar.selectbox(
    "Select test scenario",
    scenario_ids
)

scenario_services = services[
    services["scenario_id"] == scenario
].copy()

scenario_payloads = payloads[
    payloads["scenario_id"] == scenario
].copy()

hours = sorted(
    scenario_services["hour"].unique().tolist()
)

hour = st.sidebar.select_slider(
    "Simulation hour",
    options=hours,
    value=hours[len(hours) // 2]
)

snapshot = scenario_services[
    scenario_services["hour"] == hour
].copy()

st.sidebar.divider()

st.sidebar.info(
    "Synthetic held-out test replay. "
    "Not connected to a live cloud environment."
)

st.sidebar.caption(
    "Multitask GATv2 + GRU | Random Forest"
)

st.sidebar.caption(
    "6-hour history | 4-hour prediction horizon"
)

# ============================================================
# 6. MAIN HEADER
# ============================================================

st.title("CloudGraph AI V4.2")

st.caption(
    "Dependency-aware defect prediction, "
    "early warning and selective payload protection"
)

st.divider()

# ============================================================
# 7. CLOUD INTELLIGENCE
# ============================================================

if page == "Cloud Intelligence":

    st.header("Cloud Intelligence Overview")

    metric_grid([
        ("Test Scenarios", number(summary["test_scenarios"])),
        ("Service Predictions", number(
            summary["service_observations"]
        )),
        ("Evaluated Payloads", number(
            summary["total_payloads"]
        )),
        ("AI Warnings", number(
            summary["early_warnings"]
        ))
    ])

    st.write("")

    metric_grid([
        (
            "Rule-Based Interception",
            percentage(protection["unsafe_interception_pct"])
        ),
        (
            "Post-Recovery Warning",
            percentage(
                warning["post_recovery_warning_coverage_pct"]
            )
        ),
        (
            "Advance Warning",
            f'{warning["mean_advance_warning_hours"]:.2f} h'
        ),
        (
            "AI Warning Precision",
            percentage(warning["warning_precision_pct"])
        )
    ])

    left, right = st.columns(2)

    with left:

        st.subheader("Payload Action Distribution")

        st.plotly_chart(
            action_chart(payloads),
            use_container_width=True
        )

    with right:

        st.subheader("Service Status Distribution")

        counts = (
            services["operational_status"]
            .value_counts()
            .rename_axis("status")
            .reset_index(name="count")
        )

        fig = px.bar(
            counts,
            x="count",
            y="status",
            orientation="h",
            color="status",
            color_discrete_map=COLORS
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("System Architecture")

    st.code("""
Cloud Service Metrics
        |
Multitask GATv2 + GRU
        |
        +-- Current Defect Detection
        |
        +-- Future Cascade Prediction
                    |
          Dependency-Aware Advisory
                    |
          Payload Protection Rules
                    |
          ALLOW / QUARANTINE / BLOCK
    """, language=None)

    st.info(
        "AI provides advisory warnings. "
        "Payload protection decisions are rule-based. "
        "Fault timing is evaluated separately."
    )

# ============================================================
# 8. DEPENDENCY GRAPH
# ============================================================

elif page == "Dependency Graph":

    st.header("Cloud Dependency Graph")

    st.caption(
        f"Scenario {scenario} | Hour {hour}"
    )

    positions = {
        "Database": (0, 2),
        "Cache": (0, 1),
        "Storage": (0, 0),
        "Application_Server": (2, 1),
        "API_Gateway": (4, 1)
    }

    fig = go.Figure()

    for source, destination in EDGES:

        x0, y0 = positions[source]
        x1, y1 = positions[destination]

        fig.add_annotation(
            x=x1,
            y=y1,
            ax=x0,
            ay=y0,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.5,
            arrowwidth=2,
            arrowcolor="#94a3b8",
            standoff=30,
            startstandoff=30
        )

    for service in SERVICES:

        row = snapshot[
            snapshot["service"] == service
        ]

        if row.empty:

            status = "AI_PREDICTION_UNAVAILABLE"
            current = "Unavailable"
            future = "Unavailable"

        else:

            r = row.iloc[0]

            status = r["operational_status"]

            current = r.get(
                "predicted_current_defects", "NONE"
            )

            future = r.get(
                "predicted_future_defects", "NONE"
            )

        x, y = positions[service]

        fig.add_trace(go.Scatter(
            x=[x],
            y=[y],
            mode="markers+text",
            marker=dict(
                size=60,
                color=COLORS.get(status, "#94a3b8"),
                line=dict(width=2, color="white")
            ),
            text=[pretty(service)],
            textposition="bottom center",
            hovertext=[
                f"Service: {service}<br>"
                f"Status: {status}<br>"
                f"Current: {current}<br>"
                f"Future: {future}"
            ],
            hoverinfo="text",
            showlegend=False
        ))

    fig.update_layout(
        height=500,
        xaxis=dict(
            visible=False,
            range=[-0.8, 4.8]
        ),
        yaxis=dict(
            visible=False,
            range=[-0.7, 2.7]
        ),
        margin=dict(l=20, r=20, t=20, b=20)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "🟢 No warning | 🔴 Current defect warning | "
        "🟠 Future cascade warning | ⚪ AI unavailable"
    )

    st.subheader("Service-Level Intelligence")

    columns = [
        "service",
        "operational_status",
        "predicted_current_defects",
        "predicted_future_defects",
        "total_payloads",
        "early_warnings"
    ]

    show_table(snapshot[columns])

    st.caption(
        "Arrows represent configured dependency and "
        "potential fault-propagation directions, "
        "not confirmed causal events."
    )

# ============================================================
# 9. PREDICTIVE ALERTS
# ============================================================

elif page == "Predictive Alerts":

    st.header("Predictive Alerts")

    st.caption(f"Scenario {scenario} | Hour {hour}")

    available = snapshot[
        snapshot["ai_prediction_available"] == True
    ]

    metric_grid([
        (
            "Current Defect Warnings",
            int(available["current_warning"].sum())
        ),
        (
            "Future Cascade Warnings",
            int(available["future_warning"].sum())
        ),
        (
            "Services With AI Predictions",
            len(available)
        )
    ])

    if available.empty:

        st.warning(
            "AI predictions are unavailable for this hour."
        )

    else:

        for _, row in available.iterrows():

            service = pretty(row["service"])

            if row["current_warning"] == 1:

                st.error(
                    f"{service}: Current defect warning — "
                    f'{row["predicted_current_defects"]}'
                )

            if row["future_warning"] == 1:

                st.warning(
                    f"{service}: Future cascade warning — "
                    f'{row["predicted_future_defects"]}'
                )

        if (
            available["current_warning"].sum() == 0
            and available["future_warning"].sum() == 0
        ):

            st.success(
                "No AI warnings at the selected hour. "
                "This does not guarantee fault-free operation."
            )

    st.subheader("Defect Prediction Scores")

    score_rows = []

    for _, row in available.iterrows():

        for defect in DEFECTS:

            score_rows.append({
                "Service": pretty(row["service"]),
                "Defect": pretty(defect),
                "Current Score": row[
                    f"current_score_{defect}"
                ],
                "Future Score": row[
                    f"future_score_{defect}"
                ]
            })

    if score_rows:

        score_df = pd.DataFrame(score_rows)

        matrix = score_df.pivot(
            index="Service",
            columns="Defect",
            values="Future Score"
        )

        fig = px.imshow(
            matrix,
            color_continuous_scale="YlOrRd",
            zmin=0,
            zmax=1,
            aspect="auto"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        show_table(score_df)

    st.caption(
        "Model scores are not calibrated probabilities."
    )

    st.subheader("Scenario Warning Evolution")

    evolution = (
        scenario_services.groupby("hour")[
            ["current_warning", "future_warning"]
        ]
        .sum(min_count=1)
        .reset_index()
    )

    fig = px.line(
        evolution,
        x="hour",
        y=["current_warning", "future_warning"],
        markers=True
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# ============================================================
# 10. PAYLOAD PROTECTION
# ============================================================

elif page == "Payload Protection":

    st.header("Selective Payload Protection")

    st.caption(f"Selected scenario: {scenario}")

    metric_grid([
        ("Total Payloads", len(scenario_payloads)),
        ("Allowed", int(
            (scenario_payloads["action"] == "ALLOW").sum()
        )),
        ("Blocked", int(
            (scenario_payloads["action"] == "BLOCK").sum()
        )),
        ("Quarantined", int(
            (scenario_payloads["action"] == "QUARANTINE").sum()
        ))
    ])

    st.plotly_chart(
        action_chart(scenario_payloads),
        use_container_width=True
    )

    selected_actions = st.multiselect(
        "Filter protection actions",
        ["ALLOW", "BLOCK", "QUARANTINE"],
        default=["BLOCK", "QUARANTINE"]
    )

    selected_sources = st.multiselect(
        "Filter source services",
        SERVICES,
        default=SERVICES
    )

    only_selected_hour = st.checkbox(
        "Show selected sending hour only"
    )

    filtered = scenario_payloads[
        scenario_payloads["action"].isin(selected_actions)
        & scenario_payloads["source"].isin(selected_sources)
    ].copy()

    if only_selected_hour:

        filtered = filtered[
            filtered["sent_hour"] == hour
        ]

    st.subheader("Payload Decision Records")

    columns = [
        "payload_id",
        "source",
        "destination",
        "sent_hour",
        "arrival_hour",
        "action",
        "reason",
        "early_warning",
        "advisory"
    ]

    show_table(filtered[columns])

    download_table(
        filtered,
        f"scenario_{scenario}_payloads.csv"
    )

    st.subheader("Protection Policy")

    st.success("ALLOW — Observable checks passed.")

    st.warning(
        "QUARANTINE — Payload requires further inspection."
    )

    st.error(
        "BLOCK — Observable hard-block condition detected."
    )

    st.info(
        "AI warnings do not automatically block payloads."
    )

# ============================================================
# 11. POST-RECOVERY INTELLIGENCE
# ============================================================

elif page == "Post-Recovery Intelligence":

    st.header("Post-Recovery Intelligence")

    st.caption(
        "Aggregate held-out evaluation across 300 scenarios"
    )

    total = int(warning["post_recovery_unsafe_total"])

    warned = int(warning["post_recovery_unsafe_warned"])

    missed = total - warned

    metric_grid([
        ("Post-Recovery Unsafe Payloads", number(total)),
        ("Successfully Warned", number(warned)),
        ("Missed Warnings", number(missed)),
        (
            "Warning Coverage",
            percentage(
                warning["post_recovery_warning_coverage_pct"]
            )
        )
    ])

    comparison = pd.DataFrame({
        "Outcome": ["Warned", "Missed"],
        "Payloads": [warned, missed]
    })

    fig = px.pie(
        comparison,
        names="Outcome",
        values="Payloads",
        hole=0.65,
        color="Outcome",
        color_discrete_map={
            "Warned": "#22c55e",
            "Missed": "#ef4444"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    metric_grid([
        (
            "Mean Advance Warning",
            f'{warning["mean_advance_warning_hours"]:.2f} h'
        ),
        (
            "Post-Recovery Interception",
            percentage(
                protection["post_recovery_interception_pct"]
            )
        )
    ])

    st.subheader("Why Post-Recovery Protection Matters")

    st.markdown("""
    A cloud service may recover while previously transmitted
    defective payloads are still travelling through dependent
    services.

    CloudGraph AI combines dependency-aware advisory warnings
    with observable payload protection checks.
    """)

    st.warning(
        "The 100% interception result comes from synthetic "
        "rule-based checks. It is not 100% AI prediction "
        "accuracy or a real-world protection guarantee."
    )

    st.subheader("Overall Warning Limitations")

    metric_grid([
        (
            "Overall Unsafe Warning Coverage",
            percentage(warning["warning_coverage_pct"])
        ),
        (
            "Warning Precision",
            percentage(warning["warning_precision_pct"])
        ),
        (
            "Safe Payload Warning Rate",
            percentage(warning["safe_warning_rate_pct"])
        )
    ])

    show_table(data["warning"])

# ============================================================
# 12. FAULT TIMING ANALYTICS
# ============================================================

elif page == "Fault Timing Analytics":

    st.header("Fault Timing Analytics")

    timing = data["timing"].copy()

    predictions = data["timing_predictions"]

    selected = timing[
        timing["method"] == "optimized_probability_mean"
    ]

    if not selected.empty:

        r = selected.iloc[0]

        metric_grid([
            ("Timing MAE", f'{r["mae_hours"]:.3f} h'),
            (
                "Within One Hour",
                f'{r["within_one_hour"] * 100:.2f}%'
            ),
            (
                "Exact Hour Accuracy",
                f'{r["exact_accuracy"] * 100:.2f}%'
            ),
            (
                "MAE Improvement",
                f'{r["mae_improvement_pct"]:.2f}%'
            )
        ])

    st.subheader("Timing Model Comparison")

    fig = px.bar(
        timing,
        x="method",
        y="mae_hours",
        color="method",
        text_auto=".3f"
    )

    fig.update_layout(showlegend=False)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Timing Error Distribution")

    fig = px.histogram(
        predictions,
        x="absolute_error",
        labels={
            "absolute_error": "Absolute Error (Hours)"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    show_table(timing)

    st.warning(
        "Timing metrics are conditional on known positive "
        "cascade cases. They are not end-to-end timing "
        "accuracy across all cloud observations."
    )

    st.caption(
        "Individual service timing is not displayed because "
        "the saved timing evaluation file has no scenario "
        "or service identifiers."
    )

# ============================================================
# 13. MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.header("Held-Out Model Performance")

    model = data["model"].copy()

    current = data["current"].copy()

    future = data["future"].copy()

    st.subheader("Multitask GATv2 + GRU")

    comparison = model[
        ["task", "macro_ap", "macro_f1",
         "macro_precision", "macro_recall"]
    ].copy()

    comparison["task"] = (
        comparison["task"].apply(pretty)
    )

    chart_data = comparison.melt(
        id_vars="task",
        var_name="metric",
        value_name="score"
    )

    chart_data["score"] *= 100

    fig = px.bar(
        chart_data,
        x="metric",
        y="score",
        color="task",
        barmode="group",
        text_auto=".1f"
    )

    fig.update_yaxes(
        range=[0, 100],
        title="Score (%)"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Defect-Wise Performance")

    current["task"] = "Current Detection"

    future["task"] = "Future Prediction"

    combined = pd.concat(
        [current, future],
        ignore_index=True
    )

    combined["defect"] = (
        combined["defect"].apply(pretty)
    )

    fig = px.bar(
        combined,
        x="defect",
        y="f1",
        color="task",
        barmode="group",
        text_auto=".2f"
    )

    fig.update_yaxes(range=[0, 1])

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Accuracy vs All-Negative Baseline")

    accuracy = model[
        [
            "task",
            "label_accuracy",
            "all_negative_baseline_accuracy"
        ]
    ].melt(
        id_vars="task",
        var_name="method",
        value_name="accuracy"
    )

    accuracy["accuracy"] *= 100

    fig = px.bar(
        accuracy,
        x="task",
        y="accuracy",
        color="method",
        barmode="group",
        text_auto=".2f"
    )

    fig.update_yaxes(range=[0, 100])

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.warning(
        "Defect labels are highly imbalanced. "
        "Accuracy alone is misleading. "
        "Macro AP, precision, recall and F1 are more "
        "informative for evaluating rare defects."
    )

    with st.expander("Complete Model Evaluation"):

        show_table(model)

    with st.expander("Current Defect Metrics"):

        show_table(current)

    with st.expander("Future Cascade Metrics"):

        show_table(future)

    st.subheader("Evaluation Protocol")

    st.success(
        "300 held-out scenarios | Frozen model | "
        "Validation thresholds reused | No test retraining"
    )

# ============================================================
# 14. FOOTER
# ============================================================

st.divider()

st.caption(
    "CloudGraph AI V4.2 | Research Prototype | "
    "GATv2 + GRU | Machine Learning | "
    "Dependency-Aware Payload Protection"
)

st.caption(
    "Synthetic held-out evaluation replay. "
    "No live cloud infrastructure connected."
)