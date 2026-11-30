
import streamlit as st
import pandas as pd
import networkx as nx
import plotly.graph_objects as go

from integrate_models import analyze_cloud, test, G

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="CloudGraph AI",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# CUSTOM DASHBOARD DESIGN
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stMetric"] {
    background-color: #162033;
    border: 1px solid #263449;
    padding: 20px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #38BDF8;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    color: #F1F5F9;
}

.service-card {
    background-color: #162033;
    border-radius: 12px;
    padding: 18px;
    min-height: 155px;
    margin-bottom: 12px;
}

</style>
""", unsafe_allow_html=True)

# ==================================================
# HEADER
# ==================================================

st.title("☁️ CloudGraph AI")

st.markdown(
    "#### Predictive Cloud Cost Intelligence Platform"
)

st.caption(
    "Graph Neural Networks | Cascade Detection | "
    "Root Cause Analysis | Cost Optimization"
)

st.info(
    "SIMULATION MODE — Analysis is based on "
    "synthetic cloud infrastructure data."
)

# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("CloudGraph AI")

st.sidebar.markdown("### Simulation Controls")

scenarios = sorted(
    test["scenario_id"].unique()
)

scenario = st.sidebar.selectbox(
    "Select Scenario",
    scenarios,
    index=scenarios.index(16)
    if 16 in scenarios else 0
)

hours = sorted(
    test.loc[
        test["scenario_id"] == scenario,
        "hour"
    ].unique()
)

hour = st.sidebar.selectbox(
    "Current Hour",
    hours,
    index=hours.index(4)
    if 4 in hours else 0
)

recovery = st.sidebar.slider(
    "Recovery Effectiveness (%)",
    0,
    100,
    80,
    5
)

st.sidebar.caption(
    "Recovery effectiveness is an assumed "
    "simulation parameter."
)

st.sidebar.divider()

st.sidebar.markdown("### Infrastructure")

st.sidebar.write("Cloud Services: 5")
st.sidebar.write("Dependency Connections: 4")
st.sidebar.write("Prediction Horizon: 4 Hours")
st.sidebar.write("Environment: Local Simulation")

# ==================================================
# ANALYZE SELECTED SCENARIO
# ==================================================

try:

    results, summary = analyze_cloud(
        scenario,
        hour,
        recovery_rate=recovery / 100
    )

except Exception as e:

    st.error(f"Analysis failed: {e}")
    st.stop()

without = summary[
    "four_hour_cost_without_action"
]

with_action = summary[
    "four_hour_cost_with_action"
]

savings = summary["potential_savings"]

reduction = (
    savings / without * 100
    if without > 0 else 0
)

root = summary["root_cause"]

abnormal_count = int(
    (results["status"] == "Currently Abnormal").sum()
)

risk_count = int(
    (results["status"] == "Future Risk").sum()
)

normal_count = int(
    (results["status"] == "Normal").sum()
)

# ==================================================
# KEY PERFORMANCE INDICATORS
# ==================================================

st.subheader("Infrastructure Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Current Hourly Cost",
    f"${summary['current_hourly_cost']:.2f}"
)

c2.metric(
    "4-Hour Cost Forecast",
    f"${without:.2f}"
)

c3.metric(
    "Potential Savings",
    f"${savings:.2f}"
)

c4.metric(
    "Estimated Cost Reduction",
    f"{reduction:.2f}%"
)

st.divider()

# ==================================================
# EXECUTIVE RISK SUMMARY
# ==================================================

st.subheader("Executive Risk Summary")

a, b, c = st.columns(3)

a.metric(
    "Abnormal Services",
    abnormal_count
)

b.metric(
    "Future Risk Services",
    risk_count
)

c.metric(
    "Services Without Warning",
    normal_count
)

if root != "None detected":

    st.error(
        f"Probable Root Cause: "
        f"{root.replace('_', ' ')}"
    )

    st.warning(
        f"{abnormal_count} service(s) currently abnormal. "
        f"{risk_count} additional service(s) "
        f"have future-risk warnings."
    )

else:

    st.success(
        "No current root cause detected."
    )

st.info(
    "Recommended Intervention: "
    + summary["recommendation"]
)

st.divider()

# ==================================================
# CLOUD RESOURCE HEALTH CARDS
# ==================================================

st.subheader("Cloud Resource Health")

icons = {
    "Database": "🗄️",
    "Application_Server": "🖥️",
    "API_Gateway": "🌐",
    "Cache": "⚡",
    "Storage": "💾"
}

columns = st.columns(len(results))

for col, (_, row) in zip(
    columns, results.iterrows()
):

    service = row["service"]
    status = row["status"]

    if status == "Currently Abnormal":
        color = "#EF4444"

    elif status == "Future Risk":
        color = "#F59E0B"

    else:
        color = "#22C55E"

    with col:

        st.markdown(
            f"""
            <div class="service-card"
            style="border-top: 4px solid {color};">

            <div style="font-size:25px;">
                {icons.get(service, "☁️")}
            </div>

            <div style="font-size:16px;
                        font-weight:bold;">
                {service.replace('_', ' ')}
            </div>

            <div style="color:{color};
                        margin-top:8px;">
                {status}
            </div>

            <div style="color:#94A3B8;
                        margin-top:8px;">
                Risk Score: {row['risk_score']:.2f}
            </div>

            <div style="color:#94A3B8;">
                Cost: ${row['cost_usd']:.2f}/hr
            </div>

            </div>
            """,
            unsafe_allow_html=True
        )

# ==================================================
# INTERACTIVE CLOUD DEPENDENCY NETWORK
# ==================================================

st.divider()

left, right = st.columns(2)

with left:

    st.subheader("Cloud Dependency Network")

    positions = {
        "API_Gateway": (0, 2),
        "Application_Server": (0, 1),
        "Database": (-1.5, 0),
        "Cache": (0, 0),
        "Storage": (1.5, 0)
    }

    fig = go.Figure()

    # Dependency connections
    for source, target in G.edges():

        x0, y0 = positions[source]
        x1, y1 = positions[target]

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
            arrowcolor="#64748B",
            standoff=25,
            startstandoff=25
        )

    # Cloud service nodes
    for _, row in results.iterrows():

        service = row["service"]

        x, y = positions[service]

        status = row["status"]

        if status == "Currently Abnormal":
            color = "#EF4444"

        elif status == "Future Risk":
            color = "#F59E0B"

        else:
            color = "#22C55E"

        label = service.replace("_", " ")

        if service == root:
            label += "<br>Root Cause"

        fig.add_trace(
            go.Scatter(
                x=[x],
                y=[y],
                mode="markers+text",
                marker=dict(
                    size=48,
                    color=color,
                    line=dict(
                        width=2,
                        color="#E2E8F0"
                    )
                ),
                text=[label],
                textposition="bottom center",
                textfont=dict(
                    size=12,
                    color="#F1F5F9"
                ),
                hovertext=[
                    f"Service: {service}<br>"
                    f"Status: {status}<br>"
                    f"Risk: {row['risk_score']:.2f}<br>"
                    f"Cost: ${row['cost_usd']:.2f}/hr<br>"
                    f"Timing: {row['expected_fault']}"
                ],
                hoverinfo="text",
                showlegend=False
            )
        )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#162033",
        plot_bgcolor="#162033",
        height=400,
        margin=dict(l=20, r=20, t=20, b=20),
        xaxis=dict(
            visible=False,
            range=[-2.3, 2.3]
        ),
        yaxis=dict(
            visible=False,
            range=[-0.6, 2.6]
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "🔴 Abnormal | 🟠 Future Risk | "
        "🟢 No Warning"
    )

# ==================================================
# FUTURE COST FORECAST
# ==================================================

with right:

    st.subheader("Future Cost Forecast")

    future_costs = [
        results[f"predicted_cost_{h}h"].sum()
        for h in range(1, 5)
    ]

    costs = [
        summary["current_hourly_cost"]
    ] + future_costs

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=[0, 1, 2, 3, 4],
            y=costs,
            mode="lines+markers",
            name="Forecast",
            line=dict(
                color="#38BDF8",
                width=3
            ),
            marker=dict(size=9),
            fill="tozeroy",
            fillcolor="rgba(56,189,248,0.10)",
            hovertemplate=(
                "Hour %{x}<br>"
                "Cost: $%{y:.2f}/hr"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#162033",
        plot_bgcolor="#162033",
        height=400,
        xaxis_title="Hours from Current Time",
        yaxis_title="Hourly Cloud Cost ($)",
        xaxis=dict(dtick=1),
        margin=dict(l=20, r=20, t=20, b=20)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# ==================================================
# SERVICE-LEVEL RISK ANALYSIS
# ==================================================

st.divider()

st.subheader("Service-Level Risk Intelligence")

display = results[[
    "service",
    "status",
    "risk_score",
    "expected_fault",
    "cost_usd",
    "predicted_cost_4h",
    "potential_savings"
]].copy()

display["service"] = display[
    "service"
].str.replace("_", " ")

display = display.rename(columns={
    "service": "Cloud Service",
    "status": "Status",
    "risk_score": "GNN Risk Score",
    "expected_fault": "Expected Fault",
    "cost_usd": "Current Cost ($/hr)",
    "predicted_cost_4h": "Cost After 4h ($/hr)",
    "potential_savings": "Potential Savings ($)"
})

def color_status(value):

    colors = {
        "Currently Abnormal": "#EF4444",
        "Future Risk": "#F59E0B",
        "Normal": "#22C55E"
    }

    return (
        f"color: {colors.get(value, '#FFFFFF')};"
        "font-weight: bold;"
    )

styled = display.style.map(
    color_status,
    subset=["Status"]
).format({
    "GNN Risk Score": "{:.2f}",
    "Current Cost ($/hr)": "${:.2f}",
    "Cost After 4h ($/hr)": "${:.2f}",
    "Potential Savings ($)": "${:.2f}"
})

st.dataframe(
    styled,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Risk scores are not calibrated probabilities. "
    "Fault timings are estimated, not guaranteed."
)

# ==================================================
# PREVENTIVE ACTION SIMULATION
# ==================================================

st.divider()

st.subheader("Preventive Action Simulator")

without_costs = [
    results[f"predicted_cost_{h}h"].sum()
    for h in range(1, 5)
]

with_costs = [
    results[f"cost_with_action_{h}h"].sum()
    for h in range(1, 5)
]

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=[1, 2, 3, 4],
        y=without_costs,
        name="Without Preventive Action",
        mode="lines+markers",
        line=dict(
            color="#EF4444",
            width=3
        ),
        marker=dict(size=9)
    )
)

fig.add_trace(
    go.Scatter(
        x=[1, 2, 3, 4],
        y=with_costs,
        name="With Preventive Action",
        mode="lines+markers",
        line=dict(
            color="#22C55E",
            width=3
        ),
        marker=dict(size=9),
        fill="tonexty",
        fillcolor="rgba(34,197,94,0.15)"
    )
)

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="#162033",
    plot_bgcolor="#162033",
    height=420,
    xaxis_title="Hours from Current Time",
    yaxis_title="Hourly Cloud Cost ($)",
    xaxis=dict(dtick=1),
    hovermode="x unified",
    legend=dict(
        orientation="h",
        y=1.12
    )
)

st.plotly_chart(
    fig,
    use_container_width=True
)

a, b, c = st.columns(3)

a.metric(
    "Without Action",
    f"${without:.2f}"
)

b.metric(
    "With Action",
    f"${with_action:.2f}"
)

c.metric(
    "Estimated Savings",
    f"${savings:.2f}"
)

st.caption(
    f"Simulation assumes {recovery}% recovery "
    "effectiveness. Actual savings are not guaranteed."
)

# ==================================================
# SERVICE-WISE SAVINGS
# ==================================================

st.subheader("Service-Wise Savings Opportunities")

fig = go.Figure(
    go.Bar(
        x=display["Cloud Service"],
        y=display["Potential Savings ($)"],
        marker_color="#22C55E",
        text=[
            f"${value:.2f}"
            for value in display[
                "Potential Savings ($)"
            ]
        ],
        textposition="auto"
    )
)

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="#162033",
    plot_bgcolor="#162033",
    height=350,
    yaxis_title="Estimated Savings ($)"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ==================================================
# MODEL PERFORMANCE
# ==================================================

st.divider()

st.subheader("AI Model Performance")

try:

    comparison = pd.read_csv(
        "data/model_comparison.csv"
    )

    st.dataframe(
        comparison.round(4),
        use_container_width=True,
        hide_index=True
    )

    comparison.columns = (
        comparison.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )

    fig = go.Figure()

    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1_score"
    ]

    for metric in metrics:

        if metric in comparison.columns:

            fig.add_trace(
                go.Bar(
                    name=metric.replace(
                        "_", " "
                    ).title(),
                    x=comparison["model"],
                    y=comparison[metric]
                )
            )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#162033",
        plot_bgcolor="#162033",
        barmode="group",
        height=400,
        yaxis_title="Model Score"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

except Exception as e:

    st.warning(
        f"Model comparison unavailable: {e}"
    )

# ==================================================
# EXPORT ANALYSIS
# ==================================================

st.divider()

st.subheader("Export Intelligence Report")

a, b = st.columns(2)

with a:

    st.download_button(
        "Download Service Analysis",
        data=display.to_csv(index=False),
        file_name=(
            f"cloudgraph_analysis_{scenario}_{hour}.csv"
        ),
        mime="text/csv"
    )

with b:

    st.download_button(
        "Download Financial Summary",
        data=pd.DataFrame(
            [summary]
        ).to_csv(index=False),
        file_name=(
            f"cloudgraph_financial_{scenario}_{hour}.csv"
        ),
        mime="text/csv"
    )

# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;
                color:#64748B;
                padding:20px;">

        <b>CloudGraph AI</b><br>

        Predictive Cloud Cost Cascade Detection
        and Prevention<br><br>

        Graph-Based Cloud Intelligence |
        Research Prototype

    </div>
    """,
    unsafe_allow_html=True
)
