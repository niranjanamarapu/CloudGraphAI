
import pandas as pd
import numpy as np
import networkx as nx
import os

# ==================================================
# CONFIGURATION
# ==================================================

rng = np.random.default_rng(2027)

NUM_SCENARIOS = 200
HOURS = 48

services = [
    "API_Gateway",
    "Application_Server",
    "Database",
    "Cache",
    "Storage"
]

# ==================================================
# CLOUD DEPENDENCY GRAPH
# ==================================================

G = nx.DiGraph()

G.add_nodes_from(services)

G.add_edges_from([
    ("Database", "Application_Server"),
    ("Cache", "Application_Server"),
    ("Storage", "Application_Server"),
    ("Application_Server", "API_Gateway")
])

service_order = list(nx.topological_sort(G))

# ==================================================
# SERVICE CONFIGURATION
# ==================================================

config = {
    "API_Gateway": {
        "cpu": 30,
        "requests": 450,
        "latency": 35,
        "cost": 1.8
    },
    "Application_Server": {
        "cpu": 40,
        "requests": 350,
        "latency": 55,
        "cost": 2.5
    },
    "Database": {
        "cpu": 35,
        "requests": 250,
        "latency": 45,
        "cost": 2.8
    },
    "Cache": {
        "cpu": 25,
        "requests": 400,
        "latency": 15,
        "cost": 1.2
    },
    "Storage": {
        "cpu": 20,
        "requests": 150,
        "latency": 40,
        "cost": 1.5
    }
}

records = []

# ==================================================
# GENERATE SIMULATION SCENARIOS
# ==================================================

for scenario in range(NUM_SCENARIOS):

    faults = {}
    root = None

    # Different resource capacities per scenario
    capacity = {
        service: rng.uniform(0.8, 1.3)
        for service in services
    }

    # Service-specific workload variations
    workload = {
        service: rng.uniform(0.8, 1.2)
        for service in services
    }

    pressure = {
        service: 0.0
        for service in services
    }

    # Track services that already experienced faults
    experienced_fault = set()

    # Shared traffic conditions
    traffic = rng.uniform(0.85, 1.15)
    phase = rng.uniform(0, 2 * np.pi)

    # ==================================================
    # ROOT FAULT GENERATION
    # ==================================================

    if rng.random() < 0.8:

        root = str(rng.choice(services))

        start = int(rng.integers(4, 44))

        duration = int(rng.integers(4, 13))

        severity = rng.uniform(1.4, 3.2)

        fault_type = str(
            rng.choice(
                ["gradual", "sudden"],
                p=[0.65, 0.35]
            )
        )

        warning_hours = (
            int(rng.integers(2, 7))
            if fault_type == "gradual"
            else 0
        )

        faults[root] = {
            "start": start,
            "duration": duration,
            "severity": severity,
            "warning_hours": warning_hours,
            "fault_type": fault_type,
            "root_cause": 1,
            "parent": None
        }

        experienced_fault.add(root)

    # ==================================================
    # HOURLY CLOUD SIMULATION
    # ==================================================

    for hour in range(HOURS):

        # Shared traffic with temporal correlation
        traffic = (
            0.85 * traffic
            + 0.15 * 1.0
            + rng.normal(0, 0.06)
        )

        traffic = np.clip(
            traffic, 0.65, 1.6
        )

        daily_pattern = (
            1 + 0.15 * np.sin(
                2 * np.pi * hour / 24 + phase
            )
        )

        current = {}

        # Process upstream services first
        for service in service_order:

            base = config[service]

            # Temporally correlated service workload
            workload[service] = (
                0.8 * workload[service]
                + 0.2 * traffic
                + rng.normal(0, 0.06)
            )

            workload[service] = np.clip(
                workload[service],
                0.6,
                1.8
            )

            load = (
                workload[service]
                * daily_pattern
            )

            # ==========================================
            # UPSTREAM PRESSURE
            # ==========================================

            parents = list(
                G.predecessors(service)
            )

            upstream_stress = 0.0

            if parents:

                upstream_stress = max(
                    current[parent]["stress"]
                    for parent in parents
                )

            pressure[service] = max(
                0.0,
                0.65 * pressure[service]
                + 0.45 * upstream_stress
                / capacity[service]
                + rng.normal(0, 0.025)
            )

            # ==========================================
            # DYNAMIC FAULT PROPAGATION
            # ==========================================

            if (
                parents
                and service not in experienced_fault
                and pressure[service] > 0.15
            ):

                active_parents = [
                    parent for parent in parents
                    if current[parent]["anomaly"] == 1
                ]

                if active_parents:

                    parent = max(
                        active_parents,
                        key=lambda p: current[p]["stress"]
                    )

                    probability = np.clip(
                        0.08
                        + 0.45 * pressure[service],
                        0.05,
                        0.85
                    )

                    if rng.random() < probability:

                        parent_severity = (
                            faults[parent]["severity"]
                        )

                        delay = int(
                            rng.integers(1, 5)
                        )

                        faults[service] = {
                            "start": hour + delay,
                            "duration": int(
                                rng.integers(4, 11)
                            ),
                            "severity": 1 + (
                                parent_severity - 1
                            ) * rng.uniform(0.4, 0.85),
                            "warning_hours": 0,
                            "fault_type": "propagated",
                            "root_cause": 0,
                            "parent": parent
                        }

                        experienced_fault.add(service)

            # ==========================================
            # DETERMINE CURRENT FAULT STATE
            # ==========================================

            anomaly = 0
            root_cause = 0
            cascade_fault = 0

            degradation = 0.0
            active_severity = 1.0

            fault_type = "none"
            fault_parent = ""

            if service in faults:

                fault = faults[service]

                start = fault["start"]
                end = start + fault["duration"]

                warning_start = (
                    start - fault["warning_hours"]
                )

                # Gradual pre-fault degradation
                if (
                    fault["warning_hours"] > 0
                    and warning_start <= hour < start
                ):

                    progress = (
                        hour - warning_start + 1
                    ) / (
                        fault["warning_hours"] + 1
                    )

                    degradation = (
                        progress
                        * (fault["severity"] - 1)
                        * rng.uniform(0.15, 0.5)
                    )

                # Active fault
                if start <= hour < end:

                    anomaly = 1

                    root_cause = fault["root_cause"]

                    cascade_fault = int(
                        root_cause == 0
                    )

                    active_severity = (
                        fault["severity"]
                        * rng.uniform(0.9, 1.1)
                    )

                    fault_type = fault["fault_type"]

                    fault_parent = (
                        fault["parent"] or ""
                    )

            # ==========================================
            # CLOUD RESOURCE METRICS
            # ==========================================

            stress = max(
                0.0,
                active_severity - 1
                + degradation
                + 0.25 * pressure[service]
            )

            cpu = (
                base["cpu"]
                * load
                / capacity[service]
                * (1 + 0.75 * stress)
                + rng.normal(0, 4)
            )

            cpu = np.clip(cpu, 5, 100)

            requests = (
                base["requests"]
                * load
                * (1 + 0.35 * stress)
                + rng.normal(0, 25)
            )

            requests = max(
                10, int(requests)
            )

            latency = (
                base["latency"]
                * load
                * (1 + 1.1 * stress)
                + rng.normal(0, 6)
            )

            latency = max(2, latency)

            # ==========================================
            # RESOURCE-DEPENDENT COST
            # ==========================================

            cpu_ratio = cpu / base["cpu"]

            request_ratio = (
                requests / base["requests"]
            )

            cost = base["cost"] * (
                0.30
                + 0.40 * cpu_ratio
                + 0.30 * request_ratio
                + 0.15 * stress
            )

            cost += rng.normal(0, 0.08)

            cost = max(0.1, cost)

            # Internal simulation state
            current[service] = {
                "stress": stress,
                "anomaly": anomaly
            }

            # Store observed metrics and labels
            records.append({
                "scenario_id": scenario + 10000,
                "hour": hour,
                "service": service,
                "cpu_usage": round(cpu, 2),
                "requests": requests,
                "latency_ms": round(latency, 2),
                "cost_usd": round(cost, 2),
                "anomaly": anomaly,
                "root_cause": root_cause,
                "cascade_fault": cascade_fault,
                "fault_type": fault_type,
                "fault_parent": fault_parent
            })

    if (scenario + 1) % 100 == 0:

        print(
            f"Generated {scenario + 1}"
            f"/{NUM_SCENARIOS} scenarios"
        )

# ==================================================
# SAVE VERSION 2 DATASET
# ==================================================

df = pd.DataFrame(records)

df = df.sort_values(
    ["scenario_id", "hour", "service"]
).reset_index(drop=True)

os.makedirs("experiments/independent_test", exist_ok=True)

df.to_csv(
    "experiments/independent_test/cloud_metrics.csv",
    index=False
)

# ==================================================
# DATASET SUMMARY
# ==================================================

print("\nIMPROVED CLOUD DATASET GENERATED")
print("=" * 45)

print("Total scenarios:", NUM_SCENARIOS)
print("Hours per scenario:", HOURS)
print("Total services:", len(services))
print("Total records:", len(df))

print("\nAnomalous records:", df["anomaly"].sum())

print(
    "Root fault records:",
    df["root_cause"].sum()
)

print(
    "Cascade fault records:",
    df["cascade_fault"].sum()
)

print(
    "\nAnomaly percentage:",
    round(df["anomaly"].mean() * 100, 2),
    "%"
)

print("\nFault type distribution:")
print(df["fault_type"].value_counts())

print("\nService-wise cascade distribution:")
print(
    df.groupby("service")["cascade_fault"].sum()
)

print("\nDataset preview:")
print(df.head(10))

print(
    "\nSaved to experiments/independent_test/cloud_metrics.csv"
)

print("\nSimulation completed successfully!")

