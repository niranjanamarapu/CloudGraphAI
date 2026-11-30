
import pandas as pd
import numpy as np
import networkx as nx
import os

rng = np.random.default_rng(42)

services = [
    "API_Gateway",
    "Application_Server",
    "Database",
    "Cache",
    "Storage"
]

# Simulation settings
NUM_SCENARIOS = 200
HOURS = 48

# Cloud dependency graph
G = nx.DiGraph()

G.add_nodes_from(services)

G.add_edges_from([
    ("Database", "Application_Server"),
    ("Cache", "Application_Server"),
    ("Storage", "Application_Server"),
    ("Application_Server", "API_Gateway")
])

records = []

for scenario in range(NUM_SCENARIOS):

    faults = {}

    # 80% chance of a fault occurring
    if rng.random() < 0.8:

        root = str(rng.choice(services))

        start = int(rng.integers(0, HOURS))
        duration = int(rng.integers(4, 13))
        severity = rng.uniform(1.5, 3.5)

        faults[root] = {
            "start": start,
            "duration": duration,
            "severity": severity,
            "root_cause": 1
        }

        # Simulate fault propagation
        queue = [root]

        while queue:

            current = queue.pop(0)
            parent = faults[current]

            for neighbour in G.successors(current):

                if neighbour in faults:
                    continue

                # 75% probability of propagation
                if rng.random() < 0.75:

                    delay = int(rng.integers(1, 5))

                    faults[neighbour] = {
                        "start": parent["start"] + delay,
                        "duration": parent["duration"],
                        "severity": 1 + (
                            parent["severity"] - 1
                        ) * rng.uniform(0.4, 0.8),
                        "root_cause": 0
                    }

                    queue.append(neighbour)

    # Generate hourly cloud metrics
    for hour in range(HOURS):

        for service in services:

            cpu = rng.uniform(20, 50)
            requests = rng.integers(100, 500)
            latency = rng.uniform(20, 80)
            cost = rng.uniform(1, 3)

            anomaly = 0
            root_cause = 0

            if service in faults:

                fault = faults[service]

                if (
                    fault["start"] <= hour
                    < fault["start"] + fault["duration"]
                ):

                    severity = fault["severity"]

                    cpu *= severity
                    requests *= severity
                    latency *= severity
                    cost *= severity

                    anomaly = 1
                    root_cause = fault["root_cause"]

            records.append({
                "scenario_id": scenario,
                "hour": hour,
                "service": service,
                "cpu_usage": round(min(cpu, 100), 2),
                "requests": int(requests),
                "latency_ms": round(latency, 2),
                "cost_usd": round(cost, 2),
                "anomaly": anomaly,
                "root_cause": root_cause
            })

df = pd.DataFrame(records)

os.makedirs("data", exist_ok=True)

df.to_csv(
    "data/advanced_cloud_metrics.csv",
    index=False
)

print("Advanced dataset generated successfully!")
print("Total scenarios:", NUM_SCENARIOS)
print("Total records:", len(df))
print("Anomalous records:", df["anomaly"].sum())
print("Root cause records:", df["root_cause"].sum())

print("\nDataset preview:")
print(df.head(10))

print("\nSaved to data/advanced_cloud_metrics.csv")
