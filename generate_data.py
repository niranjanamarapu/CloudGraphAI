
import pandas as pd
import numpy as np
import os

rng = np.random.default_rng(42)

services = [
    "API_Gateway",
    "Application_Server",
    "Database",
    "Cache",
    "Storage"
]

records = []

# Simulate 7 days of cloud activity
for hour in range(168):

    for service in services:

        # Normal behaviour
        cpu = rng.uniform(20, 50)
        requests = rng.integers(100, 500)
        latency = rng.uniform(20, 80)
        cost = rng.uniform(1, 3)

        anomaly = 0
        root_cause = 0

        # Database fault
        if service == "Database" and 80 <= hour < 100:
            cpu += 45
            requests *= 3
            latency *= 5
            cost *= 3
            anomaly = 1
            root_cause = 1

        # Impact on Application Server
        if service == "Application_Server" and 82 <= hour < 102:
            cpu += 30
            requests *= 2
            latency *= 3
            cost *= 2
            anomaly = 1

        # Impact on API Gateway
        if service == "API_Gateway" and 84 <= hour < 104:
            cpu += 20
            requests *= 2
            latency *= 2
            cost *= 1.8
            anomaly = 1

        records.append({
            "hour": hour,
            "service": service,
            "cpu_usage": round(min(cpu, 100), 2),
            "requests": requests,
            "latency_ms": round(latency, 2),
            "cost_usd": round(cost, 2),
            "anomaly": anomaly,
            "root_cause": root_cause
        })

df = pd.DataFrame(records)

os.makedirs("data", exist_ok=True)

df.to_csv("data/cloud_metrics.csv", index=False)

print("Dataset generated successfully!")
print("Total records:", len(df))
print("Total services:", len(services))
print("Anomalous records:", df["anomaly"].sum())
print("Root cause records:", df["root_cause"].sum())

print("\nDataset preview:")
print(df.head(10))

print("\nSaved to data/cloud_metrics.csv")
