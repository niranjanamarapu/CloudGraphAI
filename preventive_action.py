
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

# Load datasets and cost predictions
train = pd.read_csv("data/train_data.csv")
test = pd.read_csv("data/test_data.csv")

forecasts = pd.read_csv(
    "data/future_cost_predictions.csv"
)

# Cloud dependency graph
G = nx.DiGraph()

G.add_edges_from([
    ("Database", "Application_Server"),
    ("Cache", "Application_Server"),
    ("Storage", "Application_Server"),
    ("Application_Server", "API_Gateway")
])

# Learn normal hourly cost of each service
normal_cost = train[
    train["anomaly"] == 0
].groupby("service")["cost_usd"].mean()

# Select the same example used in root cause analysis
examples = test.groupby(
    ["scenario_id", "hour"]
)["anomaly"].sum()

examples = examples[examples >= 2]

if examples.empty:
    raise ValueError("No cascade example found.")

scenario, hour = examples.index[0]

# Load previously identified probable root cause
ranking = pd.read_csv(
    "data/root_cause_results.csv"
)

root = ranking.iloc[0]["service"]

# Identify potentially affected services
affected = nx.descendants(G, root)
affected.add(root)

# Select future cost predictions
selected = forecasts[
    (forecasts["scenario_id"] == scenario) &
    (forecasts["hour"] == hour)
].copy()

if selected.empty:
    raise ValueError("No matching forecast found.")

# Assumed effectiveness of preventive action
RECOVERY_RATE = 0.80

# Recommendations for each service
recommendations = {
    "Database": "Investigate slow queries and retry loops.",
    "Application_Server": "Investigate CPU load and request retries.",
    "API_Gateway": "Investigate excessive requests and routing errors.",
    "Cache": "Investigate cache misses and memory pressure.",
    "Storage": "Investigate repeated reads and writes."
}

results = []

for _, row in selected.iterrows():

    service = row["service"]

    for h in range(1, 5):

        without_action = float(
            row[f"predicted_cost_{h}h"]
        )

        baseline = float(normal_cost.loc[service])

        excess_cost = max(
            without_action - baseline, 0
        )

        if service in affected:

            savings = excess_cost * RECOVERY_RATE

        else:

            savings = 0.0

        with_action = without_action - savings

        results.append({
            "scenario_id": scenario,
            "current_hour": hour,
            "root_cause": root,
            "service": service,
            "future_hour": h,
            "without_action": without_action,
            "with_action": with_action,
            "estimated_savings": savings
        })

results = pd.DataFrame(results)

# Calculate total costs for each future hour
summary = results.groupby("future_hour")[
    [
        "without_action",
        "with_action",
        "estimated_savings"
    ]
].sum()

# Calculate total four-hour expenditure
total_without = summary["without_action"].sum()
total_with = summary["with_action"].sum()

total_savings = total_without - total_with

percentage = (
    total_savings / total_without * 100
    if total_without > 0 else 0
)

# Display results
print("\n--- PREVENTIVE ACTION SIMULATION ---")

print("Scenario ID:", scenario)
print("Current hour:", hour)
print("Probable root cause:", root)

print("\nPotentially affected services:")
print(sorted(affected))

print("\nRecommended action:")
print(recommendations.get(root, "Investigate the fault."))

print("\nAssumed recovery rate:", RECOVERY_RATE * 100, "%")

print("\n--- HOURLY COST COMPARISON ---")
print(summary.round(2).to_string())

print("\n--- FINANCIAL IMPACT ---")

print(f"Cost without action: ${total_without:.2f}")
print(f"Cost with action:    ${total_with:.2f}")
print(f"Potential savings:   ${total_savings:.2f}")
print(f"Cost reduction:      {percentage:.2f}%")

# Save results
results.to_csv(
    "data/preventive_action_results.csv",
    index=False
)

summary.to_csv(
    "data/preventive_action_summary.csv"
)

# Plot comparison
plt.figure(figsize=(10, 6))

plt.plot(
    summary.index,
    summary["without_action"],
    marker="o",
    color="red",
    linewidth=2,
    label="Without Preventive Action"
)

plt.plot(
    summary.index,
    summary["with_action"],
    marker="o",
    color="green",
    linewidth=2,
    label="With Preventive Action"
)

plt.fill_between(
    summary.index,
    summary["with_action"],
    summary["without_action"],
    color="green",
    alpha=0.15,
    label="Potential Savings"
)

plt.xlabel("Hours from current time")
plt.ylabel("Hourly cloud cost ($)")
plt.title("CloudGraph AI - Preventive Action Simulation")

plt.xticks([1, 2, 3, 4])
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "data/preventive_action_comparison.png",
    dpi=200
)

print("\nPreventive action simulation completed!")

plt.show()
