
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load both model results
baseline = pd.read_csv("data/baseline_results.csv")
gnn = pd.read_csv("data/gnn_results.csv")

# Combine results
results = pd.concat(
    [baseline, gnn],
    ignore_index=True
)

metrics = [
    "accuracy",
    "precision",
    "recall",
    "f1_score"
]

# Convert results into percentages
for metric in metrics:
    results[metric] *= 100

print("\n--- MODEL PERFORMANCE COMPARISON ---\n")
print(results.round(2).to_string(index=False))

# Create comparison graph
x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))

bars1 = ax.bar(
    x - width / 2,
    results.loc[0, metrics].astype(float),
    width,
    label="Random Forest",
    color="steelblue"
)

bars2 = ax.bar(
    x + width / 2,
    results.loc[1, metrics].astype(float),
    width,
    label="GNN",
    color="seagreen"
)

ax.bar_label(bars1, fmt="%.1f%%")
ax.bar_label(bars2, fmt="%.1f%%")

ax.set_xticks(x)

ax.set_xticklabels([
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score"
])

ax.set_ylabel("Performance (%)")
ax.set_ylim(0, 115)

ax.set_title(
    "CloudGraph AI - Model Performance Comparison"
)

ax.legend()

plt.tight_layout()

# Save comparison results
results.to_csv(
    "data/model_comparison.csv",
    index=False
)

plt.savefig(
    "data/model_comparison.png",
    dpi=200
)

print("\nModel comparison saved successfully!")

plt.show()
