
import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd

# Load the dataset
df = pd.read_csv("data/cloud_metrics.csv")

# Create a directed graph
G = nx.DiGraph()

# Add cloud services as nodes
services = df["service"].unique()
G.add_nodes_from(services)

# Define fault propagation connections
edges = [
    ("Database", "Application_Server"),
    ("Cache", "Application_Server"),
    ("Storage", "Application_Server"),
    ("Application_Server", "API_Gateway")
]

G.add_edges_from(edges)

# Print graph details
print("Cloud graph created successfully!")
print("Number of nodes:", G.number_of_nodes())
print("Number of edges:", G.number_of_edges())

print("\nCloud Services:")
print(list(G.nodes()))

print("\nConnections:")
print(list(G.edges()))

# Set node positions
pos = {
    "API_Gateway": (0, 2),
    "Application_Server": (0, 1),
    "Database": (-2, 0),
    "Cache": (0, 0),
    "Storage": (2, 0)
}

# Draw the graph
plt.figure(figsize=(10, 6))

nx.draw(
    G,
    pos,
    with_labels=True,
    node_color="lightblue",
    node_size=4500,
    font_size=10,
    font_weight="bold",
    arrows=True,
    arrowsize=25,
    edge_color="gray",
    width=2
)

plt.title("CloudGraph AI - Cloud Dependency Graph")

# Save the graph
plt.savefig("data/cloud_graph.png", dpi=200)

plt.show()
