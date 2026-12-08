import numpy as np
import networkx as nx

HOURS = 48
WINDOW = 6
HORIZON = 4

DEFECTS = [
    "CORRUPTED_PAYLOAD",
    "HIGH_LATENCY",
    "REQUEST_OVERLOAD",
    "SERVICE_FAILURE",
    "STALE_DATA",
    "RESOURCE_EXHAUSTION"
]

TYPES = [
    "Database",
    "Cache",
    "Storage",
    "Application_Server",
    "API_Gateway",
    "Message_Queue",
    "Authentication",
    "Worker"
]

BASE = np.array([
    [40, 650, 65, 2.5],
    [25, 800, 20, 1.2],
    [35, 500, 80, 2.0],
    [45, 900, 90, 3.0],
    [30, 1000, 45, 1.5],
    [30, 700, 40, 1.8],
    [25, 600, 35, 1.5],
    [50, 450, 70, 2.2]
], dtype=np.float32)

TRAIN_TOPOLOGIES = [
    "chain", "star", "tree", "random"
]

TEST_TOPOLOGIES = [
    "chain", "star", "tree",
    "random", "hybrid"
]


# ==================================================
# 1. DYNAMIC DIRECTED GRAPH
# ==================================================

def create_graph(n, topology, rng):

    graph = nx.DiGraph()
    graph.add_nodes_from(range(n))

    if topology == "chain":

        graph.add_edges_from(
            (i, i + 1) for i in range(n - 1)
        )

    elif topology == "star":

        graph.add_edges_from(
            (i, n - 1) for i in range(n - 1)
        )

    elif topology == "tree":

        for i in range(1, n):
            parent = int(rng.integers(0, i))
            graph.add_edge(parent, i)

    elif topology == "random":

        for i in range(1, n):
            graph.add_edge(
                int(rng.integers(0, i)), i
            )

        for _ in range(n):

            a, b = sorted(
                rng.choice(n, 2, replace=False)
            )

            graph.add_edge(int(a), int(b))

    elif topology == "hybrid":

        for i in range(n - 1):
            graph.add_edge(i, i + 1)

        for _ in range(2 * n):

            a, b = sorted(
                rng.choice(n, 2, replace=False)
            )

            graph.add_edge(int(a), int(b))

    # Randomize node identities.
    permutation = rng.permutation(n)

    graph = nx.relabel_nodes(
        graph,
        {i: int(permutation[i]) for i in range(n)}
    )

    assert nx.is_directed_acyclic_graph(graph)
    assert nx.is_weakly_connected(graph)

    return graph


# ==================================================
# 2. FAULT SIMULATION
# ==================================================

def simulate(n, topology, rng):

    graph = create_graph(n, topology, rng)

    edges = np.array(
        list(graph.edges()),
        dtype=np.int64
    ).T

    service_types = rng.integers(
        0, len(TYPES), size=n
    )

    base = BASE[service_types]

    root = np.zeros(
        (HOURS, n, 6),
        dtype=np.float32
    )

    cascade = np.zeros_like(root)

    workload = np.ones(
        HOURS, dtype=np.float32
    )

    for t in range(1, HOURS):

        workload[t] = np.clip(
            0.8 * workload[t - 1]
            + 0.2
            + rng.normal(0, 0.12)
            + (
                rng.uniform(0.2, 0.8)
                if rng.random() < 0.08
                else 0
            ),
            0.4, 2.5
        )

    # Random root incidents.

    if rng.random() < 0.8:

        count = max(1, round(n / 10))

        for _ in range(count):

            source = int(rng.integers(n))
            start = int(rng.integers(5, HOURS - 10))
            duration = int(rng.integers(3, 13))

            end = min(HOURS, start + duration)

            defect = int(rng.integers(6))
            severity = rng.uniform(0.25, 1.5)

            profile = np.ones(end - start) * severity

            if rng.random() < 0.4:

                profile *= np.linspace(
                    0.2, 1, end - start
                )

            root[start:end, source, defect] = np.maximum(
                root[start:end, source, defect],
                profile
            )

    # Multi-hop propagation over dynamic edges.

    for source in nx.topological_sort(graph):

        active = np.maximum(
            root[:, source],
            cascade[:, source]
        )

        for destination in graph.successors(source):

            dependency = rng.uniform(0.3, 1.0)

            for defect in range(6):

                persistence = 0
                scheduled_until = -1

                for t in range(HOURS):

                    strength = active[t, defect]

                    if strength <= 0:
                        persistence = 0
                        continue

                    persistence += 1

                    if t < scheduled_until:
                        continue

                    pressure = (
                        0.35 * min(strength / 1.5, 1)
                        + 0.25 * min(workload[t] / 2, 1)
                        + 0.20 * min(persistence / 5, 1)
                        + 0.20 * dependency
                    )

                    probability = np.clip(
                        0.03 + 0.65 * pressure,
                        0.03, 0.80
                    )

                    if rng.random() >= probability:
                        continue

                    delay = int(np.clip(
                        round(
                            4 - 3 * pressure
                            + rng.normal(0, 0.65)
                        ),
                        1, 4
                    ))

                    start = t + delay

                    if start >= HOURS:
                        continue

                    duration = int(np.clip(
                        round(
                            2 + 3 * strength
                            + rng.normal(0, 1)
                        ),
                        2, 7
                    ))

                    end = min(
                        HOURS, start + duration
                    )

                    propagated = (
                        strength * rng.uniform(0.45, 0.9)
                    )

                    cascade[
                        start:end,
                        destination,
                        defect
                    ] = np.maximum(
                        cascade[
                            start:end,
                            destination,
                            defect
                        ],
                        propagated
                    )

                    scheduled_until = end

    active = np.maximum(root, cascade)

    # ==================================================
    # 3. SYNTHETIC OBSERVABLE TELEMETRY
    # ==================================================

    cpu = (
        base[None, :, 0] * workload[:, None]
        + 22 * active[:, :, 5]
        + 10 * active[:, :, 2]
        + rng.normal(0, 5, (HOURS, n))
    )

    requests = (
        base[None, :, 1] * workload[:, None]
        * (1 + 0.6 * active[:, :, 2])
        + rng.normal(0, 35, (HOURS, n))
    )

    latency = (
        base[None, :, 2]
        * (
            1
            + 1.4 * active[:, :, 1]
            + 0.5 * active[:, :, 5]
        )
        + rng.normal(0, 10, (HOURS, n))
    )

    error_rate = (
        0.01
        + 0.20 * active[:, :, 3]
        + 0.10 * active[:, :, 0]
        + rng.normal(0, 0.015, (HOURS, n))
    )

    availability = (
        1 - 0.65 * active[:, :, 3]
        + rng.normal(0, 0.04, (HOURS, n))
    )

    payload_validity = (
        1 - 0.65 * active[:, :, 0]
        + rng.normal(0, 0.05, (HOURS, n))
    )

    payload_age = (
        0.5 + 3 * active[:, :, 4]
        + rng.normal(0, 0.2, (HOURS, n))
    )

    cost = (
        base[None, :, 3] * workload[:, None]
        + 0.5 * active[:, :, 5]
        + rng.normal(0, 0.15, (HOURS, n))
    )

    raw = np.stack([
        np.clip(cpu, 0, 100),
        np.maximum(requests, 0),
        np.maximum(latency, 0),
        np.clip(error_rate, 0, 1),
        np.clip(availability, 0, 1),
        np.clip(payload_validity, 0, 1),
        np.maximum(payload_age, 0),
        np.maximum(cost, 0)
    ], axis=-1).astype(np.float32)

    # Service type encoding, not node identity.

    types = np.eye(
        len(TYPES), dtype=np.float32
    )[service_types]

    types = np.broadcast_to(
        types[None],
        (HOURS, n, len(TYPES))
    )

    features = np.concatenate(
        [raw, types], axis=-1
    ).astype(np.float32)

    # ==================================================
    # 4. PREDICTION TARGETS
    # ==================================================

    anchors = np.arange(
        WINDOW - 1,
        HOURS - HORIZON
    )

    current = (
        active[anchors] > 0
    ).astype(np.uint8)

    future = []

    for t in anchors:

        target = (
            cascade[t + 1:t + HORIZON + 1] > 0
        ).any(axis=0)

        # Predict new cascade onset.
        target &= cascade[t] <= 0

        future.append(target)

    future = np.asarray(
        future, dtype=np.uint8
    )

    assert features.shape == (
        HOURS, n, 16
    )

    assert np.isfinite(features).all()
    assert current.shape == future.shape

    return {
        "x": features,
        "edge_index": edges,
        "current": current,
        "future": future,
        "anchors": anchors,
        "service_types": service_types
    }


# ==================================================
# 5. DATASET GENERATION
# ==================================================


