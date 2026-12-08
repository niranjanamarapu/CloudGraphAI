"use client";

import { useState } from "react";
import dagre from "@dagrejs/dagre";
import {
  ReactFlow,
  Background,
  Controls,
  MiniMap,
  MarkerType,
  Position,
  type Node,
  type Edge,
} from "@xyflow/react";

import "@xyflow/react/dist/style.css";

type Service = {
  id: string;
  label: string;
  status: string;
  current_defects: string[];
  future_defects: string[];
  current_score: number;
  future_score: number;
};

type Prediction = {
  services: number;
  topology: string;
  dependencies: number;
  current_defects: number;
  future_cascades: number;
  normal_services: number;
  nodes: Service[];
  edges: {
    id: string;
    source: string;
    target: string;
  }[];
};

const colors: Record<string, string> = {
  critical: "#ef4444",
  warning: "#f59e0b",
  normal: "#22c55e",
};

export default function DependencyGraph({
  prediction,
}: {
  prediction: Prediction;
}) {
  const [selected, setSelected] = useState<Service | null>(null);
const graph = new dagre.graphlib.Graph();

graph.setDefaultEdgeLabel(() => ({}));

graph.setGraph({
  rankdir: "TB",
  nodesep: 65,
  ranksep: 75,
  marginx: 30,
  marginy: 30,
});

prediction.nodes.forEach((service) => {
  graph.setNode(service.id, {
    width: 190,
    height: 48,
  });
});

prediction.edges.forEach((edge) => {
  graph.setEdge(edge.source, edge.target);
});

dagre.layout(graph);

const nodes: Node[] = prediction.nodes.map((service) => {
  const position = graph.node(service.id);

  return {
    id: service.id,
    position: {
      x: position.x - 95,
      y: position.y - 24,
    },
    data: {
      label: `${service.label.replaceAll("_", " ")} #${service.id}`,
    },
    sourcePosition: Position.Bottom,
    targetPosition: Position.Top,
    style: {
      background: "#18181b",
      color: "#e4e4e7",
      border: `1.5px solid ${colors[service.status]}`,
      borderRadius: 8,
      width: 190,
      height: 48,
      display: "flex",
      alignItems: "center",
      justifyContent: "center",
      fontSize: 12,
      fontWeight: 500,
    },
  };
});
  const edges: Edge[] = prediction.edges.map((edge) => ({
    ...edge,
    type: "smoothstep",
    style: {
      stroke: "#71717a",
      strokeWidth: 1.5,
    },
    markerEnd: {
      type: MarkerType.ArrowClosed,
      color: "#71717a",
    },
  }));

  return (
    <div className="space-y-5">

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        {[
          ["Services", prediction.services, "#818cf8"],
          ["Current defects", prediction.current_defects, "#ef4444"],
          ["Future cascade risks", prediction.future_cascades, "#f59e0b"],
          ["Normal services", prediction.normal_services, "#22c55e"],
        ].map(([label, value, color]) => (
          <div
            key={label}
            className="rounded-xl border border-[#27272a] bg-[#111113] p-4"
          >
            <p className="text-xs text-zinc-400">{label}</p>
            <p
              className="mt-2 text-3xl font-semibold"
              style={{ color: String(color) }}
            >
              {value}
            </p>
          </div>
        ))}
      </div>

      <div className="overflow-hidden rounded-xl border border-[#27272a] bg-[#111113]">

        <div className="border-b border-[#27272a] p-4">
          <h3 className="text-sm font-medium text-white">
            Live Dependency Graph
          </h3>

          <p className="mt-1 text-xs text-zinc-500">
            {prediction.services} services · {prediction.dependencies} dependencies · {prediction.topology} topology
          </p>
        </div>

        <div style={{ height: 520 }}>
          <ReactFlow
            nodes={nodes}
            edges={edges}
            fitView
            minZoom={0.05}
            maxZoom={2}
            nodesDraggable={false}
            className="dark"
            onNodeClick={(_, node) => {
              setSelected(
                prediction.nodes.find(
                  (service) => service.id === node.id
                ) || null
              );
            }}
          >
            <Background color="#27272a" gap={22} />
            <Controls />
            <MiniMap
              nodeColor={(node) => {
                const service = prediction.nodes.find(
                  (s) => s.id === node.id
                );
                return colors[service?.status || "normal"];
              }}
              pannable
              zoomable
            />
          </ReactFlow>
        </div>

        <div className="flex flex-wrap gap-5 border-t border-[#27272a] p-4 text-xs">
          {[
            ["Current defect", "#ef4444"],
            ["Future cascade risk", "#f59e0b"],
            ["Normal", "#22c55e"],
          ].map(([label, color]) => (
            <span
              key={label}
              className="flex items-center gap-2 text-zinc-400"
            >
              <span
                className="h-2 w-2 rounded-full"
                style={{ background: color }}
              />
              {label}
            </span>
          ))}
        </div>
      </div>

      <div className="rounded-xl border border-[#27272a] bg-[#111113] p-5">

        <h3 className="text-sm font-medium text-white">
          Service Inspection
        </h3>

        {selected ? (
          <div className="mt-4 space-y-3 text-sm text-zinc-400">
            <p className="text-lg font-semibold text-white">
              {selected.label.replaceAll("_", " ")} #{selected.id}
            </p>

            <p style={{ color: colors[selected.status] }}>
              Status: {selected.status.toUpperCase()}
            </p>

            <p>
              Current defects:{" "}
              {selected.current_defects.join(", ") || "None predicted"}
            </p>

            <p>
              Future defects:{" "}
              {selected.future_defects.join(", ") || "None predicted"}
            </p>

            <p>Current model score: {selected.current_score}%</p>

            <p>Future model score: {selected.future_score}%</p>
          </div>
        ) : (
          <p className="mt-3 text-xs text-zinc-500">
            Select any service in the graph to inspect its predictions.
          </p>
        )}
      </div>

      <div className="overflow-hidden rounded-xl border border-[#27272a] bg-[#111113]">

        <h3 className="border-b border-[#27272a] p-4 text-sm font-medium text-white">
          Service-Level Predictions
        </h3>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-[#18181b] text-zinc-400">
              <tr>
                {[
                  "Service",
                  "Status",
                  "Current defects",
                  "Future defects",
                  "Current score",
                  "Future score",
                ].map((heading) => (
                  <th key={heading} className="p-3 font-medium">
                    {heading}
                  </th>
                ))}
              </tr>
            </thead>

            <tbody>
              {prediction.nodes.map((service) => (
                <tr
                  key={service.id}
                  onClick={() => setSelected(service)}
                  className="cursor-pointer border-t border-[#27272a] text-zinc-300 hover:bg-[#18181b]"
                >
                  <td className="p-3">
                    {service.label.replaceAll("_", " ")} #{service.id}
                  </td>

                  <td
                    className="p-3 capitalize"
                    style={{ color: colors[service.status] }}
                  >
                    {service.status}
                  </td>

                  <td className="p-3">
                    {service.current_defects.join(", ") || "—"}
                  </td>

                  <td className="p-3">
                    {service.future_defects.join(", ") || "—"}
                  </td>

                  <td className="p-3">{service.current_score}%</td>

                  <td className="p-3">{service.future_score}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <p className="text-xs text-zinc-500">
        GATv2 + GRU · Synthetic telemetry · 4-hour prediction horizon.
        Model scores are not calibrated probabilities.
        Current defects and future cascade risks may overlap.
      </p>
    </div>
  );
}