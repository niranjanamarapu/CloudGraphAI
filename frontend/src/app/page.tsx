
"use client";
import DependencyGraph from "./DependencyGraph";

import { useState, type ReactNode } from "react";

import {
  LayoutDashboard,
  Layers,
  Network,
  GitBranch,
  BarChart3,
  Workflow,
  Activity,
  GitFork,
  ArrowUpRight,
  ChevronRight,
  ArrowRight,
  Menu,
  X,
  Info,
  Database,
  Server,
  Clock3,
  ShieldCheck,
  ChevronsUpDown,
} from "lucide-react";

import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  ComposedChart,
  Line,
} from "recharts";

const navigation = [
  { name: "Overview", icon: LayoutDashboard },
  { name: "GNN Ablation", icon: Layers },
  { name: "Dependency Explorer", icon: Network },
  { name: "Topology Analysis", icon: GitBranch },
  { name: "Scalability", icon: BarChart3 },
  { name: "Generalization", icon: Workflow },
  { name: "Model Evaluation", icon: Activity },
];

const descriptions: Record<string, string> = {
  Overview:
    "Understand dependencies. Detect defects. Predict cascades.",
  "GNN Ablation":
    "Comparative analysis of graph-free and graph-based architectures.",
  "Dependency Explorer":
    "Configure and explore dynamic cloud infrastructure.",
  "Topology Analysis":
    "Predictive performance across dependency structures.",
  Scalability:
    "Model efficiency across variable-size cloud architectures.",
  Generalization:
    "Evaluation on previously unseen cloud architectures.",
  "Model Evaluation":
    "Independent classification metrics and baseline comparisons.",
};

type Result = {
  name: string;
  current: number;
  future: number;
  ap?: number;
  currentAP?: number;
  parameters?: number;
  scenarios?: number;
  time?: number;
  training?: number;
  validationTime?: number;
};

const ablation: Result[] = [
  {
    name: "MLP",
    current: 55.49,
    future: 5.39,
    currentAP: 55.26,
    ap: 2.34,
    parameters: 10156,
    training: 247.0359,
    validationTime: 0.1004,
  },
  {
    name: "GRU",
    current: 56.67,
    future: 5.93,
    currentAP: 55.69,
    ap: 2.38,
    parameters: 35116,
    training: 281.665,
    validationTime: 0.746,
  },
  {
    name: "GATv2",
    current: 58.39,
    future: 42.83,
    currentAP: 58.74,
    ap: 33.84,
    parameters: 27308,
    training: 493.0758,
    validationTime: 0.5468,
  },
  {
    name: "GATv2 + GRU",
    current: 60.12,
    future: 42.91,
    currentAP: 60.82,
    ap: 32.77,
    parameters: 52268,
    training: 877.3926,
    validationTime: 1.3359,
  },
];

const topology: Result[] = [
  { name: "Chain", current: 77.50, future: 52.91, ap: 47.21, scenarios: 20, time: 0.7432 },
  { name: "Tree", current: 76.89, future: 53.66, ap: 47.71, scenarios: 20, time: 0.5147 },
  { name: "Star", current: 74.70, future: 38.12, ap: 45.92, scenarios: 20, time: 0.6432 },
  { name: "Random", current: 66.21, future: 44.09, ap: 38.34, scenarios: 20, time: 0.7662 },
  { name: "Hybrid", current: 55.16, future: 40.56, ap: 36.70, scenarios: 20, time: 0.8043 },
];

const scalability: Result[] = [
  { name: "5–10", current: 59.20, future: 32.14, ap: 37.03, scenarios: 6, time: 0.3168 },
  { name: "11–20", current: 46.51, future: 34.21, ap: 38.22, scenarios: 8, time: 0.2946 },
  { name: "21–50", current: 73.16, future: 51.54, ap: 45.77, scenarios: 31, time: 0.5446 },
  { name: "51–75", current: 60.27, future: 42.16, ap: 37.72, scenarios: 31, time: 0.7757 },
  { name: "76–100", current: 62.34, future: 41.43, ap: 35.06, scenarios: 24, time: 1.0102 },
];

const generalization: Result[] = [
  {
    name: "Unseen Topology",
    current: 55.16,
    future: 40.56,
    ap: 36.70,
    scenarios: 20,
    time: 0.8043,
  },
  {
    name: "Unseen Service Counts",
    current: 72.31,
    future: 41.49,
    ap: 51.83,
    scenarios: 4,
    time: 0.8002,
  },
];

const performance: Result[] = [
  { name: "Accuracy", current: 99.28, future: 98.92 },
  { name: "Precision", current: 78.99, future: 50.58 },
  { name: "Recall", current: 54.10, future: 40.63 },
  { name: "F1 Score", current: 63.86, future: 44.50 },
  { name: "Average Precision", current: 66.33, future: 38.46 },
];

const validation: Result[] = [
  { name: "Accuracy", current: 99.73, future: 99.59 },
  { name: "Precision", current: 80.98, future: 49.95 },
  { name: "Recall", current: 69.58, future: 55.56 },
  { name: "F1 Score", current: 74.71, future: 52.19 },
  { name: "Average Precision", current: 77.07, future: 45.18 },
];

const INDIGO = "#818cf8";
const GRAPHITE = "#52525b";

const inputStyle =
  "mt-2 w-full rounded-md border border-[#303036] bg-[#18181b] px-3 py-2.5 text-sm text-zinc-100 outline-none transition focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/10";

function Panel({
  title,
  subtitle,
  children,
}: {
  title: string;
  subtitle?: string;
  children: ReactNode;
}) {
  return (
    <section className="min-w-0 overflow-hidden rounded-xl border border-[#27272a] bg-[#111113]">
      <div className="border-b border-[#242427] px-5 py-4">
        <h3 className="text-[13px] font-medium text-zinc-100">
          {title}
        </h3>

        {subtitle && (
          <p className="mt-1 text-xs leading-5 text-zinc-500">
            {subtitle}
          </p>
        )}
      </div>

      <div className="p-5">{children}</div>
    </section>
  );
}

function Metric({
  label,
  value,
  detail,
  icon,
}: {
  label: string;
  value: string;
  detail: string;
  icon?: ReactNode;
}) {
  return (
    <div className="rounded-xl border border-[#27272a] bg-[#111113] p-5 transition-colors hover:border-[#3f3f46]">
      <div className="flex items-center justify-between gap-2">
        <p className="text-xs font-medium text-zinc-400">
          {label}
        </p>

        <span className="text-zinc-500">{icon}</span>
      </div>

      <p className="mt-4 text-[30px] font-semibold leading-none tracking-[-1.2px] text-zinc-100">
        {value}
      </p>

      <p className="mt-3 text-[11px] leading-5 text-zinc-500">
        {detail}
      </p>
    </div>
  );
}

function Finding({ children }: { children: ReactNode }) {
  return (
    <div className="flex items-start gap-3 rounded-lg border border-[#30303a] bg-[#15151b] p-4">
      <Info
        size={16}
        className="mt-0.5 shrink-0 text-indigo-400"
      />

      <div className="text-xs leading-6 text-zinc-400">
        {children}
      </div>
    </div>
  );
}

function ResultsChart({
  data,
  metric = "F1",
  height = 300,
}: {
  data: Result[];
  metric?: string;
  height?: number;
}) {
  return (
    <div style={{ height }} className="w-full min-w-0">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart
          data={data}
          barGap={5}
          barCategoryGap="30%"
          margin={{
            top: 12,
            right: 8,
            left: -20,
            bottom: 8,
          }}
        >
          <CartesianGrid
            stroke="#27272a"
            strokeDasharray="3 4"
            vertical={false}
          />

          <XAxis
            dataKey="name"
            tick={{ fontSize: 11, fill: "#a1a1aa" }}
            axisLine={false}
            tickLine={false}
            interval={0}
          />

          <YAxis
            domain={[0, 100]}
            ticks={[0, 25, 50, 75, 100]}
            tick={{ fontSize: 11, fill: "#71717a" }}
            axisLine={false}
            tickLine={false}
          />

          <Tooltip
            cursor={{ fill: "#ffffff06" }}
            contentStyle={{
              background: "#18181b",
              border: "1px solid #3f3f46",
              borderRadius: 8,
              fontSize: 12,
              color: "#fafafa",
            }}
            labelStyle={{ color: "#fafafa" }}
            itemStyle={{ color: "#d4d4d8" }}
          />

          <Legend
            iconType="circle"
            wrapperStyle={{
              fontSize: 11,
              paddingTop: 15,
            }}
          />

          <Bar
            dataKey="current"
            name={`Current ${metric} (%)`}
            fill={INDIGO}
            radius={[3, 3, 0, 0]}
            maxBarSize={42}
          />

          <Bar
            dataKey="future"
            name={`Future ${metric} (%)`}
            fill={GRAPHITE}
            radius={[3, 3, 0, 0]}
            maxBarSize={42}
          />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

function ResultsTable({
  data,
  metric = "F1",
}: {
  data: Result[];
  metric?: string;
}) {
  const showAP = data.some((d) => d.ap !== undefined);
  const showCurrentAP = data.some(
    (d) => d.currentAP !== undefined
  );
  const showTime = data.some((d) => d.time !== undefined);
  const showParameters = data.some(
    (d) => d.parameters !== undefined
  );
  const showScenarios = data.some(
    (d) => d.scenarios !== undefined
  );

  return (
    <div className="overflow-x-auto rounded-lg border border-[#27272a]">
      <table className="w-full whitespace-nowrap text-left text-xs">
        <thead className="bg-[#18181b] text-zinc-500">
          <tr>
            <th className="px-4 py-3 font-medium">
              Category
            </th>

            {showScenarios && (
              <th className="px-4 py-3 text-right font-medium">
                Scenarios
              </th>
            )}

            <th className="px-4 py-3 text-right font-medium">
              Current {metric} (%)
            </th>

            <th className="px-4 py-3 text-right font-medium">
              Future {metric} (%)
            </th>

            {showCurrentAP && (
              <th className="px-4 py-3 text-right font-medium">
                Current AP (%)
              </th>
            )}

            {showAP && (
              <th className="px-4 py-3 text-right font-medium">
                Future AP (%)
              </th>
            )}

            {showTime && (
              <th className="px-4 py-3 text-right font-medium">
                Time (ms)
              </th>
            )}

            {showParameters && (
              <th className="px-4 py-3 text-right font-medium">
                Parameters
              </th>
            )}
          </tr>
        </thead>

        <tbody>
          {data.map((d) => (
            <tr
              key={d.name}
              className="border-t border-[#27272a] transition hover:bg-[#18181b]"
            >
              <td className="px-4 py-4 font-medium text-zinc-200">
                {d.name}
              </td>

              {showScenarios && (
                <td className="px-4 py-4 text-right text-zinc-400">
                  {d.scenarios}
                </td>
              )}

              <td className="px-4 py-4 text-right font-medium tabular-nums text-indigo-400">
                {d.current.toFixed(2)}
              </td>

              <td className="px-4 py-4 text-right tabular-nums text-zinc-300">
                {d.future.toFixed(2)}
              </td>

              {showCurrentAP && (
                <td className="px-4 py-4 text-right tabular-nums">
                  {d.currentAP?.toFixed(2)}
                </td>
              )}

              {showAP && (
                <td className="px-4 py-4 text-right tabular-nums">
                  {d.ap?.toFixed(2)}
                </td>
              )}

              {showTime && (
                <td className="px-4 py-4 text-right tabular-nums">
                  {d.time?.toFixed(4)}
                </td>
              )}

              {showParameters && (
                <td className="px-4 py-4 text-right tabular-nums">
                  {d.parameters?.toLocaleString("en-US")}
                </td>
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ArchitectureDiagram() {
  const stages = [
    ["Telemetry", "16 input features"],
    ["Dependency Graph", "Variable-size nodes"],
    ["GATv2", "Spatial learning"],
    ["GRU", "Temporal learning"],
    ["Prediction", "Current and future"],
  ];

  return (
    <div className="flex flex-wrap items-center gap-3">
      {stages.map(([name, detail], i) => (
        <div
          key={name}
          className="flex items-center gap-3"
        >
          {i > 0 && (
            <ArrowRight
              size={14}
              className="text-zinc-600"
            />
          )}

          <div className="rounded-lg border border-[#303036] bg-[#18181b] px-4 py-4">
            <p className="text-xs font-medium text-zinc-200">
              {name}
            </p>

            <p className="mt-1 text-[10px] text-zinc-500">
              {detail}
            </p>
          </div>
        </div>
      ))}
    </div>
  );
}

function ExampleGraph() {
  const nodes = [
    { x: 320, y: 45, name: "API Gateway" },
    { x: 320, y: 145, name: "Application Server" },
    { x: 110, y: 275, name: "Database" },
    { x: 320, y: 275, name: "Cache" },
    { x: 530, y: 275, name: "Storage" },
  ];

  return (
    <svg
      viewBox="0 0 640 350"
      className="w-full"
      aria-label="Illustrative five-service dependency graph"
    >
      <defs>
        <pattern
          id="dots"
          width="20"
          height="20"
          patternUnits="userSpaceOnUse"
        >
          <circle
            cx="1"
            cy="1"
            r="0.8"
            fill="#27272a"
          />
        </pattern>

        <marker
          id="arrow"
          markerWidth="8"
          markerHeight="8"
          refX="7"
          refY="3"
          orient="auto"
        >
          <path
            d="M0 0 L0 6 L8 3 Z"
            fill="#71717a"
          />
        </marker>
      </defs>

      <rect
        width="640"
        height="350"
        rx="8"
        fill="#0d0d0f"
      />

      <rect
        width="640"
        height="350"
        rx="8"
        fill="url(#dots)"
      />

      <g
        stroke="#71717a"
        strokeWidth="1.5"
        fill="none"
        markerEnd="url(#arrow)"
      >
        <path d="M110 252 C110 210 250 215 285 168" />
        <path d="M320 252 L320 168" />
        <path d="M530 252 C530 210 390 215 355 168" />
        <path d="M320 122 L320 68" />
      </g>

      {nodes.map((n) => (
        <g key={n.name}>
          <rect
            x={n.x - 83}
            y={n.y - 23}
            width="166"
            height="46"
            rx="6"
            fill="#18181b"
            stroke="#52525b"
          />

          <circle
            cx={n.x - 68}
            cy={n.y}
            r="4"
            fill="#71717a"
          />

          <text
            x={n.x + 5}
            y={n.y + 4}
            textAnchor="middle"
            fontSize="11"
            fontWeight="500"
            fill="#d4d4d8"
          >
            {n.name}
          </text>
        </g>
      ))}
    </svg>
  );
}

function ScalabilityChart() {
  return (
    <div className="h-[340px] w-full">
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart
          data={scalability}
          margin={{ top: 10, right: 5, left: -15, bottom: 10 }}
        >
          <CartesianGrid
            stroke="#27272a"
            vertical={false}
            strokeDasharray="3 4"
          />

          <XAxis
            dataKey="name"
            tick={{ fontSize: 11, fill: "#a1a1aa" }}
            tickLine={false}
            axisLine={false}
          />

          <YAxis
            yAxisId="score"
            domain={[0, 100]}
            tick={{ fontSize: 11, fill: "#71717a" }}
            tickLine={false}
            axisLine={false}
          />

          <YAxis
            yAxisId="time"
            orientation="right"
            domain={[0, 1.2]}
            tick={{ fontSize: 11, fill: "#71717a" }}
            tickLine={false}
            axisLine={false}
          />

          <Tooltip
            contentStyle={{
              background: "#18181b",
              border: "1px solid #3f3f46",
              borderRadius: 8,
              fontSize: 12,
            }}
            labelStyle={{ color: "#fafafa" }}
            itemStyle={{ color: "#d4d4d8" }}
          />

          <Legend wrapperStyle={{ fontSize: 11 }} />

          <Bar
            yAxisId="score"
            dataKey="current"
            name="Current F1 (%)"
            fill={INDIGO}
            radius={[3, 3, 0, 0]}
            maxBarSize={38}
          />

          <Bar
            yAxisId="score"
            dataKey="future"
            name="Future F1 (%)"
            fill={GRAPHITE}
            radius={[3, 3, 0, 0]}
            maxBarSize={38}
          />

          <Line
            yAxisId="time"
            dataKey="time"
            name="Forward Time (ms)"
            stroke="#2dd4bf"
            strokeWidth={2}
            dot={{ r: 4, fill: "#2dd4bf" }}
          />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}

export default function Home() {
  const [active, setActive] = useState("Overview");
  const [mobileOpen, setMobileOpen] = useState(false);

  const [services, setServices] = useState(8);
  const [graphType, setGraphType] = useState("Chain");
  const [seed, setSeed] = useState(42);
  const [hour, setHour] = useState(20);

  const [prediction, setPrediction] = useState<any>(null);
const [loading, setLoading] = useState(false);
const [error, setError] = useState("");

async function generatePrediction() {
  setLoading(true);
  setError("");
  setPrediction(null);

  try {
    const response = await fetch(
      `${process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000"}/predict`,
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          services,
          topology: graphType.toLowerCase(),
          seed,
          hour,
        }),
      }
    );

    if (!response.ok) {
      throw new Error(`Prediction failed: ${response.status}`);
    }

    const data = await response.json();
    setPrediction(data);

  } catch (err) {
    setError(
      err instanceof Error
        ? err.message
        : "Unable to connect to the Python backend."
    );
  } finally {
    setLoading(false);
  }
}

  function navigate(name: string) {
    setActive(name);
    setMobileOpen(false);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  return (
    <div className="min-h-screen bg-[#09090b] text-zinc-400">

      {/* MOBILE OVERLAY */}

      {mobileOpen && (
        <div
          onClick={() => setMobileOpen(false)}
          className="fixed inset-0 z-30 bg-black/60 lg:hidden"
        />
      )}

      {/* SIDEBAR */}

      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-[236px] flex-col border-r border-[#27272a] bg-[#101012] transition-transform duration-200 ${
          mobileOpen
            ? "translate-x-0"
            : "-translate-x-full lg:translate-x-0"
        }`}
      >
        <div className="px-5 py-6">
          <div className="flex items-center justify-between">
            <h1 className="text-[18px] font-semibold tracking-tight text-zinc-100">
              CloudGraph AI
            </h1>

            <button
              onClick={() => setMobileOpen(false)}
              className="lg:hidden"
              aria-label="Close navigation"
            >
              <X size={18} />
            </button>
          </div>

          <div className="mt-2 flex items-center justify-between">
            <p className="text-[11px] text-zinc-500">
              Research workspace
            </p>

            <ChevronsUpDown
              size={13}
              className="text-zinc-600"
            />
          </div>
        </div>

        <div className="mx-4 border-t border-[#27272a]" />

        <nav className="flex-1 overflow-y-auto px-3 py-6">
          <p className="mb-3 px-3 text-[10px] font-medium tracking-widest text-zinc-600">
            WORKSPACE
          </p>

          <div className="space-y-1">
            {navigation.map(({ name, icon: Icon }) => (
              <button
                key={name}
                onClick={() => navigate(name)}
                aria-current={
                  active === name ? "page" : undefined
                }
                className={`flex w-full items-center gap-3 rounded-md px-3 py-2.5 text-left text-[12px] font-medium transition-colors ${
                  active === name
                    ? "bg-[#27272a] text-zinc-100"
                    : "text-zinc-500 hover:bg-[#18181b] hover:text-zinc-200"
                }`}
              >
                <Icon
                  size={16}
                  strokeWidth={1.7}
                  className={
                    active === name
                      ? "text-indigo-400"
                      : "text-zinc-500"
                  }
                />

                <span className="flex-1">{name}</span>

                {active === name && (
                  <ChevronRight
                    size={12}
                    className="text-zinc-500"
                  />
                )}
              </button>
            ))}
          </div>
        </nav>

        <div className="border-t border-[#27272a] p-5">
          <a
            href="https://GitFork.com/niranjanamarapu/CloudGraphAI"
            target="_blank"
            rel="noreferrer"
            className="flex items-center gap-2.5 text-xs text-zinc-500 transition hover:text-zinc-200"
          >
            <GitFork size={16} />
            Repository
            <ArrowUpRight size={12} className="ml-auto" />
          </a>

          <div className="mt-5 flex items-center justify-between">
            <span className="text-[10px] text-zinc-600">
              Research edition
            </span>

            <span className="rounded border border-[#303036] px-2 py-1 text-[10px] text-zinc-500">
              V4.3
            </span>
          </div>
        </div>
      </aside>

      {/* MAIN CONTENT */}

      <main className="min-h-screen lg:ml-[236px]">

        <header className="sticky top-0 z-20 flex h-[58px] items-center justify-between border-b border-[#27272a] bg-[#09090b]/95 px-5 backdrop-blur md:px-8">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setMobileOpen(true)}
              className="lg:hidden"
              aria-label="Open navigation"
            >
              <Menu size={20} />
            </button>

            <span className="hidden text-xs text-zinc-600 sm:block">
              Workspace
            </span>

            <ChevronRight
              size={12}
              className="hidden text-zinc-700 sm:block"
            />

            <span className="text-xs font-medium text-zinc-300">
              {active}
            </span>
          </div>

          <div className="flex items-center gap-3">
            <span className="hidden text-[11px] text-zinc-500 md:block">
              Synthetic environment
            </span>

            <span className="rounded-md border border-[#303036] px-2.5 py-1.5 text-[10px] text-zinc-400">
              V4.3
            </span>
          </div>
        </header>

        <div className="mx-auto max-w-[1600px] space-y-6 p-5 md:p-8">

          {/* PAGE HEADING */}

          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <h2 className="text-[28px] font-semibold tracking-[-1px] text-zinc-100">
                {active === "Overview"
                  ? "Infrastructure intelligence"
                  : active}
              </h2>

              <p className="mt-2 text-[13px] leading-6 text-zinc-500">
                {descriptions[active]}
              </p>
            </div>

            {active === "Overview" && (
              <button
                onClick={() => navigate("Dependency Explorer")}
                className="flex items-center gap-2 rounded-md bg-[#6366f1] px-4 py-2.5 text-xs font-medium text-white transition hover:bg-[#7779f5]"
              >
                Explore architecture
                <ArrowRight size={14} />
              </button>
            )}
          </div>

          {/* PAGE 1: OVERVIEW */}

          {active === "Overview" && (
            <>
              <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
                <Metric
                  label="Current defect F1"
                  value="63.86%"
                  detail="Independent evaluation"
                  icon={<Activity size={17} />}
                />

                <Metric
                  label="Future cascade F1"
                  value="44.50%"
                  detail="4-hour prediction horizon"
                  icon={<Workflow size={17} />}
                />

                <Metric
                  label="Architecture scale"
                  value="5–100"
                  detail="96 unique graph sizes"
                  icon={<Network size={17} />}
                />

                <Metric
                  label="Test observations"
                  value="212,706"
                  detail="100 held-out scenarios"
                  icon={<Database size={17} />}
                />
              </div>

              <div className="grid gap-5 xl:grid-cols-[1.6fr_1fr]">
                <Panel
                  title="Predictive performance"
                  subtitle="Independent synthetic test benchmark"
                >
                  <ResultsChart
                    data={performance}
                    metric="Score"
                    height={320}
                  />
                </Panel>

                <Panel
                  title="Evaluation summary"
                  subtitle="Dynamic cloud architecture benchmark"
                >
                  <div className="divide-y divide-[#27272a]">
                    {[
                      ["Total scenarios", "480"],
                      ["Test scenarios", "100"],
                      ["Graph sequences", "3,900"],
                      ["Topology families", "5"],
                      ["Defect categories", "6"],
                      ["Current positive labels", "15,400"],
                      ["Future positive labels", "13,548"],
                      ["Mean forward time", "0.694 ms"],
                    ].map(([label, value]) => (
                      <div
                        key={label}
                        className="flex items-center justify-between gap-3 py-3 text-xs"
                      >
                        <span className="text-zinc-500">
                          {label}
                        </span>

                        <span className="font-medium tabular-nums text-zinc-200">
                          {value}
                        </span>
                      </div>
                    ))}
                  </div>
                </Panel>
              </div>

              <Panel
                title="Spatial-temporal model architecture"
                subtitle="Graph Attention Network and Gated Recurrent Unit"
              >
                <ArchitectureDiagram />

                <div className="mt-6 grid grid-cols-2 gap-3 md:grid-cols-4">
                  {[
                    ["Trainable parameters", "14,060"],
                    ["Historical window", "6 hours"],
                    ["Prediction horizon", "4 hours"],
                    ["Training epochs", "20"],
                  ].map(([label, value]) => (
                    <div
                      key={label}
                      className="rounded-lg border border-[#27272a] p-4"
                    >
                      <p className="text-[11px] text-zinc-500">
                        {label}
                      </p>

                      <p className="mt-2 text-lg font-semibold text-zinc-200">
                        {value}
                      </p>
                    </div>
                  ))}
                </div>
              </Panel>

              <Finding>
                CloudGraph AI combines spatial and temporal
                learning for dependency-aware defect detection
                and future cascade prediction. Evaluation uses
                synthetic cloud telemetry; production validation
                remains future work.
              </Finding>
            </>
          )}

          {/* PAGE 2: GNN ABLATION */}

          {active === "GNN Ablation" && (
            <>
              <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
                <Metric
                  label="Models evaluated"
                  value="4"
                  detail="MLP, GRU, GATv2 and GATv2 + GRU"
                />

                <Metric
                  label="Best current F1"
                  value="60.12%"
                  detail="GATv2 + GRU"
                />

                <Metric
                  label="Best future F1"
                  value="42.91%"
                  detail="GATv2 + GRU"
                />

                <Metric
                  label="Best future AP"
                  value="33.84%"
                  detail="GATv2"
                />
              </div>

              <Panel
                title="Architecture comparison"
                subtitle="Single-seed fixed-architecture validation benchmark"
              >
                <ResultsChart data={ablation} />
              </Panel>

              <Panel title="Detailed ablation results">
                <ResultsTable data={ablation} />
              </Panel>

              <Panel
                title="Computational complexity"
                subtitle="Training and validation execution measurements"
              >
                <div className="overflow-x-auto rounded-lg border border-[#27272a]">
                  <table className="w-full whitespace-nowrap text-left text-xs">
                    <thead className="bg-[#18181b] text-zinc-500">
                      <tr>
                        {[
                          "Model",
                          "Parameters",
                          "Training time (s)",
                          "Validation forward time (s)",
                        ].map((h) => (
                          <th
                            key={h}
                            className="px-4 py-3 font-medium"
                          >
                            {h}
                          </th>
                        ))}
                      </tr>
                    </thead>

                    <tbody>
                      {ablation.map((d) => (
                        <tr
                          key={d.name}
                          className="border-t border-[#27272a]"
                        >
                          <td className="px-4 py-4 text-zinc-200">
                            {d.name}
                          </td>

                          <td className="px-4 py-4">
                            {d.parameters?.toLocaleString("en-US")}
                          </td>

                          <td className="px-4 py-4">
                            {d.training?.toFixed(4)}
                          </td>

                          <td className="px-4 py-4">
                            {d.validationTime?.toFixed(4)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Panel>

              <Finding>
                Graph-based models substantially outperform
                graph-free models in future cascade prediction
                on this validation benchmark. The additional
                contribution of GRU over GATv2 alone remains
                inconclusive.
              </Finding>
            </>
          )}

          {/* PAGE 3: DEPENDENCY EXPLORER */}

          {active === "Dependency Explorer" && (
            <>
              <Panel
                title="Architecture configuration"
                subtitle="Define the synthetic infrastructure environment"
              >
                <div className="grid grid-cols-2 gap-5 xl:grid-cols-4">
                  <label className="text-xs font-medium">
                    Number of services

                    <input
                      type="number"
                      min={5}
                      max={100}
                      value={services}
                      onChange={(e) =>
                        setServices(Number(e.target.value))
                      }
                      className={inputStyle}
                    />
                  </label>

                  <label className="text-xs font-medium">
                    Network topology

                    <select
                      value={graphType}
                      onChange={(e) =>
                        setGraphType(e.target.value)
                      }
                      className={inputStyle}
                    >
                      {[
                        "Chain",
                        "Tree",
                        "Star",
                        "Random",
                        "Hybrid",
                      ].map((t) => (
                        <option key={t}>{t}</option>
                      ))}
                    </select>
                  </label>

                  <label className="text-xs font-medium">
                    Simulation seed

                    <input
                      type="number"
                      min={0}
                      max={999999}
                      value={seed}
                      onChange={(e) =>
                        setSeed(Number(e.target.value))
                      }
                      className={inputStyle}
                    />
                  </label>

                  <label className="text-xs font-medium">
                    Observation hour

                    <input
                      type="number"
                      min={5}
                      max={43}
                      value={hour}
                      onChange={(e) =>
                        setHour(Number(e.target.value))
                      }
                      className={inputStyle}
                    />
                  </label>
                </div>

                <div className="mt-5 flex flex-wrap items-center gap-4">
  <button
    onClick={generatePrediction}
    disabled={loading}
    className="rounded-md bg-[#6366f1] px-5 py-2.5 text-xs font-medium text-white transition hover:bg-[#7779f5] disabled:cursor-not-allowed disabled:opacity-50"
  >
    {loading ? "Analyzing architecture..." : "Generate and predict"}
  </button>

  {loading && (
    <p className="text-xs text-zinc-400">
      Running GATv2 + GRU inference...
    </p>
  )}

  {error && (
    <p className="text-xs text-red-400">
      {error}
    </p>
  )}

  {prediction && !loading && (
    <p className="text-xs text-emerald-400">
      Prediction completed successfully
    </p>
  )}
</div>
              </Panel>

              <div className="grid items-start gap-5 xl:grid-cols-[1fr_260px]">
                <Panel
                  title="Infrastructure topology"
                  subtitle="Illustrative five-service architecture"
                >
                  {prediction ? (
  <DependencyGraph
    key={JSON.stringify(prediction)}
    prediction={prediction}
  />
) : (
  <ExampleGraph />
)}

                  <p className="mt-4 text-center text-[11px] text-zinc-500">
                    Static example only. Custom graph generation
                    will be enabled with backend integration.
                  </p>
                </Panel>

                <div className="space-y-5">
                  <Panel title="Prediction legend">
                    <div className="space-y-4">
                      {[
                        ["#22c55e", "No predicted defect"],
                        ["#ef4444", "Current defect"],
                        ["#f59e0b", "Future cascade risk"],
                        ["#71717a", "Not evaluated"],
                      ].map(([color, label]) => (
                        <div
                          key={label}
                          className="flex items-center gap-3"
                        >
                          <span
                            style={{ backgroundColor: color }}
                            className="h-2 w-2 rounded-full"
                          />

                          <span className="text-xs text-zinc-400">
                            {label}
                          </span>
                        </div>
                      ))}
                    </div>
                  </Panel>

                  <Panel title="Model configuration">
                    <div className="space-y-4">
                      {[
                        ["Architecture", "GATv2 + GRU"],
                        ["Historical window", "6 hours"],
                        ["Prediction horizon", "4 hours"],
                        ["Defect categories", "6"],
                      ].map(([label, value]) => (
                        <div key={label}>
                          <p className="text-[11px] text-zinc-500">
                            {label}
                          </p>

                          <p className="mt-1 text-xs font-medium text-zinc-200">
                            {value}
                          </p>
                        </div>
                      ))}
                    </div>
                  </Panel>
                </div>
              </div>

              <Panel
                title="Service inspection"
                subtitle="Current defects and future cascade predictions"
              >
                <div className="flex min-h-[150px] flex-col items-center justify-center rounded-lg border border-dashed border-[#303036] bg-[#0d0d0f]">
                  <Network
                    size={24}
                    className="text-zinc-600"
                  />

                  <p className="mt-3 text-xs text-zinc-400">
                    Awaiting model inference
                  </p>

                  <p className="mt-2 text-[11px] text-zinc-600">
                    No prediction results have been generated.
                  </p>
                </div>
              </Panel>
            </>
          )}

          {/* PAGE 4: TOPOLOGY ANALYSIS */}

          {active === "Topology Analysis" && (
            <>
              <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
                <Metric
                  label="Topology families"
                  value="5"
                  detail="Independent evaluation"
                />

                <Metric
                  label="Test scenarios"
                  value="100"
                  detail="20 per topology family"
                />

                <Metric
                  label="Best future F1"
                  value="53.66%"
                  detail="Tree topology"
                />

                <Metric
                  label="Unseen topology"
                  value="Hybrid"
                  detail="Excluded from training and validation"
                />
              </div>

              <Panel
                title="Topology performance"
                subtitle="Current and future macro F1 scores"
              >
                <ResultsChart data={topology} />
              </Panel>

              <Panel title="Topology evaluation results">
                <ResultsTable data={topology} />
              </Panel>

              <Panel title="Supported architectures">
                <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
                  {[
                    ["Chain", "Sequential dependencies"],
                    ["Tree", "Hierarchical relationships"],
                    ["Star", "Central service dependencies"],
                    ["Random", "Irregular dependency structures"],
                    ["Hybrid", "Combined dependency structures"],
                  ].map(([name, detail]) => (
                    <div
                      key={name}
                      className="rounded-lg border border-[#27272a] p-4"
                    >
                      <GitBranch
                        size={19}
                        className="mb-4 text-indigo-400"
                      />

                      <p className="text-xs font-medium text-zinc-200">
                        {name}
                      </p>

                      <p className="mt-2 text-[11px] leading-5 text-zinc-500">
                        {detail}
                      </p>
                    </div>
                  ))}
                </div>
              </Panel>

              <Finding>
                Hybrid topology was excluded from training
                and validation. Its independent test results
                provide preliminary evidence of generalization
                to unseen dependency structures.
              </Finding>
            </>
          )}

          {/* PAGE 5: SCALABILITY */}

          {active === "Scalability" && (
            <>
              <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
                <Metric
                  label="Minimum services"
                  value="5"
                  detail="Variable-size graphs"
                  icon={<Server size={16} />}
                />

                <Metric
                  label="Maximum services"
                  value="100"
                  detail="Evaluated upper limit"
                  icon={<Server size={16} />}
                />

                <Metric
                  label="Unique graph sizes"
                  value="96"
                  detail="Across the full dataset"
                  icon={<Network size={16} />}
                />

                <Metric
                  label="Mean forward time"
                  value="0.694 ms"
                  detail="Batched CPU time per graph"
                  icon={<Clock3 size={16} />}
                />
              </div>

              <Panel
                title="Performance and computational efficiency"
                subtitle="F1 scores on the left axis; forward time in milliseconds on the right axis"
              >
                <ScalabilityChart />
              </Panel>

              <Panel title="Scalability evaluation">
                <ResultsTable data={scalability} />
              </Panel>

              <Finding>
                Execution measurements represent average
                batched CPU model forward time. They exclude
                preprocessing, network communication and
                dashboard rendering. Scalability beyond 100
                services remains untested.
              </Finding>
            </>
          )}

          {/* PAGE 6: GENERALIZATION */}

          {active === "Generalization" && (
            <>
              <div className="grid gap-4 md:grid-cols-2">
                <Metric
                  label="Unseen topology — Future F1"
                  value="40.56%"
                  detail="20 independent hybrid scenarios"
                />

                <Metric
                  label="Unseen service counts — Future F1"
                  value="41.49%"
                  detail="4 independent scenarios"
                />
              </div>

              <Panel title="Generalization performance">
                <ResultsChart data={generalization} />
              </Panel>

              <Panel title="Unseen architecture evaluation">
                <ResultsTable data={generalization} />
              </Panel>

              <Panel title="Evaluation protocol">
                <div className="grid gap-3 md:grid-cols-2">
                  {[
                    [
                      "Frozen model",
                      "No retraining on held-out scenarios.",
                    ],
                    [
                      "Unseen topology",
                      "Hybrid excluded from training and validation.",
                    ],
                    [
                      "Frozen thresholds",
                      "No test-based threshold optimization.",
                    ],
                    [
                      "Frozen normalization",
                      "No normalization refitting using test data.",
                    ],
                  ].map(([name, detail]) => (
                    <div
                      key={name}
                      className="rounded-lg border border-[#27272a] p-4"
                    >
                      <div className="flex items-center gap-2">
                        <ShieldCheck
                          size={15}
                          className="text-indigo-400"
                        />

                        <p className="text-xs font-medium text-zinc-200">
                          {name}
                        </p>
                      </div>

                      <p className="mt-3 text-xs leading-6 text-zinc-500">
                        {detail}
                      </p>
                    </div>
                  ))}
                </div>
              </Panel>

              <Finding>
                These results provide preliminary evidence
                of generalization within the synthetic
                benchmark. The unseen service count evaluation
                contains only four scenarios and requires
                further validation.
              </Finding>
            </>
          )}

          {/* PAGE 7: MODEL EVALUATION */}

          {active === "Model Evaluation" && (
            <>
              <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
                <Metric
                  label="Current accuracy"
                  value="99.28%"
                  detail="Independent test"
                />

                <Metric
                  label="Future accuracy"
                  value="98.92%"
                  detail="Independent test"
                />

                <Metric
                  label="Current macro F1"
                  value="63.86%"
                  detail="Independent test"
                />

                <Metric
                  label="Future macro F1"
                  value="44.50%"
                  detail="Independent test"
                />
              </div>

              <div className="grid gap-5 xl:grid-cols-2">
                <Panel title="Independent classification metrics">
                  <ResultsTable
                    data={performance}
                    metric="Score"
                  />
                </Panel>

                <Panel title="Predictive performance">
                  <ResultsChart
                    data={performance}
                    metric="Score"
                    height={290}
                  />
                </Panel>
              </div>

              <div className="grid gap-5 xl:grid-cols-2">
                <Panel
                  title="Validation performance"
                  subtitle="Separate from independent test results"
                >
                  <ResultsTable
                    data={validation}
                    metric="Score"
                  />
                </Panel>

                <Panel title="All-negative baseline comparison">
                  <div className="overflow-x-auto rounded-lg border border-[#27272a]">
                    <table className="w-full whitespace-nowrap text-left text-xs">
                      <thead className="bg-[#18181b] text-zinc-500">
                        <tr>
                          <th className="p-4 font-medium">Task</th>
                          <th className="p-4 font-medium">Model</th>
                          <th className="p-4 font-medium">Baseline</th>
                        </tr>
                      </thead>

                      <tbody>
                        <tr className="border-t border-[#27272a]">
                          <td className="p-4">
                            Current defect
                          </td>

                          <td className="p-4 text-indigo-400">
                            99.28%
                          </td>

                          <td className="p-4">98.79%</td>
                        </tr>

                        <tr className="border-t border-[#27272a]">
                          <td className="p-4">
                            Future cascade
                          </td>

                          <td className="p-4 text-indigo-400">
                            98.92%
                          </td>

                          <td className="p-4">98.94%</td>
                        </tr>
                      </tbody>
                    </table>
                  </div>

                  <div className="mt-5">
                    <Finding>
                      Future cascade accuracy is slightly
                      below the all-negative baseline.
                      F1, recall and average precision are
                      more informative under significant
                      class imbalance.
                    </Finding>
                  </div>
                </Panel>
              </div>
            </>
          )}

          {/* FOOTER */}

          <footer className="flex flex-wrap items-center justify-between gap-3 border-t border-[#27272a] pt-5 text-[11px] text-zinc-600">
            <span>CloudGraph AI · Version 4.3</span>
            <span>
              GATv2 + GRU · Synthetic Research Prototype
            </span>
          </footer>
        </div>
      </main>
    </div>
  );
}
