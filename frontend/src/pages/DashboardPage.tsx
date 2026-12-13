import { useMemo } from "react";
import { Activity, AlertTriangle, ArrowUpRight, Clock3, ScanLine } from "lucide-react";
import { Link } from "react-router-dom";
import { ResponsiveContainer, AreaChart, Area, BarChart, Bar, CartesianGrid, Tooltip, XAxis, YAxis } from "recharts";
import { InspectionTable } from "../components/InspectionTable";
import { StatCard } from "../components/StatCard";
import { EmptyState, LoadingState, PageHeader, Panel, QueryError, SyntheticBadge } from "../components/ui";
import { useHealth, useMetrics, useReady, useInspections } from "../hooks/useApi";
import { formatDate } from "../utils/format";

export function DashboardPage() {
  const metrics = useMetrics();
  const health = useHealth();
  const ready = useReady();
  const inspections = useInspections({ limit: 100, sort_by: "created_at", sort_order: "desc" });
  const chart = useMemo(() => {
    const counts = new Map<string, { label: string; total: number; anomalous: number }>();
    for (const item of [...(inspections.data?.items ?? [])].reverse()) {
      const key = new Date(item.timestamp).toLocaleDateString(undefined, { month: "short", day: "numeric" });
      const row = counts.get(key) ?? { label: key, total: 0, anomalous: 0 };
      row.total += 1;
      if (item.decision === "anomalous") row.anomalous += 1;
      counts.set(key, row);
    }
    return Array.from(counts.values());
  }, [inspections.data]);
  const anomalousOnPage = (inspections.data?.items ?? []).filter((item) => item.decision === "anomalous").length;
  const normalOnPage = (inspections.data?.items ?? []).filter((item) => item.decision === "normal").length;
  const uncertainOnPage = (inspections.data?.items ?? []).filter((item) => item.decision === "uncertain").length;
  const categories = Array.from((inspections.data?.items ?? []).reduce((counts, item) => counts.set(item.category, (counts.get(item.category) ?? 0) + 1), new Map<string, number>()), ([category, count]) => ({ category, count }));
  const syntheticOnPage = (inspections.data?.items ?? []).some((item) => item.synthetic);
  const loading = metrics.isLoading || health.isLoading || ready.isLoading;
  return <>
    <PageHeader eyebrow="Operations overview" title="Inspection dashboard" description="Live service health, aggregate inspection counters and recent records from the configured API." action={<Link className="button-primary" to="/inspect"><ScanLine size={16} /> New inspection</Link>} />
    {(health.data?.inference_provider === "mock" || syntheticOnPage) && <div className="mb-5"><SyntheticBadge /><p className="mt-2 text-[11px] text-amber-200/70">Synthetic records are mock outputs and are excluded from claims about real model performance.</p></div>}
    {(metrics.isError || health.isError || ready.isError || inspections.isError) && <QueryError message="Some live service data could not be loaded." onRetry={() => { void metrics.refetch(); void health.refetch(); void ready.refetch(); void inspections.refetch(); }} />}
    {loading ? <LoadingState label="Connecting to the IndustrialGuard API..." /> : <>
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard label="Total inspections" value={metrics.data?.inspections_total.toLocaleString() ?? "--"} icon={ScanLine} detail="All persisted inspection records" />
        <StatCard label="Normal · latest page" value={inspections.data ? normalOnPage.toLocaleString() : "--"} icon={Activity} detail="Among up to 100 loaded records" />
        <StatCard label="Anomalous · latest page" value={inspections.data ? anomalousOnPage.toLocaleString() : "--"} icon={AlertTriangle} tone="rose" detail="Among up to 100 loaded records" />
        <StatCard label="Uncertain · latest page" value={inspections.data ? uncertainOnPage.toLocaleString() : "--"} icon={Clock3} detail="Among up to 100 loaded records" />
      </div>
      <div className="mt-5 grid gap-5 xl:grid-cols-[1.7fr_1fr]">
        <Panel title="Inspection activity" subtitle="Daily counts from the latest page returned by the API" className="min-h-[330px]">
          {inspections.isLoading ? <LoadingState /> : chart.length ? <div className="h-[260px] px-2 pb-3"><ResponsiveContainer width="100%" height="100%"><AreaChart data={chart} margin={{ left: 0, right: 8, top: 12, bottom: 0 }}><defs><linearGradient id="activityFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#4188ff" stopOpacity={0.32} /><stop offset="100%" stopColor="#4188ff" stopOpacity={0} /></linearGradient></defs><CartesianGrid stroke="#202b3b" strokeDasharray="3 4" vertical={false} /><XAxis dataKey="label" tick={{ fill: "#718096", fontSize: 11 }} axisLine={false} tickLine={false} /><YAxis allowDecimals={false} tick={{ fill: "#718096", fontSize: 11 }} axisLine={false} tickLine={false} /><Tooltip contentStyle={{ background: "#101927", border: "1px solid #263449", borderRadius: 12, color: "#e5edf8" }} /><Area type="monotone" dataKey="total" name="Inspections" stroke="#4d91ff" strokeWidth={2} fill="url(#activityFill)" /></AreaChart></ResponsiveContainer></div> : <EmptyState title="No activity yet" description="The API has not returned any inspection records." action={<Link className="button-secondary" to="/inspect">Inspect an image</Link>} />}
        </Panel>
        <Panel title="Service status" subtitle="Reported by live health endpoints"><div className="space-y-4 p-5"><StatusRow label="API" value={health.data?.status ?? "Unavailable"} ok={health.data?.status === "ok" || health.data?.status === "healthy"} /><StatusRow label="Readiness" value={ready.data?.status ?? "Unavailable"} ok={ready.data?.status === "ready"} /><StatusRow label="Database" value={health.data?.database_status ?? "Unknown"} ok={health.data?.database_status === "connected" || health.data?.database_status === "ok"} /><StatusRow label="Provider" value={health.data?.inference_provider ?? "Unknown"} ok={health.data?.inference_provider !== "mock"} /><p className="border-t border-line pt-4 text-xs leading-5 text-slate-500">Health and provider identity are read directly from the API. Mock provider outputs are synthetic.</p></div></Panel>
      </div>
      {categories.length > 0 && <Panel title="Inspections by category" subtitle="Distribution in the latest API page" className="mt-5"><div className="h-[240px] p-4"><ResponsiveContainer width="100%" height="100%"><BarChart data={categories}><CartesianGrid stroke="#202b3b" strokeDasharray="3 4" vertical={false} /><XAxis dataKey="category" tick={{ fill: "#718096", fontSize: 10 }} axisLine={false} tickLine={false} /><YAxis allowDecimals={false} tick={{ fill: "#718096", fontSize: 11 }} axisLine={false} tickLine={false} /><Tooltip contentStyle={{ background: "#101927", border: "1px solid #263449", borderRadius: 12, color: "#e5edf8" }} /><Bar dataKey="count" name="Inspections" fill="#4d91ff" radius={[5, 5, 0, 0]} /></BarChart></ResponsiveContainer></div></Panel>}
      <Panel title="Latest inspections" subtitle="Most recent records returned by /inspections" className="mt-5" action={<Link className="button-quiet" to="/results">View history <ArrowUpRight size={14} /></Link>}>
        {inspections.isError ? <QueryError message="Could not load recent inspections." onRetry={() => void inspections.refetch()} /> : inspections.isLoading ? <LoadingState /> : inspections.data?.items.length ? <InspectionTable items={inspections.data.items.slice(0, 6)} /> : <EmptyState title="No inspections recorded" description="Run an inspection to see its API response here." action={<Link className="button-secondary" to="/inspect">Inspect an image</Link>} />}
      </Panel>
      <Panel title="Recent anomaly detections" subtitle="Anomalous decisions within the latest API page" className="mt-5">
        {inspections.isLoading ? <LoadingState /> : inspections.data?.items.some((item) => item.decision === "anomalous") ? <InspectionTable compact items={inspections.data.items.filter((item) => item.decision === "anomalous").slice(0, 5)} /> : <EmptyState title="No anomalies in the latest page" description="This is a statement about the records currently returned, not a claim about older inspections." />}
      </Panel>
      {inspections.data && <p className="mt-3 text-right text-[11px] text-slate-600">Latest page loaded {formatDate(new Date().toISOString())}; charts describe only these records.</p>}
    </>}
  </>;
}

function StatusRow({ label, value, ok }: { label: string; value: string; ok: boolean }) { return <div className="flex items-center justify-between gap-3"><span className="text-xs text-slate-400">{label}</span><span className="flex items-center gap-2 text-xs font-medium text-slate-200"><i className={`size-1.5 rounded-full ${ok ? "bg-emerald-400" : "bg-amber-400"}`} />{value}</span></div>; }
