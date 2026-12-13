import { useMemo, useState } from "react";
import { Activity, Clock3, ScanLine, ShieldAlert } from "lucide-react";
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis, Pie, PieChart, Cell, Legend } from "recharts";
import { StatCard } from "../components/StatCard";
import { LoadingState, PageHeader, Panel, QueryError } from "../components/ui";
import { useMetrics, useInspections } from "../hooks/useApi";
import { formatDuration } from "../utils/format";

export function AnalyticsPage() {
  const [period, setPeriod] = useState("30");
  const metrics = useMetrics();
  const inspections = useInspections({ limit: 200, sort_by: "created_at", sort_order: "desc" });
  const filtered = useMemo(() => {
    const cutoff = Date.now() - Number(period) * 86400000;
    return (inspections.data?.items ?? []).filter((item) => new Date(item.timestamp).getTime() >= cutoff);
  }, [inspections.data, period]);
  const distribution = [{ name: "Normal", value: filtered.filter((item) => item.decision === "normal").length, color: "#35c891" }, { name: "Anomalous", value: filtered.filter((item) => item.decision === "anomalous").length, color: "#f06c78" }, { name: "Uncertain", value: filtered.filter((item) => item.decision === "uncertain").length, color: "#f5bd4f" }, { name: "Unclassified", value: filtered.filter((item) => item.decision == null).length, color: "#64748b" }].filter((item) => item.value > 0);
  const timeline = new Map<string, number>();
  [...filtered].reverse().forEach((item) => { const day = new Date(item.timestamp).toLocaleDateString(undefined, { month: "short", day: "numeric" }); timeline.set(day, (timeline.get(day) ?? 0) + 1); });
  return <>
    <PageHeader eyebrow="Service metrics" title="Analytics" description="Aggregate inspection counters come from /metrics. Charts summarize the latest inspection page and are not full-history aggregations." action={<select aria-label="Analytics period" className="field w-auto" value={period} onChange={(event) => setPeriod(event.target.value)}><option value="7">Last 7 days</option><option value="30">Last 30 days</option><option value="90">Last 90 days</option></select>} />
    {(metrics.isError || inspections.isError) && <QueryError message="Analytics data could not be fully loaded." onRetry={() => { void metrics.refetch(); void inspections.refetch(); }} />}
    {metrics.isLoading ? <LoadingState /> : <>
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4"><StatCard label="Inspections" value={metrics.data?.inspections_total.toLocaleString() ?? "--"} icon={ScanLine} detail="All-time inspection count" /><StatCard label="Completed" value={metrics.data?.inspections_completed.toLocaleString() ?? "--"} icon={Activity} detail="All-time inspection count" /><StatCard label="Failed" value={metrics.data?.inspections_failed.toLocaleString() ?? "--"} icon={ShieldAlert} detail="All-time inspection count" tone="rose" /><StatCard label="Average latency" value={metrics.data ? formatDuration(metrics.data.average_inspection_latency_ms) : "--"} icon={Clock3} detail="Completed inspections" /></div>
      <div className="mt-5 grid gap-5 xl:grid-cols-[1.5fr_1fr]"><Panel title="Recent activity" subtitle={`Latest ${inspections.data?.items.length ?? 0} records in selected time window`} className="min-h-[330px]">{inspections.isLoading ? <LoadingState /> : timeline.size ? <div className="h-[270px] p-3"><ResponsiveContainer width="100%" height="100%"><AreaChart data={Array.from(timeline, ([day, count]) => ({ day, count }))}><CartesianGrid stroke="#202b3b" strokeDasharray="3 4" vertical={false} /><XAxis dataKey="day" tick={{ fill: "#718096", fontSize: 11 }} axisLine={false} tickLine={false} /><YAxis allowDecimals={false} tick={{ fill: "#718096", fontSize: 11 }} axisLine={false} tickLine={false} /><Tooltip contentStyle={{ background: "#101927", border: "1px solid #263449", borderRadius: 12 }} /><Area dataKey="count" name="Inspections" type="monotone" stroke="#4d91ff" fill="#4188ff22" /></AreaChart></ResponsiveContainer></div> : <div className="p-5 text-sm text-slate-500">No records in this window on the loaded page.</div>}</Panel>
        <Panel title="Decision distribution" subtitle="Loaded records only">{inspections.isLoading ? <LoadingState /> : distribution.length ? <div className="h-[270px] p-2"><ResponsiveContainer width="100%" height="100%"><PieChart><Pie data={distribution} dataKey="value" nameKey="name" innerRadius={65} outerRadius={92} paddingAngle={4}>{distribution.map((item) => <Cell key={item.name} fill={item.color} />)}</Pie><Tooltip contentStyle={{ background: "#101927", border: "1px solid #263449", borderRadius: 12 }} /><Legend /></PieChart></ResponsiveContainer></div> : <div className="p-5 text-sm text-slate-500">No inspection records available.</div>}</Panel></div>
      <p className="mt-4 text-xs text-slate-600">Decision and activity charts use at most 200 records. Aggregate counters are shown separately as returned by the API.</p>
    </>}
  </>;
}
