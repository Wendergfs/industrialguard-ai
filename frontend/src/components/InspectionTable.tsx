import { ArrowUpRight, Image as ImageIcon } from "lucide-react";
import { Link } from "react-router-dom";
import type { InspectionResponse } from "../types/api";
import { formatDate, formatDuration, formatNumber } from "../utils/format";
import { StatusPill, SyntheticBadge } from "./ui";

export function InspectionTable({ items, compact = false }: { items: InspectionResponse[]; compact?: boolean }) {
  return <div className="overflow-x-auto">
    <table className="data-table">
      <thead><tr><th>Inspection</th><th>Decision</th><th>Score</th><th>Model</th>{!compact && <th>Latency</th>}<th>Time</th>{!compact && <th aria-label="Open inspection" />}</tr></thead>
      <tbody>{items.map((item) => <tr key={item.inspection_id}>
        <td><div className="flex min-w-48 items-center gap-3"><div className="grid size-9 shrink-0 place-items-center rounded-lg border border-line bg-slate-900 text-slate-500"><ImageIcon size={16} /></div><div className="min-w-0"><div className="truncate text-xs font-medium text-slate-200">{item.filename}</div><div className="mt-1 text-[10px] text-slate-500">{item.category} · {formatDate(item.timestamp)}</div></div></div></td>
        <td><StatusPill value={item.status === "failed" ? "Failed" : item.decision ?? "Unclassified"} tone={item.status === "failed" || !item.decision || item.decision === "uncertain" ? "neutral" : item.decision === "anomalous" ? "anomaly" : "normal"} />{item.synthetic && <div className="mt-1"><SyntheticBadge compact /></div>}</td>
        <td className="font-mono text-xs text-slate-300">{formatNumber(item.anomaly_score, 4)}</td>
        <td><div className="text-xs text-slate-300">{item.model_name}</div><div className="mt-1 text-[10px] text-slate-500">v{item.model_version}</div></td>
        {!compact && <td className="text-xs text-slate-400">{formatDuration(item.latency_ms)}</td>}
        <td className="text-xs text-slate-400">{formatDate(item.timestamp, { timeStyle: "short" })}</td>
        {!compact && <td className="text-right"><Link aria-label={`View ${item.filename}`} to={`/results/${encodeURIComponent(item.inspection_id)}`} className="table-action"><ArrowUpRight size={15} /></Link></td>}
      </tr>)}</tbody>
    </table>
  </div>;
}
