import { Cpu, Layers3 } from "lucide-react";
import { Link } from "react-router-dom";
import { LoadingState, PageHeader, Panel, QueryError, StatusPill, SyntheticBadge } from "../components/ui";
import { useHealth, useModels } from "../hooks/useApi";
import { publicMetadataEntries } from "../utils/publicMetadata";

export function ModelsPage() {
  const query = useModels();
  const health = useHealth();
  return <>
    <PageHeader eyebrow="Inference providers" title="Models & providers" description="Availability and model identity are reported by the configured backend." />
    {health.data?.inference_provider === "mock" && <div className="mb-5"><SyntheticBadge /></div>}
    <Panel title="Configured models" subtitle={query.data ? query.data.total + " model entries returned by /models" : "Live model registry response"}>
      {query.isLoading ? <LoadingState /> : query.isError ? <div className="p-5"><QueryError message={query.error.message} onRetry={() => void query.refetch()} /></div> : query.data?.items.length ? <div className="grid gap-4 p-5 md:grid-cols-2 xl:grid-cols-3">{query.data.items.map((model) => <article key={model.model_id} className="rounded-2xl border border-line bg-slate-900/50 p-5"><div className="flex items-start justify-between"><span className="grid size-10 place-items-center rounded-xl border border-electric/15 bg-electric/10 text-electric"><Cpu size={18} /></span><StatusPill value={model.available ? "Available" : "Unavailable"} tone={model.available ? "normal" : "neutral"} /></div><h2 className="mt-4 text-base font-semibold text-white">{model.name}</h2><p className="mt-1 text-xs text-slate-500">{model.model_id} | version {model.version}</p><div className="mt-4 flex items-center gap-2 text-xs text-slate-400"><Layers3 size={14} /> Provider: {model.provider}</div>{model.synthetic && <div className="mt-4"><SyntheticBadge compact /></div>}<dl className="mt-4 space-y-2 border-t border-line pt-4">{publicMetadataEntries(model.metadata).map(([key, value]) => <div key={key} className="flex justify-between gap-3 text-[11px]"><dt className="text-slate-500">{key}</dt><dd className="text-right text-slate-300">{String(value)}</dd></div>)}</dl><p className="mt-3 text-[10px] text-slate-600">Availability is reported by the API and does not imply production approval.</p><Link className="button-quiet mt-3" to={"/models/" + encodeURIComponent(model.model_id)}>Model details</Link></article>)}</div> : <div className="p-5 text-sm text-slate-500">The backend returned no model entries.</div>}
    </Panel>
  </>;
}
