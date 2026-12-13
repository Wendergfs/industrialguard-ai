import { Link, useParams } from "react-router-dom";
import { useState } from "react";
import { ArrowLeft, Cpu } from "lucide-react";
import { LoadingState, PageHeader, Panel, QueryError, StatusPill, SyntheticBadge } from "../components/ui";
import { useModel, useModelVersion, useModelVersions } from "../hooks/useApi";
import { publicMetadataEntries } from "../utils/publicMetadata";

export function ModelDetailPage() {
  const { modelId = "" } = useParams();
  const query = useModel(modelId);
  const lifecycleModelName = modelId.includes(":") ? modelId.split(":", 1)[0] : "";
  const versions = useModelVersions(lifecycleModelName);
  const [selectedVersion, setSelectedVersion] = useState("");
  const versionDetail = useModelVersion(lifecycleModelName, selectedVersion);
  return <>
    <PageHeader eyebrow="Provider registry" title="Model details" description={modelId} action={<Link className="button-secondary" to="/models"><ArrowLeft size={14} /> Back to models</Link>} />
    {query.isLoading ? <LoadingState /> : query.isError ? <QueryError message={query.error.message} onRetry={() => void query.refetch()} /> : query.data ? <Panel><div className="p-6"><div className="flex items-center gap-3"><span className="grid size-12 place-items-center rounded-xl border border-electric/20 bg-electric/10 text-electric"><Cpu size={20} /></span><div><h2 className="text-lg font-semibold text-white">{query.data.name}</h2><p className="mt-1 text-xs text-slate-500">{query.data.model_id} | version {query.data.version}</p></div></div><div className="mt-5 flex flex-wrap items-center gap-3"><StatusPill value={query.data.available ? "Available" : "Unavailable"} tone={query.data.available ? "normal" : "neutral"} />{query.data.synthetic && <SyntheticBadge compact />}<span className="text-xs text-slate-400">Provider: {query.data.provider}</span></div><p className="mt-3 text-[10px] text-slate-600">Registry availability does not establish production approval.</p><dl className="mt-6 space-y-3 border-t border-line pt-5">{publicMetadataEntries(query.data.metadata).map(([key, value]) => <div key={key} className="flex justify-between gap-5 text-xs"><dt className="text-slate-500">{key}</dt><dd className="text-right text-slate-200">{String(value)}</dd></div>)}</dl></div></Panel> : <p className="text-sm text-slate-500">The API did not return this model.</p>}
    {query.data && <Panel className="mt-5" title="Registered lifecycle versions" subtitle="Model registry metadata returned by the Phase 13 lifecycle endpoint">
      {versions.isLoading ? <LoadingState /> : versions.isError ? <div className="p-5"><QueryError message={versions.error.message} onRetry={() => void versions.refetch()} /></div> : versions.data?.items.length ? <div className="overflow-x-auto"><table className="data-table"><thead><tr><th>Version</th><th>Category</th><th>Profile</th><th>Device</th><th>Status</th><th>Evaluation</th><th>Checkpoint</th><th>Calibration</th><th>Configuration</th><th /></tr></thead><tbody>{versions.data.items.map((entry) => <tr key={`${entry.model_name}-${entry.version}`}><td>{entry.version}</td><td>{entry.category}</td><td>{entry.profile}</td><td>{entry.device}</td><td>{entry.lifecycle_status}</td><td>{entry.evaluation_designation}</td><td title={entry.checkpoint_sha256.join(", ")}>{entry.checkpoint_sha256.length ? `${entry.checkpoint_sha256.length} hash(es)` : "Unavailable"}</td><td className="font-mono text-[10px]" title={entry.calibration_sha256}>{entry.calibration_sha256.slice(0, 12)}…</td><td className="font-mono text-[10px]" title={entry.configuration_fingerprint}>{entry.configuration_fingerprint.slice(0, 12)}…</td><td><button className="button-quiet" onClick={() => setSelectedVersion(entry.version)}>Verify</button></td></tr>)}</tbody></table></div> : <p className="p-5 text-sm text-slate-500">No registered lifecycle versions are available for this model.</p>}
    </Panel>}
    {selectedVersion && <Panel className="mt-5" title={`Verified registry version ${selectedVersion}`} subtitle="This detail endpoint performs registry integrity verification; it is not a production approval signal.">
      {versionDetail.isLoading ? <LoadingState /> : versionDetail.isError ? <div className="p-5"><QueryError message={versionDetail.error.message} onRetry={() => void versionDetail.refetch()} /></div> : versionDetail.data ? <dl className="grid gap-3 p-5 sm:grid-cols-2">{Object.entries(versionDetail.data).map(([key, value]) => <div key={key} className="min-w-0 rounded-lg border border-line p-3"><dt className="text-[10px] uppercase text-slate-500">{key}</dt><dd className="mt-1 break-all text-xs text-slate-200">{Array.isArray(value) ? value.join(", ") : String(value ?? "Unavailable")}</dd></div>)}</dl> : null}
    </Panel>}
  </>;
}
