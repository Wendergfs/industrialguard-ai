import { ArrowLeft, Clock3, Gauge, Hash, Layers3 } from "lucide-react";
import { Link } from "react-router-dom";
import type { AnomalyMapResponse, InspectionResponse } from "../types/api";
import { formatDate, formatDuration, formatNumber } from "../utils/format";
import { apiAssetUrl } from "../services/api";
import { AnomalyMapVisual } from "./AnomalyMapVisual";
import { Panel, StatusPill, SyntheticBadge } from "./ui";

export function ResultCard({ result, originalUrl, anomalyMap, backTo = "/results" }: {
  result: InspectionResponse;
  originalUrl?: string | null;
  anomalyMap?: AnomalyMapResponse | null;
  backTo?: string;
}) {
  const decision = result.decision;
  const tone = decision === "anomalous" ? "anomaly" : decision === "normal" ? "normal" : "neutral";
  const displayMap = anomalyMap ?? null;
  const image = originalUrl ?? apiAssetUrl(result.image_url);
  return <div className="space-y-5">
    <div className={`rounded-2xl border p-5 sm:p-7 ${tone === "anomaly" ? "border-alert/20 bg-alert/[0.045]" : tone === "normal" ? "border-mint/20 bg-mint/[0.035]" : "border-line bg-slate-900/40"}`}>
      <div className="flex flex-col justify-between gap-5 sm:flex-row sm:items-start"><div>
        <div className="flex flex-wrap items-center gap-2"><StatusPill value={result.status === "failed" ? "Failed" : decision ?? "Unclassified"} tone={result.status === "failed" || decision === "uncertain" || !decision ? "neutral" : tone} />{result.synthetic && <SyntheticBadge />}</div>
        <h2 className="mt-4 break-all text-lg font-semibold text-white">{result.filename}</h2>
        <p className="mt-1 text-xs text-slate-500">Inspection {result.inspection_id} · {formatDate(result.timestamp)}</p>
      </div><Link className="button-quiet self-start" to={backTo}><ArrowLeft size={15} /> Back</Link></div>
      {result.status === "failed" ? <p className="mt-6 rounded-xl border border-alert/20 bg-slate-950/30 p-4 text-sm text-rose-200">This inspection failed. {result.error_code ?? "The API returned no additional error code."}</p> : <div className="mt-7 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <Metric label="Anomaly score" value={formatNumber(result.anomaly_score, 5)} icon={<Gauge size={16} />} />
        <Metric label="Decision threshold" value={formatNumber(result.threshold, 5)} icon={<Layers3 size={16} />} />
        <Metric label="Decision" value={decision ?? "Unavailable"} icon={<Hash size={16} />} />
        <Metric label="Inference latency" value={formatDuration(result.latency_ms)} icon={<Clock3 size={16} />} />
      </div>}
      <p className="mt-4 text-[11px] text-slate-500">{result.score_semantics}</p>
    </div>
    <div className="grid gap-5 xl:grid-cols-[1.1fr_.9fr]">
      <Panel title="Visual inspection" subtitle={image ? "Persisted source image and API-returned anomaly map" : "The API reports no persisted source image for this inspection."}>
        {image ? <div className="grid gap-5 p-5 lg:grid-cols-2"><div><p className="mb-2 text-[10px] font-semibold uppercase tracking-widest text-slate-500">Original image</p><div className="grid aspect-square place-items-center overflow-hidden rounded-xl border border-line bg-slate-950"><img src={image} alt="Original inspection image" className="size-full object-contain" /></div></div><div><p className="mb-2 text-[10px] font-semibold uppercase tracking-widest text-slate-500">Anomaly heatmap</p><AnomalyMapVisual anomalyMap={displayMap} originalUrl={image} synthetic={result.synthetic} /></div></div> : <div className="p-5"><AnomalyMapVisual anomalyMap={displayMap} synthetic={result.synthetic} /></div>}
        {!displayMap && result.anomaly_map_url && <p className="px-5 pb-4 text-xs text-slate-500">Map data is not included in the inspection summary.</p>}
      </Panel>
      <Panel title="Inspection metadata" subtitle="Values returned by the configured inspection API provider"><div className="divide-y divide-line/70 px-5">
        <Meta label="Inspection ID" value={result.inspection_id} mono /><Meta label="Category" value={result.category} /><Meta label="Model" value={result.model_name} /><Meta label="Model version" value={result.model_version} /><Meta label="Inference profile" value={result.inference_profile} /><Meta label="Result origin" value={result.synthetic ? "Synthetic mock output" : "Provider reported non-synthetic"} />
        {result.batch_id && <Meta label="Batch ID" value={result.batch_id} mono />}{result.anomaly_map && <Meta label="Map dimensions" value={`${result.anomaly_map.width ?? "?"} × ${result.anomaly_map.height ?? "?"}`} />}
        {result.checkpoint_sha256?.map((hash, index) => <Meta key={`${hash}-${index}`} label={`Checkpoint SHA-256 ${index + 1}`} value={hash} mono />)}{result.calibration_sha256 && <Meta label="Calibration SHA-256" value={result.calibration_sha256} mono />}
      </div></Panel>
    </div>
    {result.uncertainty && <Panel title="Uncertainty details" subtitle="Provider-reported uncertainty metadata"><pre className="overflow-auto p-5 text-xs text-slate-300">{JSON.stringify(result.uncertainty, null, 2)}</pre></Panel>}
    {result.defect_regions && result.defect_regions.length > 0 && <Panel title="Detected defect regions" subtitle="Coordinates and scores returned by the API"><div className="overflow-x-auto"><table className="data-table"><thead><tr><th>Region</th><th>X</th><th>Y</th><th>Width</th><th>Height</th><th>Area</th><th>Region score</th></tr></thead><tbody>{result.defect_regions.map((region, index) => <tr key={`${region.x}-${region.y}-${index}`}><td>{index + 1}</td><td>{region.x}</td><td>{region.y}</td><td>{region.width}</td><td>{region.height}</td><td>{region.area}</td><td>{formatNumber(region.region_score, 5)}</td></tr>)}</tbody></table></div></Panel>}
  </div>;
}

function Metric({ label, value, icon }: { label: string; value: string; icon: React.ReactNode }) {
  return <div className="rounded-xl border border-line bg-slate-950/35 p-4"><div className="flex items-center gap-2 text-slate-500">{icon}<span className="text-[10px] uppercase tracking-wider">{label}</span></div><div className="mt-3 break-all text-lg font-semibold text-white">{value}</div></div>;
}
function Meta({ label, value, mono = false }: { label: string; value: string; mono?: boolean }) {
  return <div className="flex flex-col gap-1.5 py-3 sm:flex-row sm:items-center sm:justify-between"><span className="text-xs text-slate-500">{label}</span><span className={`break-all text-right text-xs text-slate-300 ${mono ? "font-mono" : ""}`}>{value}</span></div>;
}
