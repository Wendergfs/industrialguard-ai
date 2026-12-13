import { Link, useParams } from "react-router-dom";
import { ArrowLeft } from "lucide-react";
import { ResultCard } from "../components/ResultCard";
import { EmptyState, LoadingState, PageHeader, QueryError } from "../components/ui";
import { useAnomalyMap, useInspectionReport } from "../hooks/useApi";

export function ResultDetailPage() {
  const { predictionId = "" } = useParams();
  const report = useInspectionReport(predictionId);
  const map = useAnomalyMap(predictionId, Boolean(report.data?.anomaly_map_available));
  return <>
    <PageHeader eyebrow="Inspection record" title="Inspection details" description={predictionId} action={<Link className="button-secondary" to="/results"><ArrowLeft size={15} /> Back to history</Link>} />
    {report.isLoading ? <LoadingState /> : report.isError ? <QueryError message={report.error.message} onRetry={() => void report.refetch()} /> : report.data ? <>
      {report.data.notes.map((note) => <p key={note} className="mb-4 rounded-lg border border-amber-500/20 bg-amber-500/5 p-3 text-xs text-amber-200">{note}</p>)}
      {map.isError && <div className="mb-4"><QueryError message="The API report exists, but the anomaly map could not be loaded." onRetry={() => void map.refetch()} /></div>}
      <ResultCard result={report.data.inspection} anomalyMap={map.data} />
      <PanelReport report={report.data} />
    </> : <EmptyState title="Inspection unavailable" description="The API did not return an inspection for this identifier." />}
  </>;
}

function PanelReport({ report }: { report: { image_available: boolean; anomaly_map_available: boolean; notes: string[] } }) {
  return <div className="mt-5 rounded-xl border border-line bg-slate-900/40 p-4 text-xs text-slate-400"><h2 className="mb-2 font-semibold text-slate-200">Artifact availability report</h2><p>Source image: {report.image_available ? "available through the API" : "not available"}</p><p>Anomaly map: {report.anomaly_map_available ? "available through the API" : "not available"}</p></div>;
}
