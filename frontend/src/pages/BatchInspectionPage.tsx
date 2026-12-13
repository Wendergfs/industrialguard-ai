import { useEffect, useState } from "react";
import { ArrowRight, CheckCircle2, CircleAlert, X } from "lucide-react";
import type { AxiosProgressEvent } from "axios";
import { useQueryClient } from "@tanstack/react-query";
import { CategoryField, supportedCategories } from "../components/CategoryField";
import { UploadDropzone, type UploadIssue } from "../components/UploadDropzone";
import { PageHeader, Panel, QueryError, SyntheticBadge } from "../components/ui";
import { useBatchInspectionMutation, useModels } from "../hooks/useApi";
import { useToast } from "../components/ToastProvider";
import type { BatchInspectionResponse } from "../types/api";
import { formatDuration, formatNumber } from "../utils/format";
import { Link } from "react-router-dom";
import { positiveIntegerSetting } from "../utils/config";

const MAX_BATCH_FILES = positiveIntegerSetting(import.meta.env.VITE_MAX_BATCH_FILES, 8);
const MAX_IMAGE_DIMENSION = positiveIntegerSetting(import.meta.env.VITE_MAX_IMAGE_DIMENSION, 4096);
const MAX_UPLOAD_MB = positiveIntegerSetting(import.meta.env.VITE_MAX_UPLOAD_MB, 10);

export function BatchInspectionPage() {
  const [category, setCategory] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [issues, setIssues] = useState<UploadIssue[]>([]);
  const [progress, setProgress] = useState(0);
  const [response, setResponse] = useState<BatchInspectionResponse | null>(null);
  const [requestError, setRequestError] = useState("");
  const models = useModels();
  const mutation = useBatchInspectionMutation();
  const toast = useToast();
  const queryClient = useQueryClient();
  useEffect(() => { if (!category && models.data?.items.length) setCategory(supportedCategories(models.data.items)[0] ?? ""); }, [category, models.data]);
  const onFiles = (next: File[], nextIssues: UploadIssue[]) => { setFiles(next); setIssues(nextIssues); setResponse(null); setRequestError(""); mutation.reset(); setProgress(0); };
  async function inspectBatch() {
    if (!files.length || !category.trim()) return;
    setRequestError("");
    try {
      const result = await mutation.mutateAsync({ files, options: { category: category.trim(), onUploadProgress: (event: AxiosProgressEvent) => setProgress(event.total ? Math.round((event.loaded / event.total) * 100) : 0) } });
      setResponse(result);
      toast.notify(`Batch ${result.status}: ${result.succeeded} succeeded, ${result.failed} failed.`, result.failed ? "error" : "success");
      await Promise.all([queryClient.invalidateQueries({ queryKey: ["metrics"] }), queryClient.invalidateQueries({ queryKey: ["inspections"] })]);
    } catch (error) { const message = error instanceof Error ? error.message : "Batch request failed."; setRequestError(message); toast.notify(message, "error"); }
  }
  return <>
    <PageHeader eyebrow="Multiple images" title="Batch inspection" description="Submit a bounded group of files through the Phase 13 batch inspection endpoint. Each item retains its own result or failure." />
    <div className="grid gap-5 xl:grid-cols-2">
      <Panel title="Batch input" subtitle={`The API batch limit is configured by MAX_BATCH_SIZE. This client UI limit is ${MAX_BATCH_FILES}; align VITE_MAX_BATCH_FILES with the backend.`}><div className="p-5">
        <CategoryField value={category} onChange={setCategory} models={models.data?.items} id="batch-category" />
        <UploadDropzone multiple maxFiles={MAX_BATCH_FILES} maxSizeMb={MAX_UPLOAD_MB} maxDimension={MAX_IMAGE_DIMENSION} files={files} onChange={onFiles} />
        {issues.length > 0 && <ul className="mt-4 space-y-1" role="alert">{issues.map((item) => <li key={item.filename} className="text-xs text-rose-300">{item.filename}: {item.message}</li>)}</ul>}
        {files.length > 0 && <ul className="mt-4 divide-y divide-line rounded-xl border border-line">{files.map((file, index) => <li key={file.name + file.lastModified} className="flex items-center justify-between gap-3 px-3 py-2.5 text-xs text-slate-300"><span className="truncate">{index + 1}. {file.name}</span><span className="shrink-0 text-slate-500">{(file.size / 1024).toFixed(0)} KB</span><button aria-label={`Remove ${file.name}`} className="text-slate-500 hover:text-white" onClick={() => onFiles(files.filter((_, i) => i !== index), issues)}><X size={14} /></button></li>)}</ul>}
        <button className="button-primary mt-5" disabled={!files.length || !category.trim() || mutation.isPending} onClick={() => void inspectBatch()}><ArrowRight size={15} />{mutation.isPending ? "Submitting batch..." : `Analyze ${files.length} images`}</button>
        {mutation.isPending && <div className="mt-4" role="progressbar" aria-valuenow={progress} aria-valuemin={0} aria-valuemax={100}><div className="mb-2 text-xs text-slate-400">Upload progress: {progress}%</div><div className="h-1.5 rounded-full bg-slate-800"><div className="h-1.5 rounded-full bg-electric" style={{ width: progress + "%" }} /></div></div>}
        {(mutation.isError || requestError) && <div className="mt-4"><QueryError message={requestError || mutation.error?.message || "Batch request failed."} onRetry={() => void inspectBatch()} /></div>}
      </div></Panel>
      <Panel title="Batch results" subtitle={response ? `Batch ${response.batch_id} · ${response.status}` : "Per-file API responses and errors appear here."}>
        {response ? <div className="p-5"><div className="mb-4 grid grid-cols-3 gap-2"><Summary label="Total" value={response.total} /><Summary label="Succeeded" value={response.succeeded} /><Summary label="Failed" value={response.failed} /></div>
          <ul className="space-y-2">{response.items.map((item, index) => <li key={item.inspection?.inspection_id ?? item.filename + index} className="rounded-xl border border-line bg-slate-900/45 p-3"><div className="flex items-start gap-3"><div className="mt-0.5">{item.inspection ? <CheckCircle2 size={16} className="text-emerald-400" /> : <CircleAlert size={16} className="text-rose-400" />}</div><div className="min-w-0 flex-1"><div className="flex flex-wrap items-center gap-2"><p className="truncate text-xs font-semibold text-slate-200">{item.filename}</p>{item.inspection?.synthetic && <SyntheticBadge compact />}</div>
            {item.inspection ? <><p className="mt-1 text-xs text-slate-400">{item.inspection.decision ?? "Unclassified"} · score {formatNumber(item.inspection.anomaly_score, 4)} · {formatDuration(item.inspection.latency_ms)}</p><Link className="button-quiet mt-2" to={`/results/${encodeURIComponent(item.inspection.inspection_id)}`}>Open inspection</Link></> : <p className="mt-1 text-xs text-rose-300">{item.error?.code ?? "ERROR"}: {item.error?.message ?? "No inspection returned"}</p>}
          </div></div></li>)}</ul></div> : <div className="p-5 text-sm text-slate-500">No batch submitted.</div>}
      </Panel>
    </div>
  </>;
}

function Summary({ label, value }: { label: string; value: number }) { return <div className="rounded-xl border border-line bg-slate-900/55 p-3"><p className="text-[10px] uppercase tracking-wider text-slate-500">{label}</p><p className="mt-1 text-lg font-semibold text-white">{value}</p></div>; }
