import { useEffect, useMemo, useState } from "react";
import { ArrowRight, RotateCcw } from "lucide-react";
import type { AxiosProgressEvent } from "axios";
import { useQueryClient } from "@tanstack/react-query";
import { ResultCard } from "../components/ResultCard";
import { CategoryField, supportedCategories } from "../components/CategoryField";
import { UploadDropzone, type UploadIssue } from "../components/UploadDropzone";
import { PageHeader, Panel, QueryError } from "../components/ui";
import { useAnomalyMap, useInspectionMutation, useModels } from "../hooks/useApi";
import type { InspectionResponse } from "../types/api";
import { useToast } from "../components/ToastProvider";
import { positiveIntegerSetting } from "../utils/config";

const MAX_UPLOAD_MB = positiveIntegerSetting(import.meta.env.VITE_MAX_UPLOAD_MB, 10);
const MAX_IMAGE_DIMENSION = positiveIntegerSetting(import.meta.env.VITE_MAX_IMAGE_DIMENSION, 4096);

export function InspectionPage() {
  const [category, setCategory] = useState("");
  const [modelName, setModelName] = useState("");
  const [modelVersion, setModelVersion] = useState("");
  const [inferenceProfile, setInferenceProfile] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [issues, setIssues] = useState<UploadIssue[]>([]);
  const [progress, setProgress] = useState(0);
  const [inspection, setInspection] = useState<InspectionResponse | null>(null);
  const [requestError, setRequestError] = useState("");
  const models = useModels();
  const mutation = useInspectionMutation();
  const anomalyMap = useAnomalyMap(inspection?.inspection_id ?? "", Boolean(inspection?.anomaly_map_url));
  const toast = useToast();
  const queryClient = useQueryClient();
  const previewUrl = useMemo(() => files[0] && typeof URL.createObjectURL === "function" ? URL.createObjectURL(files[0]) : "", [files]);
  useEffect(() => { if (!category && models.data?.items.length) setCategory(supportedCategories(models.data.items)[0] ?? ""); }, [category, models.data]);
  useEffect(() => () => { if (previewUrl) URL.revokeObjectURL(previewUrl); }, [previewUrl]);

  const onFiles = (next: File[], nextIssues: UploadIssue[]) => { setFiles(next); setIssues(nextIssues); setInspection(null); setRequestError(""); mutation.reset(); setProgress(0); };
  const onProgress = (event: AxiosProgressEvent) => setProgress(event.total ? Math.round((event.loaded / event.total) * 100) : 0);
  async function analyze() {
    if (!files[0] || !category.trim()) return;
    setRequestError("");
    try {
      const response = await mutation.mutateAsync({ file: files[0], options: { category: category.trim(), modelName: modelName || undefined, modelVersion: modelVersion || undefined, inferenceProfile: inferenceProfile || undefined, onUploadProgress: onProgress } });
      setInspection(response);
      toast.notify(response.synthetic ? "Inspection complete - output is synthetic." : "Inspection complete.");
      await Promise.all([queryClient.invalidateQueries({ queryKey: ["metrics"] }), queryClient.invalidateQueries({ queryKey: ["inspections"] })]);
    } catch (error) { const message = error instanceof Error ? error.message : "Inspection request failed."; setRequestError(message); toast.notify(message, "error"); }
  }

  return <>
    <PageHeader eyebrow="Single image" title="Inspect an image" description="Upload one supported image and send it to the configured Phase 13 inspection API." />
    <div className="grid gap-5 xl:grid-cols-[1.05fr_0.95fr]">
      <Panel title="Image input" subtitle="The API processes the upload and applies its configured retention policy."><div className="p-5">
        <CategoryField value={category} onChange={(nextCategory) => { setCategory(nextCategory); const selected = models.data?.items.find((entry) => entry.model_id === modelName); if (selected && selected.metadata.category !== nextCategory) { setModelName(""); setModelVersion(""); setInferenceProfile(""); } }} models={models.data?.items} />
        <ModelOptions models={models.data?.items} modelName={modelName} onSelectModel={(id) => { setModelName(id); setModelVersion(""); setInferenceProfile(""); const modelCategory = models.data?.items.find((entry) => entry.model_id === id)?.metadata.category; if (typeof modelCategory === "string") setCategory(modelCategory); }} modelVersion={modelVersion} setModelVersion={setModelVersion} inferenceProfile={inferenceProfile} setInferenceProfile={setInferenceProfile} />
        <UploadDropzone multiple={false} maxFiles={1} maxSizeMb={MAX_UPLOAD_MB} maxDimension={MAX_IMAGE_DIMENSION} files={files} onChange={onFiles} />
        {issues.length > 0 && <ul className="mt-4 space-y-2" role="alert">{issues.map((issue) => <li key={issue.filename} className="text-xs text-rose-300">{issue.filename}: {issue.message}</li>)}</ul>}
        {previewUrl && <div className="mt-5 overflow-hidden rounded-xl border border-line bg-black/20"><img src={previewUrl} alt="Selected inspection preview" className="max-h-80 w-full object-contain" /></div>}
        {!models.isLoading && (models.data?.items.length ?? 0) === 0 && <p className="mt-3 text-[11px] text-amber-200">No model categories are exposed by the current provider. Enter a category accepted by the backend; it will validate the request.</p>}
        <div className="mt-5 flex flex-wrap gap-2"><button className="button-primary" onClick={() => void analyze()} disabled={!files.length || !category.trim() || mutation.isPending}><ArrowRight size={15} />{mutation.isPending ? "Analyzing..." : "Analyze image"}</button><button className="button-secondary" onClick={() => onFiles([], [])} disabled={!files.length && !inspection}><RotateCcw size={14} />Reset</button></div>
        {mutation.isPending && <div className="mt-5" role="progressbar" aria-valuenow={progress} aria-valuemin={0} aria-valuemax={100}><div className="mb-2 flex justify-between text-xs text-slate-400"><span>Uploading to API</span><span>{progress}%</span></div><div className="h-1.5 overflow-hidden rounded-full bg-slate-800"><div className="h-full rounded-full bg-electric transition-all" style={{ width: progress + "%" }} /></div></div>}
        {(mutation.isError || requestError) && <div className="mt-4"><QueryError message={requestError || mutation.error?.message || "Inspection request failed."} onRetry={() => void analyze()} /></div>}
      </div></Panel>
      <div>{inspection ? <>{anomalyMap.isError && <div className="mb-4"><QueryError message="Inspection was recorded, but its anomaly map could not be retrieved." onRetry={() => void anomalyMap.refetch()} /></div>}<ResultCard result={inspection} originalUrl={previewUrl} anomalyMap={anomalyMap.data} /></> : <Panel title="Analysis result" subtitle="The API response will appear here after submission."><div className="p-5 text-sm text-slate-500">No inspection has been requested.</div></Panel>}</div>
    </div>
  </>;
}

function ModelOptions({ models, modelName, onSelectModel, modelVersion, setModelVersion, inferenceProfile, setInferenceProfile }: {
  models: import("../types/api").ModelResponse[] | undefined; modelName: string; onSelectModel: (value: string) => void;
  modelVersion: string; setModelVersion: (value: string) => void;
  inferenceProfile: string; setInferenceProfile: (value: string) => void;
}) {
  const model = models?.find((entry) => entry.model_id === modelName);
  const activeProfile = typeof model?.metadata.registry_profile === "string" ? model.metadata.registry_profile : "";
  return <div className="mb-4 grid gap-3 sm:grid-cols-3">
    <label className="text-xs text-slate-400">Available model<select aria-label="Available model" className="field mt-2" value={modelName} onChange={(event) => onSelectModel(event.target.value)}><option value="">Backend default</option>{(models ?? []).map((entry) => <option key={entry.model_id} value={entry.model_id}>{entry.name} · {entry.metadata.category ?? entry.model_id}{entry.synthetic ? " · synthetic" : ""}</option>)}</select></label>
    <label className="text-xs text-slate-400">Active version<select aria-label="Active version" className="field mt-2" value={modelVersion} onChange={(event) => setModelVersion(event.target.value)} disabled={!model}><option value="">Backend default</option>{model && <option value={model.version}>{model.version}</option>}</select></label>
    <label className="text-xs text-slate-400">Inference profile<select aria-label="Inference profile" className="field mt-2" value={inferenceProfile} onChange={(event) => setInferenceProfile(event.target.value)} disabled={!activeProfile}><option value="">Backend default</option>{activeProfile && <option value={activeProfile}>{activeProfile}</option>}</select>
      {model && <span className="mt-1 block text-[10px] text-slate-600">Provider reports {model.available ? "available" : "unavailable"}; the backend remains authoritative.</span>}
    </label>
  </div>;
}
