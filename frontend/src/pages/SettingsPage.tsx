import { useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { Check, ExternalLink, Save } from "lucide-react";
import { getApiBaseUrl, saveApiBaseUrl } from "../services/api";
import { useHealth, useMLOpsHealth, useReady } from "../hooks/useApi";
import { useToast } from "../components/ToastProvider";
import { PageHeader, Panel, QueryError, StatusPill } from "../components/ui";

export function SettingsPage() {
  const [url, setUrl] = useState(getApiBaseUrl());
  const [message, setMessage] = useState("");
  const [saveError, setSaveError] = useState("");
  const health = useHealth();
  const ready = useReady();
  const mlops = useMLOpsHealth();
  const toast = useToast();
  const queryClient = useQueryClient();
  function save() {
    try { saveApiBaseUrl(url); setUrl(getApiBaseUrl()); setSaveError(""); setMessage("Backend URL saved for this browser."); toast.notify("Backend URL saved. Refreshing live data..."); void queryClient.invalidateQueries(); void health.refetch(); void ready.refetch(); }
    catch (error) { setMessage(""); const message = error instanceof Error ? error.message : "Could not save backend URL."; setSaveError(message); toast.notify(message, "error"); }
  }
  return <>
    <PageHeader eyebrow="Application configuration" title="Settings" description="Configure the backend API used by this browser. No authentication system is configured by this frontend." />
    <div className="grid gap-5 xl:grid-cols-[1.1fr_0.9fr]">
      <Panel title="Backend connection" subtitle="Leave blank to use the Vite /api proxy in local development."><div className="space-y-4 p-5">
        <label className="block text-xs font-medium text-slate-300" htmlFor="backend-url">Backend base URL<input id="backend-url" className="field mt-2" value={url} onChange={(e) => { setUrl(e.target.value); setMessage(""); }} placeholder="https://inspection-api.example" /></label>
        <p className="text-xs leading-5 text-slate-500">URL is stored in this browser's local storage. Use the backend origin only; the client adds /api/v1. In development, Vite proxies requests to http://127.0.0.1:8000 unless VITE_API_PROXY_TARGET is set.</p>
        <button className="button-primary" onClick={save}><Save size={15} />Save and reconnect</button>
        {message && <p role="status" className="text-xs text-emerald-300"><Check size={13} className="mr-1 inline" />{message}</p>}{saveError && <p role="alert" className="text-xs text-rose-300">{saveError}</p>}
      </div></Panel>
      <Panel title="Connection status" subtitle="Live responses from /health, /ready and /mlops/health"><div className="space-y-4 p-5">
        {(health.isError || ready.isError || mlops.isError) && <QueryError message="Could not reach one or more health endpoints." onRetry={() => { void health.refetch(); void ready.refetch(); void mlops.refetch(); }} />}
        <div className="flex items-center justify-between"><span className="text-xs text-slate-400">Health</span><StatusPill value={health.data?.status ?? (health.isLoading ? "Checking" : "Unavailable")} tone={health.data?.status === "ok" || health.data?.status === "healthy" ? "normal" : "neutral"} /></div>
        <div className="flex items-center justify-between"><span className="text-xs text-slate-400">Readiness</span><StatusPill value={ready.data?.status ?? (ready.isLoading ? "Checking" : "Unavailable")} tone={ready.data?.status === "ready" ? "normal" : "neutral"} /></div>
        <div className="flex items-center justify-between"><span className="text-xs text-slate-400">Provider</span><span className="text-xs text-slate-200">{health.data?.inference_provider ?? "Unknown"}</span></div>
        <div className="flex items-center justify-between"><span className="text-xs text-slate-400">API version</span><span className="text-xs text-slate-200">{health.data?.version ?? "--"}</span></div>
        <div className="flex items-center justify-between"><span className="text-xs text-slate-400">MLOps registry</span><span className="text-xs text-slate-200">{mlops.data ? `${mlops.data.registry_available ? "available" : "unavailable"} · ${mlops.data.registry_version_count} versions` : "Unknown"}</span></div>
        <div className="flex items-center justify-between"><span className="text-xs text-slate-400">MLflow tracking</span><span className="text-xs text-slate-200">{mlops.data ? `${mlops.data.tracking_enabled ? "enabled" : "disabled"} · ${mlops.data.tracking_backend}` : "Unknown"}</span></div>
        <a className="button-quiet" href="/api/v1/health" target="_blank" rel="noreferrer">Open health endpoint <ExternalLink size={13} /></a>
      </div></Panel>
    </div>
    <Panel className="mt-5" title="Configuration notes"><div className="p-5 text-sm leading-6 text-slate-400">VITE_API_BASE_URL sets a direct backend origin at build time; VITE_API_PROXY_TARGET configures the Vite development proxy. VITE_MAX_UPLOAD_MB and VITE_MAX_BATCH_FILES set client-side convenience limits and should match MAX_IMAGE_SIZE_MB and MAX_BATCH_SIZE on the backend. Backend validation is authoritative. Results marked SYNTHETIC are mock outputs, not real model predictions. The frontend does not define authentication or expose credentials.</div></Panel>
  </>;
}
