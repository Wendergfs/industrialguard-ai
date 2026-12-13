import { useMemo, useState } from "react";
import { Search } from "lucide-react";
import { InspectionTable } from "../components/InspectionTable";
import { EmptyState, LoadingState, PageHeader, Panel, QueryError } from "../components/ui";
import { useInspections, useModels } from "../hooks/useApi";
import { supportedCategories } from "../components/CategoryField";

const PAGE_SIZE = 20;
export function ResultsPage() {
  const [page, setPage] = useState(0);
  const [decision, setDecision] = useState("");
  const [search, setSearch] = useState("");
  const [model, setModel] = useState("");
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");
  const [status, setStatus] = useState("");
  const [category, setCategory] = useState("");
  const models = useModels();
  const query = useInspections({ offset: page * PAGE_SIZE, limit: PAGE_SIZE, category: category || undefined, decision: (decision || undefined) as "normal" | "anomalous" | "uncertain" | undefined, status: (status || undefined) as "completed" | "failed" | undefined, model_name: model || undefined, start_date: from ? new Date(from).toISOString() : undefined, end_date: to ? new Date(to + "T23:59:59").toISOString() : undefined, sort_by: "created_at", sort_order: "desc" });
  const visible = useMemo(() => (query.data?.items ?? []).filter((item) => !search || item.filename.toLowerCase().includes(search.toLowerCase()) || item.inspection_id.toLowerCase().includes(search.toLowerCase())), [query.data, search]);
  return <>
    <PageHeader eyebrow="Inspection records" title="Inspection results" description="Filters for decision, model and time range are sent to the Phase 13 API. Text search applies to the loaded page because the API has no text-search parameter." />
    <Panel className="mb-5"><div className="grid gap-3 p-4 sm:grid-cols-2 xl:grid-cols-7">
      <label className="relative"><Search className="absolute left-3 top-2.5 text-slate-500" size={15} /><input aria-label="Search loaded inspections" className="field pl-9" placeholder="Search filename or ID" value={search} onChange={(event) => setSearch(event.target.value)} /></label>
      <select aria-label="Filter decision" className="field" value={decision} onChange={(event) => { setDecision(event.target.value); setPage(0); }}><option value="">All decisions</option><option value="normal">Normal</option><option value="anomalous">Anomalous</option><option value="uncertain">Uncertain</option></select>
      <select aria-label="Filter category" className="field" value={category} onChange={(event) => { setCategory(event.target.value); setPage(0); }}><option value="">All categories</option>{supportedCategories(models.data?.items).map((value) => <option key={value} value={value}>{value}</option>)}</select>
      <select aria-label="Filter inspection status" className="field" value={status} onChange={(event) => { setStatus(event.target.value); setPage(0); }}><option value="">All statuses</option><option value="completed">Completed</option><option value="failed">Failed</option></select>
      <select aria-label="Filter model" className="field" value={model} onChange={(event) => { setModel(event.target.value); setPage(0); }}><option value="">All models</option>{(models.data?.items ?? []).map((entry) => <option key={entry.name} value={entry.name}>{entry.name}</option>)}</select>
      <input aria-label="Filter from date" type="date" className="field" value={from} onChange={(event) => { setFrom(event.target.value); setPage(0); }} />
      <input aria-label="Filter to date" type="date" className="field" value={to} onChange={(event) => { setTo(event.target.value); setPage(0); }} />
    </div></Panel>
    <Panel title="Inspection history" subtitle={query.data ? `Showing ${visible.length} records on this page · ${query.data.total} total matching API records` : "Paginated inspection API history"}>
      {query.isLoading ? <LoadingState /> : query.isError ? <div className="p-5"><QueryError message={query.error.message} onRetry={() => void query.refetch()} /></div> : visible.length ? <InspectionTable items={visible} /> : <EmptyState title="No matching inspections" description="Adjust the filters or submit an inspection." />}
      {query.data && <div className="flex items-center justify-between border-t border-line px-4 py-3"><span className="text-xs text-slate-500">Page {page + 1} | {query.data.total} matching records</span><div className="flex gap-2"><button className="button-secondary" disabled={page === 0 || query.isFetching} onClick={() => setPage((current) => current - 1)}>Previous</button><button className="button-secondary" disabled={(page + 1) * PAGE_SIZE >= query.data.total || query.isFetching} onClick={() => setPage((current) => current + 1)}>Next</button></div></div>}
    </Panel>
  </>;
}
