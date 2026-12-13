import type { ModelResponse } from "../types/api";

export function supportedCategories(models: ModelResponse[] | undefined): string[] {
  return Array.from(new Set((models ?? []).map((model) => model.metadata.category).filter((value): value is string => typeof value === "string" && value.trim().length > 0))).sort();
}

export function CategoryField({ value, onChange, models, id = "inspection-category" }: { value: string; onChange: (value: string) => void; models: ModelResponse[] | undefined; id?: string }) {
  const categories = supportedCategories(models);
  return <label className="mb-4 block text-xs text-slate-400" htmlFor={id}>Category
    {categories.length ? <select id={id} aria-label="Inspection category" className="field mt-2" value={value} onChange={(event) => onChange(event.target.value)}><option value="">Choose a category</option>{categories.map((category) => <option key={category} value={category}>{category.replaceAll("_", " ")}</option>)}</select> : <input id={id} aria-label="Inspection category" className="field mt-2" value={value} onChange={(event) => onChange(event.target.value)} placeholder="Enter a category supported by the backend" />}
    <span className="mt-1 block text-[10px] text-slate-600">Category values are supplied by available model metadata when provided. The API validates the selected category.</span>
  </label>;
}
