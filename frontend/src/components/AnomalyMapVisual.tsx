import { useEffect, useRef } from "react";
import { Activity } from "lucide-react";
import type { AnomalyMapResponse, DefectRegion } from "../types/api";

function heatColor(value: number, min: number, max: number) {
  const normalized = max === min ? 0.5 : Math.max(0, Math.min(1, (value - min) / (max - min)));
  const hue = 220 - normalized * 210;
  const lightness = 0.39 + normalized * 0.12;
  const chroma = (1 - Math.abs(2 * lightness - 1)) * 0.92;
  const sector = hue / 60;
  const secondary = chroma * (1 - Math.abs((sector % 2) - 1));
  const [red, green, blue] = sector < 1 ? [chroma, secondary, 0] : sector < 2 ? [secondary, chroma, 0] : sector < 3 ? [0, chroma, secondary] : sector < 4 ? [0, secondary, chroma] : sector < 5 ? [secondary, 0, chroma] : [chroma, 0, secondary];
  const offset = lightness - chroma / 2;
  return [red, green, blue].map((channel) => Math.round((channel + offset) * 255));
}

export function AnomalyMapVisual({
  anomalyMap,
  originalUrl,
  synthetic,
}: {
  anomalyMap: AnomalyMapResponse | null;
  originalUrl?: string | null;
  synthetic: boolean;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const rawRegions = anomalyMap?.metadata.regions;
  const regions = Array.isArray(rawRegions) ? rawRegions.filter(isDefectRegion) : [];
  const validShape = Boolean(
    anomalyMap && Number.isInteger(anomalyMap.width) && Number.isInteger(anomalyMap.height)
    && anomalyMap.width > 0 && anomalyMap.height > 0 && anomalyMap.width <= 1024 && anomalyMap.height <= 1024
    && anomalyMap.values.length === anomalyMap.height
    && anomalyMap.values.every((row) => row.length === anomalyMap.width && row.every(Number.isFinite)),
  );

  useEffect(() => {
    if (!anomalyMap || !validShape || !canvasRef.current) return;
    let min = Number.POSITIVE_INFINITY;
    let max = Number.NEGATIVE_INFINITY;
    for (const row of anomalyMap.values) for (const value of row) { min = Math.min(min, value); max = Math.max(max, value); }
    const canvas = canvasRef.current;
    canvas.width = anomalyMap.width;
    canvas.height = anomalyMap.height;
    const context = canvas.getContext("2d");
    if (!context) return;
    const pixels = context.createImageData(anomalyMap.width, anomalyMap.height);
    for (let y = 0; y < anomalyMap.height; y += 1) {
      for (let x = 0; x < anomalyMap.width; x += 1) {
        const index = (y * anomalyMap.width + x) * 4;
        const [red, green, blue] = heatColor(anomalyMap.values[y][x], min, max);
        pixels.data[index] = red; pixels.data[index + 1] = green; pixels.data[index + 2] = blue; pixels.data[index + 3] = 255;
      }
    }
    context.putImageData(pixels, 0, 0);
  }, [anomalyMap, validShape]);

  if (!anomalyMap) {
    return (
      <div className="flex min-h-48 flex-col items-center justify-center rounded-xl border border-dashed border-line bg-slate-950/30 p-6 text-center">
        <Activity size={22} className="text-slate-600" />
        <p className="mt-3 text-xs font-medium text-slate-400">No anomaly map returned</p>
        <p className="mt-1 max-w-xs text-[11px] leading-5 text-slate-600">The API response contains no heatmap for this inspection. No visualization has been generated.</p>
      </div>
    );
  }
  if (!validShape) return <div role="alert" className="m-4 rounded-lg border border-alert/20 bg-alert/5 p-3 text-xs text-rose-200">The API returned an invalid or oversized anomaly map; it was not rendered.</div>;

  return (
    <div>
      {synthetic && <p className="mb-3 text-[11px] font-medium text-amber-200">Synthetic provider heatmap · not a real defect localization</p>}
      <div className={"relative mx-auto aspect-square max-h-[420px] overflow-hidden rounded-xl border border-line bg-slate-950 " + (originalUrl ? "max-w-[420px]" : "max-w-[520px]")}>
        {originalUrl && <img src={originalUrl} alt="Original uploaded inspection" className="absolute inset-0 size-full object-fill" />}
        <canvas
          ref={canvasRef}
          aria-label="Anomaly heatmap returned by the API"
          role="img"
          className="absolute inset-0 size-full"
          style={{ opacity: originalUrl ? 0.58 : 1 }}
        />
        {regions.map((region, index) => <div key={`${region.x}-${region.y}-${index}`} className="pointer-events-none absolute border-2 border-rose-400 shadow-[0_0_8px_rgba(251,113,133,.65)]" style={{ left: `${region.x / anomalyMap.width * 100}%`, top: `${region.y / anomalyMap.height * 100}%`, width: `${region.width / anomalyMap.width * 100}%`, height: `${region.height / anomalyMap.height * 100}%` }} title={`Region ${index + 1}: score ${region.region_score.toFixed(2)}`} />)}
      </div>
      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-[10px] text-slate-500">
        <span>{anomalyMap.width} × {anomalyMap.height} returned map</span>
        <span>{String(anomalyMap.metadata.kind ?? "API anomaly map")}</span>
      </div>
      {regions.length > 0 && <p className="mt-2 text-[10px] text-slate-400">Bounding boxes use the returned map's top-left-origin model-input coordinates. Region scores are anomaly scores, not probabilities.</p>}
      <div className="mt-2 h-1.5 rounded-full bg-gradient-to-r from-blue-500 via-yellow-400 to-rose-500" />
      <div className="mt-1 flex justify-between text-[9px] text-slate-600"><span>Lower response</span><span>Higher response</span></div>
    </div>
  );
}

function isDefectRegion(value: unknown): value is DefectRegion {
  if (!value || typeof value !== "object") return false;
  const candidate = value as Record<string, unknown>;
  return ["x", "y", "width", "height", "area", "region_score"].every((key) => typeof candidate[key] === "number" && Number.isFinite(candidate[key]));
}
