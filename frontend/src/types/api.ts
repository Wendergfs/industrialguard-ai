export interface HealthResponse {
  status: string;
  version: string;
  database_status: string;
  inference_provider: string;
  timestamp: string;
}

export interface ReadyResponse {
  status: string;
  checks: Record<string, string>;
  timestamp: string;
}

export interface DefectRegion {
  x: number;
  y: number;
  width: number;
  height: number;
  area: number;
  region_score: number;
}

export interface AnomalyMapSummary {
  width?: number;
  height?: number;
  metadata?: Record<string, unknown>;
}

export interface AnomalyMapResponse {
  width: number;
  height: number;
  values: number[][];
  metadata: Record<string, unknown>;
}

export interface InspectionResponse {
  inspection_id: string;
  batch_id: string | null;
  timestamp: string;
  filename: string;
  category: string;
  model_name: string;
  model_version: string;
  inference_profile: string;
  decision: "normal" | "anomalous" | "uncertain" | null;
  anomaly_score: number | null;
  score_semantics: string;
  threshold: number | null;
  uncertainty: Record<string, unknown> | null;
  latency_ms: number | null;
  image_url: string | null;
  anomaly_map_url: string | null;
  anomaly_map: AnomalyMapSummary | null;
  defect_regions: DefectRegion[] | null;
  checkpoint_sha256: string[] | null;
  calibration_sha256: string | null;
  synthetic: boolean;
  metadata: Record<string, unknown>;
  status: string;
  error_code: string | null;
}

export interface InspectionListResponse {
  items: InspectionResponse[];
  total: number;
  offset: number;
  limit: number;
}

export interface BatchInspectionItem {
  filename: string;
  inspection: InspectionResponse | null;
  error: { code: string; message: string; inspection_id?: string } | null;
}

export interface BatchInspectionResponse {
  batch_id: string;
  status: "completed" | "partially_completed" | "failed";
  total: number;
  succeeded: number;
  failed: number;
  items: BatchInspectionItem[];
}

export interface InspectionReport {
  inspection: InspectionResponse;
  image_available: boolean;
  anomaly_map_available: boolean;
  notes: string[];
}

export interface MetricsResponse {
  total_requests: number;
  total_predictions: number;
  successful_predictions: number;
  anomalies_detected: number;
  anomaly_rate: number;
  average_inference_time_ms: number | null;
  errors: number;
  inspections_total: number;
  inspections_completed: number;
  inspections_failed: number;
  average_inspection_latency_ms: number | null;
  active_provider: string;
  registered_models: number;
  storage_status: string;
}

export interface ModelResponse {
  model_id: string;
  name: string;
  version: string;
  provider: string;
  available: boolean;
  synthetic: boolean;
  metadata: Record<string, string | number>;
}

export interface ModelListResponse {
  items: ModelResponse[];
  total: number;
}

export interface ModelVersionResponse {
  model_name: string;
  version: string;
  category: string;
  profile: string;
  device: string;
  lifecycle_status: string;
  checkpoint_sha256: string[];
  calibration_sha256: string;
  configuration_fingerprint: string;
  source_execution_run_id: string;
  source_mlflow_run_id: string | null;
  evaluation_designation: string;
}

export interface ModelVersionListResponse {
  items: ModelVersionResponse[];
  total: number;
}

export interface MLOpsHealthResponse {
  status: string;
  tracking_backend: string;
  tracking_enabled: boolean;
  tracking_store_available: boolean;
  registry_available: boolean;
  registry_version_count: number;
}

export interface APIErrorResponse {
  error?: string;
  message?: string;
  request_id?: string | null;
  inspection_id?: string | null;
  detail?: unknown;
}
