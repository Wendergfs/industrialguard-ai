import axios, { AxiosError, type AxiosProgressEvent } from "axios";
import type {
  APIErrorResponse,
  AnomalyMapResponse,
  BatchInspectionResponse,
  HealthResponse,
  InspectionListResponse,
  InspectionReport,
  InspectionResponse,
  MetricsResponse,
  MLOpsHealthResponse,
  ModelListResponse,
  ModelResponse,
  ModelVersionListResponse,
  ModelVersionResponse,
  ReadyResponse,
} from "../types/api";

const API_PREFIX = "/api/v1";
const API_BASE_STORAGE_KEY = "industrialguard.apiBaseUrl";

export function getApiBaseUrl(): string {
  if (typeof window !== "undefined") {
    const saved = window.localStorage.getItem(API_BASE_STORAGE_KEY);
    if (saved !== null) return saved.replace(/\/+$/, "");
  }
  return (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/+$/, "") ?? "";
}

export function saveApiBaseUrl(value: string): void {
  const normalized = value.trim().replace(/\/+$/, "");
  if (normalized && !/^https?:\/\//i.test(normalized)) {
    throw new Error("Enter a complete http:// or https:// backend URL.");
  }
  window.localStorage.setItem(API_BASE_STORAGE_KEY, normalized);
}

export function apiAssetUrl(path: string | null | undefined): string | null {
  if (!path) return null;
  if (/^https?:\/\//i.test(path)) return path;
  const base = getApiBaseUrl();
  return base ? new URL(path, base).toString() : path;
}

export const apiClient = axios.create({ timeout: 60_000 });

apiClient.interceptors.request.use((config) => {
  config.baseURL = getApiBaseUrl() + API_PREFIX;
  return config;
});

export class ApiClientError extends Error {
  readonly status?: number;
  readonly code?: string;
  readonly requestId?: string | null;
  readonly resourceId?: string | null;

  constructor(message: string, options: { status?: number; code?: string; requestId?: string | null; resourceId?: string | null } = {}) {
    super(message);
    this.name = "ApiClientError";
    this.status = options.status;
    this.code = options.code;
    this.requestId = options.requestId;
    this.resourceId = options.resourceId;
  }
}

apiClient.interceptors.response.use(
  (response) => response,
  (error: AxiosError<APIErrorResponse>) => {
    const body = error.response?.data;
    const detail = typeof body?.detail === "string" ? body.detail : undefined;
    return Promise.reject(
      new ApiClientError(
        body?.message ?? detail ?? (error.code === "ERR_NETWORK" ? "The API could not be reached." : error.message),
        {
          status: error.response?.status,
          code: body?.error,
          requestId: body?.request_id,
          resourceId: body?.inspection_id,
        },
      ),
    );
  },
);

export interface InspectionParams {
  offset?: number;
  limit?: number;
  category?: string;
  decision?: "normal" | "anomalous" | "uncertain";
  model_name?: string;
  batch_id?: string;
  status?: "completed" | "failed";
  start_date?: string;
  end_date?: string;
  sort_by?: "created_at" | "anomaly_score" | "latency_ms";
  sort_order?: "asc" | "desc";
}

export interface InspectionOptions {
  category: string;
  modelName?: string;
  modelVersion?: string;
  inferenceProfile?: string;
  onUploadProgress?: (event: AxiosProgressEvent) => void;
}

function requestSignal(signal?: AbortSignal) { return signal ? { signal } : {}; }

function appendOptions(form: FormData, options: InspectionOptions): void {
  form.append("category", options.category);
  if (options.modelName) form.append("model_name", options.modelName);
  if (options.modelVersion) form.append("model_version", options.modelVersion);
  if (options.inferenceProfile) form.append("inference_profile", options.inferenceProfile);
}

export const api = {
  health: async (signal?: AbortSignal) => (await apiClient.get<HealthResponse>("/health", requestSignal(signal))).data,
  ready: async (signal?: AbortSignal) => (await apiClient.get<ReadyResponse>("/ready", requestSignal(signal))).data,
  mlopsHealth: async (signal?: AbortSignal) => (await apiClient.get<MLOpsHealthResponse>("/mlops/health", requestSignal(signal))).data,
  inspect: async (file: File, options: InspectionOptions) => {
    const form = new FormData();
    form.append("file", file);
    appendOptions(form, options);
    return (await apiClient.post<InspectionResponse>("/inspections", form, { onUploadProgress: options.onUploadProgress })).data;
  },
  inspectBatch: async (files: File[], options: InspectionOptions) => {
    const form = new FormData();
    files.forEach((file) => form.append("files", file));
    appendOptions(form, options);
    return (await apiClient.post<BatchInspectionResponse>("/inspections/batch", form, { onUploadProgress: options.onUploadProgress })).data;
  },
  inspections: async (params: InspectionParams = {}, signal?: AbortSignal) =>
    (await apiClient.get<InspectionListResponse>("/inspections", { params, ...requestSignal(signal) })).data,
  inspection: async (id: string, signal?: AbortSignal) =>
    (await apiClient.get<InspectionResponse>("/inspections/" + encodeURIComponent(id), requestSignal(signal))).data,
  inspectionReport: async (id: string, signal?: AbortSignal) =>
    (await apiClient.get<InspectionReport>(`/inspections/${encodeURIComponent(id)}/report`, requestSignal(signal))).data,
  anomalyMap: async (id: string, signal?: AbortSignal) =>
    (await apiClient.get<AnomalyMapResponse>(`/inspections/${encodeURIComponent(id)}/anomaly-map`, requestSignal(signal))).data,
  inspectionImageUrl: (path: string | null | undefined) => apiAssetUrl(path),
  models: async (signal?: AbortSignal) => (await apiClient.get<ModelListResponse>("/models", requestSignal(signal))).data,
  model: async (id: string, signal?: AbortSignal) =>
    (await apiClient.get<ModelResponse>("/models/" + encodeURIComponent(id), requestSignal(signal))).data,
  modelVersions: async (name: string, signal?: AbortSignal) =>
    (await apiClient.get<ModelVersionListResponse>(`/models/${encodeURIComponent(name)}/versions`, requestSignal(signal))).data,
  modelVersion: async (name: string, version: string, signal?: AbortSignal) =>
    (await apiClient.get<ModelVersionResponse>(`/models/${encodeURIComponent(name)}/versions/${encodeURIComponent(version)}`, requestSignal(signal))).data,
  metrics: async (signal?: AbortSignal) => (await apiClient.get<MetricsResponse>("/metrics", requestSignal(signal))).data,
};
