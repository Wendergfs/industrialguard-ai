import { useMutation, useQuery } from "@tanstack/react-query";
import { api, type InspectionParams, type InspectionOptions } from "../services/api";

export const queryKeys = {
  health: ["health"] as const,
  ready: ["ready"] as const,
  mlopsHealth: ["mlops-health"] as const,
  metrics: ["metrics"] as const,
  models: ["models"] as const,
  model: (id: string) => ["model", id] as const,
  modelVersions: (name: string) => ["model-versions", name] as const,
  modelVersion: (name: string, version: string) => ["model-version", name, version] as const,
  inspections: (params: InspectionParams) => ["inspections", params] as const,
  inspection: (id: string) => ["inspection", id] as const,
  inspectionReport: (id: string) => ["inspection-report", id] as const,
  anomalyMap: (id: string) => ["anomaly-map", id] as const,
};

export function useHealth() {
  return useQuery({ queryKey: queryKeys.health, queryFn: ({ signal }) => api.health(signal), refetchInterval: 30_000, retry: 1 });
}
export function useReady() {
  return useQuery({ queryKey: queryKeys.ready, queryFn: ({ signal }) => api.ready(signal), refetchInterval: 30_000, retry: 1 });
}
export function useMLOpsHealth() {
  return useQuery({ queryKey: queryKeys.mlopsHealth, queryFn: ({ signal }) => api.mlopsHealth(signal), retry: 1 });
}
export function useMetrics() {
  return useQuery({ queryKey: queryKeys.metrics, queryFn: ({ signal }) => api.metrics(signal), refetchInterval: 30_000, retry: 1 });
}
export function useModels() {
  return useQuery({ queryKey: queryKeys.models, queryFn: ({ signal }) => api.models(signal), staleTime: 60_000, retry: 1 });
}
export function useModel(id: string) {
  return useQuery({ queryKey: queryKeys.model(id), queryFn: ({ signal }) => api.model(id, signal), enabled: Boolean(id), retry: 1 });
}
export function useModelVersions(name: string) {
  return useQuery({ queryKey: queryKeys.modelVersions(name), queryFn: ({ signal }) => api.modelVersions(name, signal), enabled: Boolean(name), retry: 1 });
}
export function useModelVersion(name: string, version: string) {
  return useQuery({ queryKey: queryKeys.modelVersion(name, version), queryFn: ({ signal }) => api.modelVersion(name, version, signal), enabled: Boolean(name && version), retry: 1 });
}
export function useInspections(params: InspectionParams = {}) {
  return useQuery({ queryKey: queryKeys.inspections(params), queryFn: ({ signal }) => api.inspections(params, signal), retry: 1 });
}
export function useInspection(id: string) {
  return useQuery({ queryKey: queryKeys.inspection(id), queryFn: ({ signal }) => api.inspection(id, signal), enabled: Boolean(id), retry: 1 });
}
export function useInspectionReport(id: string) {
  return useQuery({ queryKey: queryKeys.inspectionReport(id), queryFn: ({ signal }) => api.inspectionReport(id, signal), enabled: Boolean(id), retry: 1 });
}
export function useAnomalyMap(id: string, enabled = true) {
  return useQuery({ queryKey: queryKeys.anomalyMap(id), queryFn: ({ signal }) => api.anomalyMap(id, signal), enabled: Boolean(id) && enabled, retry: 1 });
}
export function useInspectionMutation() {
  return useMutation({ mutationFn: ({ file, options }: { file: File; options: InspectionOptions }) => api.inspect(file, options) });
}
export function useBatchInspectionMutation() {
  return useMutation({ mutationFn: ({ files, options }: { files: File[]; options: InspectionOptions }) => api.inspectBatch(files, options) });
}
