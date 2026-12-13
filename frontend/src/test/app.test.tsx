import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { App } from "../App";
import { useAnomalyMap, useBatchInspectionMutation, useHealth, useInspectionMutation, useInspectionReport, useInspections, useMetrics, useMLOpsHealth, useModel, useModels, useModelVersion, useModelVersions, useReady } from "../hooks/useApi";
import { validateImageFiles } from "../components/UploadDropzone";
import type { InspectionResponse } from "../types/api";

vi.mock("../hooks/useApi", () => ({
  useHealth: vi.fn(), useReady: vi.fn(), useMetrics: vi.fn(), useInspections: vi.fn(), useInspectionReport: vi.fn(), useAnomalyMap: vi.fn(),
  useModels: vi.fn(), useModel: vi.fn(), useModelVersion: vi.fn(), useModelVersions: vi.fn(), useMLOpsHealth: vi.fn(), useInspectionMutation: vi.fn(), useBatchInspectionMutation: vi.fn(),
}));

const inspection: InspectionResponse = {
  inspection_id: "synthetic-123", batch_id: null, timestamp: "2026-12-13T10:00:00Z", filename: "part.png", category: "bracket_black",
  model_name: "MockProvider", model_version: "1", inference_profile: "default", decision: "normal", anomaly_score: 0.12,
  score_semantics: "anomaly score; not a probability", threshold: 0.5, uncertainty: null, latency_ms: 8, image_url: null,
  anomaly_map_url: null, anomaly_map: null, defect_regions: null, checkpoint_sha256: null, calibration_sha256: null,
  synthetic: true, metadata: {}, status: "completed", error_code: null,
};
const anomalyMap = { width: 2, height: 2, values: [[0.1, 0.2], [0.3, 0.4]], metadata: {} };
const noError = { isLoading: false, isError: false, isFetching: false, isSuccess: true, refetch: vi.fn() };

function setupHooks() {
  vi.mocked(useHealth).mockReturnValue({ ...noError, data: { status: "ok", version: "1.0", database_status: "ok", inference_provider: "mock", timestamp: inspection.timestamp } } as never);
  vi.mocked(useReady).mockReturnValue({ ...noError, data: { status: "ready", checks: { database: "ok" }, timestamp: inspection.timestamp } } as never);
  vi.mocked(useMetrics).mockReturnValue({ ...noError, data: { total_requests: 12, total_predictions: 12, successful_predictions: 11, anomalies_detected: 3, anomaly_rate: 0.25, average_inference_time_ms: 8, errors: 1, inspections_total: 12, inspections_completed: 11, inspections_failed: 1, average_inspection_latency_ms: 8, active_provider: "mock", registered_models: 0, storage_status: "ok" } } as never);
  vi.mocked(useInspections).mockReturnValue({ ...noError, data: { items: [inspection], total: 1, offset: 0, limit: 20 } } as never);
  vi.mocked(useInspectionReport).mockReturnValue({ ...noError, data: { inspection, image_available: false, anomaly_map_available: true, notes: ["Synthetic provider output is not a model prediction."] } } as never);
  vi.mocked(useAnomalyMap).mockReturnValue({ ...noError, data: anomalyMap } as never);
  vi.mocked(useModels).mockReturnValue({ ...noError, data: { items: [{ model_id: "mock", name: "Mock", version: "1", provider: "mock", available: true, synthetic: true, metadata: { category: "bracket_black" } }], total: 1 } } as never);
  vi.mocked(useModel).mockReturnValue({ ...noError, data: { model_id: "mock", name: "Mock", version: "1", provider: "mock", available: true, synthetic: true, metadata: { source: "test fixture" } } } as never);
  vi.mocked(useModelVersions).mockReturnValue({ ...noError, data: { items: [], total: 0 } } as never);
  vi.mocked(useModelVersion).mockReturnValue({ ...noError, data: undefined } as never);
  vi.mocked(useMLOpsHealth).mockReturnValue({ ...noError, data: { status: "ok", tracking_backend: "local", tracking_enabled: true, tracking_store_available: true, registry_available: true, registry_version_count: 0 } } as never);
  vi.mocked(useInspectionMutation).mockReturnValue({ mutateAsync: vi.fn().mockResolvedValue(inspection), isPending: false, isError: false, reset: vi.fn() } as never);
  vi.mocked(useBatchInspectionMutation).mockReturnValue({ mutateAsync: vi.fn().mockResolvedValue({ batch_id: "batch-1", status: "partially_completed", total: 2, succeeded: 1, failed: 1, items: [{ filename: "part.png", inspection, error: null }, { filename: "bad.png", inspection: null, error: { code: "INVALID_IMAGE", message: "Invalid image" } }] }), isPending: false, isError: false, reset: vi.fn() } as never);
}

beforeEach(() => { window.history.pushState({}, "", "/"); setupHooks(); });
afterEach(() => { cleanup(); vi.clearAllMocks(); });

describe("IndustrialGuard inspection dashboard", () => {
  it("renders API inspection counters and labels mock outputs synthetic", () => {
    render(<App />);
    expect(screen.getByText("12")).toBeInTheDocument();
    expect(screen.getAllByText(/SYNTHETIC/).length).toBeGreaterThan(0);
    expect(screen.getByText("Inspection activity")).toBeInTheDocument();
  });

  it("navigates to the inspection workflow", async () => {
    const user = userEvent.setup(); render(<App />);
    await user.click(screen.getByRole("link", { name: "Inspection" }));
    expect(await screen.findByRole("heading", { name: "Inspect an image" })).toBeInTheDocument();
    expect(screen.getByLabelText("Inspection category")).toHaveValue("bracket_black");
  });

  it("uses server-side decision filters and page-local text search in history", async () => {
    const user = userEvent.setup(); render(<App />);
    await user.click(screen.getByRole("link", { name: "Results" }));
    expect(await screen.findByText("part.png")).toBeInTheDocument();
    await user.selectOptions(screen.getByLabelText("Filter decision"), "anomalous");
    expect(vi.mocked(useInspections)).toHaveBeenLastCalledWith(expect.objectContaining({ decision: "anomalous" }));
    await user.type(screen.getByRole("textbox", { name: "Search loaded inspections" }), "missing");
    expect(screen.getByText("No matching inspections")).toBeInTheDocument();
  });

  it("shows API loading and error states without fabricating metrics", () => {
    vi.mocked(useMetrics).mockReturnValue({ data: undefined, isLoading: true, isError: false } as never);
    render(<App />); expect(screen.getByRole("status")).toHaveTextContent("Connecting to the IndustrialGuard API");
    cleanup(); setupHooks();
    vi.mocked(useMetrics).mockReturnValue({ data: undefined, isLoading: false, isError: true, error: new Error("backend offline"), refetch: vi.fn() } as never);
    render(<App />); expect(screen.getByRole("alert")).toHaveTextContent("Some live service data could not be loaded");
    expect(screen.getAllByText("--").length).toBeGreaterThan(0);
  });

  it("uploads a synthetic image through the inspection workflow and marks its result", async () => {
    const user = userEvent.setup();
    const mutate = vi.fn().mockResolvedValue(inspection);
    vi.mocked(useInspectionMutation).mockReturnValue({ mutateAsync: mutate, isPending: false, isError: false, reset: vi.fn() } as never);
    render(<App />); await user.click(screen.getByRole("link", { name: "Inspection" }));
    await user.selectOptions(screen.getByLabelText("Available model"), "mock");
    await user.selectOptions(screen.getByLabelText("Active version"), "1");
    const file = new File([new Uint8Array([1, 2, 3])], "part.png", { type: "image/png" });
    await user.upload(screen.getByLabelText("Select image files"), file);
    await user.click(screen.getByRole("button", { name: "Analyze image" }));
    await waitFor(() => expect(mutate).toHaveBeenCalledWith(expect.objectContaining({ file, options: expect.objectContaining({ category: "bracket_black", modelName: "mock", modelVersion: "1" }) })));
    expect(await screen.findAllByText(/SYNTHETIC/)).not.toHaveLength(0);
  });

  it("rejects unsupported uploads and displays API upload errors", async () => {
    const user = userEvent.setup(); render(<App />); await user.click(screen.getByRole("link", { name: "Inspection" }));
    fireEvent.change(screen.getByLabelText("Select image files"), { target: { files: [new File(["text"], "notes.txt", { type: "text/plain" })] } });
    expect(await screen.findByRole("alert")).toHaveTextContent("Choose a supported image file");
    cleanup(); setupHooks();
    vi.mocked(useInspectionMutation).mockReturnValue({ mutateAsync: vi.fn().mockRejectedValue(new Error("API rejected image")), isPending: false, isError: false, reset: vi.fn() } as never);
    const retryUser = userEvent.setup(); render(<App />); await retryUser.click(screen.getByRole("link", { name: "Inspection" }));
    await retryUser.upload(screen.getByLabelText("Select image files"), new File(["data"], "part.png", { type: "image/png" }));
    await retryUser.click(screen.getByRole("button", { name: "Analyze image" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("API rejected image");
    expect(screen.queryByText("Anomaly score")).not.toBeInTheDocument();
  });

  it("preserves per-file batch errors and synthetic badges", async () => {
    const user = userEvent.setup();
    vi.mocked(useBatchInspectionMutation).mockReturnValue({ mutateAsync: vi.fn().mockResolvedValue({ batch_id: "batch-2", status: "partially_completed", total: 2, succeeded: 1, failed: 1, items: [{ filename: "part.png", inspection, error: null }, { filename: "bad.png", inspection: null, error: { code: "INVALID_IMAGE", message: "Invalid image" } }] }), isPending: false, isError: false, reset: vi.fn() } as never);
    render(<App />); await user.click(screen.getByRole("link", { name: "Batch inspection" }));
    await user.upload(screen.getByLabelText("Select image files"), [new File(["a"], "part.png", { type: "image/png" }), new File(["b"], "bad.jpg", { type: "image/jpeg" })]);
    await user.click(screen.getByRole("button", { name: "Analyze 2 images" }));
    expect(await screen.findByText("INVALID_IMAGE: Invalid image")).toBeInTheDocument();
    expect(screen.getAllByText(/SYNTHETIC/).length).toBeGreaterThan(0);
    expect(screen.getByRole("link", { name: "Open inspection" })).toHaveAttribute("href", "/results/synthetic-123");
  });

  it("loads report and anomaly-map artifact details without inventing a map", async () => {
    window.history.pushState({}, "", "/results/synthetic-123");
    render(<App />);
    expect(await screen.findByText("Artifact availability report")).toBeInTheDocument();
    expect(screen.getByText(/2 .* 2 returned map/)).toBeInTheDocument();
    expect(vi.mocked(useAnomalyMap)).toHaveBeenCalledWith("synthetic-123", true);
  });

  it("keeps uncertain outcomes distinct and handles absent map artifacts", async () => {
    const uncertain = { ...inspection, decision: "uncertain" as const, synthetic: false, anomaly_map_url: null };
    vi.mocked(useHealth).mockReturnValue({ ...noError, data: { status: "ok", version: "1.0", database_status: "ok", inference_provider: "padim", timestamp: inspection.timestamp } } as never);
    vi.mocked(useInspectionReport).mockReturnValue({ ...noError, data: { inspection: uncertain, image_available: false, anomaly_map_available: false, notes: [] } } as never);
    vi.mocked(useAnomalyMap).mockReturnValue({ ...noError, data: undefined } as never);
    window.history.pushState({}, "", "/results/uncertain-1"); render(<App />);
    expect(await screen.findAllByText("uncertain")).toHaveLength(2);
    expect(screen.getByText("No anomaly map returned")).toBeInTheDocument();
    expect(screen.queryByText(/SYNTHETIC/)).not.toBeInTheDocument();
  });

  it("shows model lifecycle versions and remains responsive", async () => {
    const user = userEvent.setup(); render(<App />);
    await user.click(screen.getByRole("link", { name: "Models" }));
    await user.click(await screen.findByRole("link", { name: "Model details" }));
    expect(await screen.findByRole("heading", { name: "Model details" })).toBeInTheDocument();
    expect(screen.getByText("test fixture")).toBeInTheDocument();
    expect(document.querySelector("aside.sidebar-shell")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Open navigation" })).toHaveClass("md:hidden");
  });

  it("validates the configured backend URL in settings", async () => {
    const user = userEvent.setup(); render(<App />); await user.click(screen.getByRole("link", { name: "Settings" }));
    await user.type(screen.getByLabelText("Backend base URL"), "not-a-url");
    await user.click(screen.getByRole("button", { name: "Save and reconnect" }));
    expect(screen.getByRole("alert")).toHaveTextContent("Enter a complete http:// or https:// backend URL");
  });
});

describe("upload validation utility", () => {
  it("accepts supported images and enforces the batch count", async () => {
    const files = [new File(["a"], "a.png", { type: "image/png" }), new File(["b"], "b.jpg", { type: "image/jpeg" })];
    const result = await validateImageFiles(files, { multiple: true, maxFiles: 1, maxSizeMb: 10 });
    expect(result.accepted).toHaveLength(1); expect(result.issues).toHaveLength(1);
  });
});
