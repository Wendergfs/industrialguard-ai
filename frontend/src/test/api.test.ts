import { afterEach, describe, expect, it, vi } from "vitest";
import { api, apiAssetUrl, apiClient, ApiClientError, saveApiBaseUrl } from "../services/api";
import { publicMetadataEntries } from "../utils/publicMetadata";
import { positiveIntegerSetting } from "../utils/config";

afterEach(() => { vi.restoreAllMocks(); window.localStorage.clear(); });

describe("Phase 13 API client", () => {
  it("uses the inspections collection and real server filter names", async () => {
    const get = vi.spyOn(apiClient, "get").mockResolvedValue({ data: { items: [], total: 0, offset: 0, limit: 20 } });
    await api.inspections({ offset: 20, limit: 20, decision: "anomalous", status: "completed", sort_by: "latency_ms", sort_order: "desc" });
    expect(get).toHaveBeenCalledWith("/inspections", { params: { offset: 20, limit: 20, decision: "anomalous", status: "completed", sort_by: "latency_ms", sort_order: "desc" } });
  });

  it("posts single and batch multipart fields accepted by the backend", async () => {
    const post = vi.spyOn(apiClient, "post").mockResolvedValue({ data: { inspection_id: "i1" } });
    const image = new File(["synthetic"], "part.png", { type: "image/png" });
    await api.inspect(image, { category: "bracket_black", modelName: "padim", modelVersion: "v1", inferenceProfile: "default" });
    const singleForm = post.mock.calls[0][1] as FormData;
    expect(post.mock.calls[0][0]).toBe("/inspections");
    expect(singleForm.get("file")).toBe(image);
    expect(singleForm.get("category")).toBe("bracket_black");
    expect(singleForm.get("model_name")).toBe("padim");
    expect(singleForm.get("model_version")).toBe("v1");
    expect(singleForm.get("inference_profile")).toBe("default");

    const second = new File(["synthetic-2"], "part2.png", { type: "image/png" });
    await api.inspectBatch([image, second], { category: "bracket_black" });
    const batchForm = post.mock.calls[1][1] as FormData;
    expect(post.mock.calls[1][0]).toBe("/inspections/batch");
    expect(batchForm.getAll("files")).toEqual([image, second]);
    expect(batchForm.get("category")).toBe("bracket_black");
  });

  it("uses report, map, model-version and health routes", async () => {
    const get = vi.spyOn(apiClient, "get").mockResolvedValue({ data: {} });
    await api.inspectionReport("inspection/1");
    await api.anomalyMap("inspection/1");
    await api.modelVersions("padim");
    await api.modelVersion("padim", "v1");
    await api.mlopsHealth();
    expect(get.mock.calls.map(([path]) => path)).toEqual([
      "/inspections/inspection%2F1/report", "/inspections/inspection%2F1/anomaly-map",
      "/models/padim/versions", "/models/padim/versions/v1", "/mlops/health",
    ]);
  });

  it("builds artifact URLs and validates the browser-configured backend origin", () => {
    expect(apiAssetUrl("/api/v1/inspections/i1/image")).toBe("/api/v1/inspections/i1/image");
    saveApiBaseUrl("https://api.example.test/");
    expect(apiAssetUrl("/api/v1/inspections/i1/image")).toBe("https://api.example.test/api/v1/inspections/i1/image");
    expect(() => saveApiBaseUrl("not-a-url")).toThrow("complete http:// or https://");
  });

  it("omits filesystem paths and credential-like values from displayed metadata", () => {
    expect(publicMetadataEntries({ architecture: "PaDiM", category: "bracket_black", checkpoint_path: "D:\\private\\model.pt", token: "sensitive", output: "/srv/private" })).toEqual([["architecture", "PaDiM"], ["category", "bracket_black"]]);
  });

  it("uses a safe positive client-limit fallback for malformed Vite settings", () => {
    expect(positiveIntegerSetting("12", 10)).toBe(12);
    expect(positiveIntegerSetting("0", 10)).toBe(10);
    expect(positiveIntegerSetting("NaN", 10)).toBe(10);
  });

  it("normalizes backend errors and unavailable API transport", async () => {
    const previousAdapter = apiClient.defaults.adapter;
    try {
      apiClient.defaults.adapter = async (config) => Promise.reject(Object.assign(new Error("Unauthorized"), {
        isAxiosError: true,
        config,
        response: { status: 401, data: { error: "unauthorized", message: "Authentication required", request_id: "req-1", inspection_id: null }, statusText: "Unauthorized", headers: {}, config },
      }));
      await expect(api.health()).rejects.toBeInstanceOf(ApiClientError);
      await expect(api.health()).rejects.toMatchObject({ status: 401, code: "unauthorized", requestId: "req-1", message: "Authentication required" });
      apiClient.defaults.adapter = async (config) => Promise.reject(Object.assign(new Error("offline"), { isAxiosError: true, config, code: "ERR_NETWORK" }));
      await expect(api.ready()).rejects.toMatchObject({ name: "ApiClientError", message: "The API could not be reached." });
    } finally {
      apiClient.defaults.adapter = previousAdapter;
    }
  });
});
