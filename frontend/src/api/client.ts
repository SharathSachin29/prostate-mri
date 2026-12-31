import type {
  DatasetsResponse,
  ExperimentRecordSchema,
  HealthResponse,
  ImageMetadataResponse,
  MetricsOverviewResponse,
  ModelsResponse,
  SafetyEventRecord,
  SafetyThresholdsSchema,
  SegmentationRequest,
  SegmentationResponse,
  SliceResponse,
  SystemInfoResponse,
} from "../types/api";

const STORAGE_KEY = "safe_medsam_api_url";

export function getApiBaseUrl(): string {
  const stored = localStorage.getItem(STORAGE_KEY);
  if (stored && stored.trim()) {
    return stored.trim().replace(/\/+$/, "");
  }
  return (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");
}

export function setApiBaseUrl(url: string): void {
  localStorage.setItem(STORAGE_KEY, url.trim().replace(/\/+$/, ""));
}

async function requestJson<T>(
  path: string,
  init?: RequestInit & { timeoutMs?: number }
): Promise<T> {
  const controller = new AbortController();
  const timeoutMs = init?.timeoutMs ?? 12000;
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);

  // Chain external signal if passed
  if (init?.signal) {
    init.signal.addEventListener("abort", () => controller.abort());
  }

  try {
    const resp = await fetch(`${getApiBaseUrl()}${path}`, {
      ...init,
      signal: controller.signal,
    });
    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      try {
        const body = await resp.json();
        if (body?.detail) detail = String(body.detail);
      } catch {
        // ignore parse failure
      }
      throw new Error(detail);
    }
    return (await resp.json()) as T;
  } finally {
    window.clearTimeout(timer);
  }
}

export const apiClient = {
  getHealth: () => requestJson<HealthResponse>("/api/health", { timeoutMs: 4000 }),
  getSystem: () => requestJson<SystemInfoResponse>("/api/system"),
  getModels: () => requestJson<ModelsResponse>("/api/models"),
  getDatasets: () => requestJson<DatasetsResponse>("/api/datasets"),
  getImageMetadata: (imageId: string) =>
    requestJson<ImageMetadataResponse>(`/api/images/${encodeURIComponent(imageId)}/metadata`),
  getImageSlice: (imageId: string, phaseIdx = 0, sliceIdx = 0) =>
    requestJson<SliceResponse>(
      `/api/images/${encodeURIComponent(imageId)}/slice?phase_idx=${phaseIdx}&slice_idx=${sliceIdx}`
    ),
  uploadImage: async (file: File): Promise<ImageMetadataResponse> => {
    const formData = new FormData();
    formData.append("file", file);
    return requestJson<ImageMetadataResponse>("/api/images/upload", {
      method: "POST",
      body: formData,
      timeoutMs: 30000,
    });
  },
  runSegmentation: (payload: SegmentationRequest, signal?: AbortSignal) =>
    requestJson<SegmentationResponse>("/api/segment", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
      timeoutMs: 120000,
    }),
  getSafetyEvents: () => requestJson<SafetyEventRecord[]>("/api/safety/events"),
  getSafetyThresholds: () => requestJson<SafetyThresholdsSchema>("/api/safety/thresholds"),
  updateSafetyThresholds: (th: SafetyThresholdsSchema) =>
    requestJson<SafetyThresholdsSchema>("/api/safety/thresholds", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(th),
    }),
  getExperiments: () => requestJson<ExperimentRecordSchema[]>("/api/experiments"),
  getMetrics: () => requestJson<MetricsOverviewResponse>("/api/metrics"),
  getExportExperimentsUrl: () => `${getApiBaseUrl()}/api/export/experiments`,
};
