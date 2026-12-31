import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { apiClient } from "../api/client";
import type {
  ActivityLogEntry,
  DatasetsResponse,
  ExperimentRecordSchema,
  HealthResponse,
  ImageMetadataResponse,
  MetricsOverviewResponse,
  ModelsResponse,
  SafetyEventRecord,
  SafetyThresholdsSchema,
  SegmentationResponse,
  SystemInfoResponse,
} from "../types/api";

export type BoundingBox = [number, number, number, number];

export type CardiacClass = "PROSTATE" | "LV" | "MYO" | "RV" | "CUSTOM";

interface AppContextValue {
  theme: "dark" | "light";
  toggleTheme: () => void;
  backendOnline: boolean;
  loadingStatus: boolean;
  health: HealthResponse | null;
  systemInfo: SystemInfoResponse | null;
  modelsData: ModelsResponse | null;
  datasetsData: DatasetsResponse | null;
  metricsData: MetricsOverviewResponse | null;
  safetyEvents: SafetyEventRecord[];
  safetyThresholds: SafetyThresholdsSchema;
  setSafetyThresholds: (th: SafetyThresholdsSchema) => Promise<void>;
  experiments: ExperimentRecordSchema[];
  activeImageMeta: ImageMetadataResponse;
  setActiveImageMeta: (meta: ImageMetadataResponse) => void;
  activeSliceSrc: string;
  setActiveSliceSrc: (src: string) => void;
  activePhase: number;
  setActivePhase: (p: number) => void;
  activeSlice: number;
  setActiveSlice: (s: number) => void;
  activeBox: BoundingBox | null;
  setActiveBox: (b: BoundingBox | null) => void;
  activeClass: CardiacClass;
  setActiveClass: (c: CardiacClass) => void;
  lastSegResult: SegmentationResponse | null;
  setLastSegResult: (res: SegmentationResponse | null) => void;
  demoMode: boolean;
  setDemoMode: (v: boolean) => void;
  activityLog: ActivityLogEntry[];
  addLog: (level: ActivityLogEntry["level"], message: string) => void;
  refreshAll: () => Promise<void>;
}

const DEFAULT_DEMO_META: ImageMetadataResponse = {
  image_id: "demo",
  filename: "img_demo.png",
  width: 512,
  height: 512,
  num_slices: 1,
  num_phases: 1,
  is_nifti: false,
  is_demo: true,
  voxel_spacing: null,
  orientation: null,
  default_box: [95, 255, 190, 350],
  note: "MedSAM CT liver demo image — not a cardiac MRI scan.",
};

const DEFAULT_THRESHOLDS: SafetyThresholdsSchema = {
  min_fg_ratio: 1e-4,
  max_fg_ratio: 0.85,
  max_relative_fg_change: 0.6,
  min_pre_post_dice: 0.5,
  max_prompt_consistency_l2: 0.15,
  max_adapter_drift: 5.0,
  min_post_entropy: 0.0,
  max_post_entropy: 0.65,
};

const AppContext = createContext<AppContextValue | undefined>(undefined);

export const AppProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [backendOnline, setBackendOnline] = useState(false);
  const [loadingStatus, setLoadingStatus] = useState(true);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [systemInfo, setSystemInfo] = useState<SystemInfoResponse | null>(null);
  const [modelsData, setModelsData] = useState<ModelsResponse | null>(null);
  const [datasetsData, setDatasetsData] = useState<DatasetsResponse | null>(null);
  const [metricsData, setMetricsData] = useState<MetricsOverviewResponse | null>(null);
  const [safetyEvents, setSafetyEvents] = useState<SafetyEventRecord[]>([]);
  const [safetyThresholds, setSafetyThresholdsState] =
    useState<SafetyThresholdsSchema>(DEFAULT_THRESHOLDS);
  const [experiments, setExperiments] = useState<ExperimentRecordSchema[]>([]);

  const [activeImageMeta, setActiveImageMeta] =
    useState<ImageMetadataResponse>(DEFAULT_DEMO_META);
  const [activeSliceSrc, setActiveSliceSrc] = useState<string>("/img_demo.png");
  const [activePhase, setActivePhase] = useState(0);
  const [activeSlice, setActiveSlice] = useState(0);
  const [activeBox, setActiveBox] = useState<BoundingBox | null>([95, 255, 190, 350]);
  const [activeClass, setActiveClass] = useState<CardiacClass>("PROSTATE");
  const [lastSegResult, setLastSegResult] = useState<SegmentationResponse | null>(null);
  const [demoMode, setDemoMode] = useState(true);
  const [activityLog, setActivityLog] = useState<ActivityLogEntry[]>([]);

  const addLog = useCallback((level: ActivityLogEntry["level"], message: string) => {
    setActivityLog((prev) => [
      {
        id: `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
        timestamp: new Date().toLocaleTimeString(),
        level,
        message,
      },
      ...prev.slice(0, 49),
    ]);
  }, []);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === "dark") {
      root.classList.add("dark");
    } else {
      root.classList.remove("dark");
    }
  }, [theme]);

  const toggleTheme = useCallback(() => {
    setTheme((prev) => (prev === "dark" ? "light" : "dark"));
  }, []);

  const refreshAll = useCallback(async () => {
    setLoadingStatus(true);
    try {
      const h = await apiClient.getHealth();
      setHealth(h);
      setBackendOnline(true);

      const [sys, mods, ds, met, sev, th, exps] = await Promise.all([
        apiClient.getSystem(),
        apiClient.getModels(),
        apiClient.getDatasets(),
        apiClient.getMetrics(),
        apiClient.getSafetyEvents(),
        apiClient.getSafetyThresholds(),
        apiClient.getExperiments(),
      ]);
      setSystemInfo(sys);
      setModelsData(mods);
      setDatasetsData(ds);
      setMetricsData(met);
      setSafetyEvents(sev);
      setSafetyThresholdsState(th);
      setExperiments(exps);

      // Keep demonstration mode enabled automatically until trained adapter & real dataset exist
      setDemoMode(!h.trained_adapter_available);

      // Load demo slice from backend if still on demo
      if (activeImageMeta.image_id === "demo") {
        try {
          const sl = await apiClient.getImageSlice("demo", 0, 0);
          setActiveSliceSrc(`data:image/png;base64,${sl.image_base64_png}`);
        } catch {
          setActiveSliceSrc("/img_demo.png");
        }
      }
      addLog("success", "Synchronized system, model, dataset, and safety status with FastAPI backend.");
    } catch {
      setBackendOnline(false);
      setDemoMode(true);
      setActiveSliceSrc("/img_demo.png");
      addLog(
        "warn",
        "Backend API unreachable on configured localhost URL. Running in offline Demonstration Mode."
      );
    } finally {
      setLoadingStatus(false);
    }
  }, [activeImageMeta.image_id, addLog]);

  useEffect(() => {
    void refreshAll();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const setSafetyThresholds = useCallback(
    async (th: SafetyThresholdsSchema) => {
      setSafetyThresholdsState(th);
      if (backendOnline) {
        const updated = await apiClient.updateSafetyThresholds(th);
        setSafetyThresholdsState(updated);
        addLog("info", "Updated backend safety gate thresholds.");
      }
    },
    [backendOnline, addLog]
  );

  return (
    <AppContext.Provider
      value={{
        theme,
        toggleTheme,
        backendOnline,
        loadingStatus,
        health,
        systemInfo,
        modelsData,
        datasetsData,
        metricsData,
        safetyEvents,
        safetyThresholds,
        setSafetyThresholds,
        experiments,
        activeImageMeta,
        setActiveImageMeta,
        activeSliceSrc,
        setActiveSliceSrc,
        activePhase,
        setActivePhase,
        activeSlice,
        setActiveSlice,
        activeBox,
        setActiveBox,
        activeClass,
        setActiveClass,
        lastSegResult,
        setLastSegResult,
        demoMode,
        setDemoMode,
        activityLog,
        addLog,
        refreshAll,
      }}
    >
      {children}
    </AppContext.Provider>
  );
};

export function useApp(): AppContextValue {
  const ctx = useContext(AppContext);
  if (!ctx) {
    throw new Error("useApp must be used inside AppProvider");
  }
  return ctx;
}
