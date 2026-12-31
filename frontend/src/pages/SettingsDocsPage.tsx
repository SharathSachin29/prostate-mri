import React, { useState } from "react";
import { BookOpen, CheckCircle2, Server, Settings } from "lucide-react";
import { getApiBaseUrl, setApiBaseUrl } from "../api/client";
import { useApp } from "../context/AppContext";
import { StatusBadge } from "../components/StatusBadge";

export const SettingsDocsPage: React.FC = () => {
  const {
    theme,
    toggleTheme,
    backendOnline,
    systemInfo,
    modelsData,
    datasetsData,
    refreshAll,
  } = useApp();

  const [apiUrl, setApiUrlState] = useState(getApiBaseUrl());
  const [savedNote, setSavedNote] = useState<string | null>(null);

  const handleApplyUrl = async (e: React.FormEvent) => {
    e.preventDefault();
    setApiBaseUrl(apiUrl);
    setSavedNote("Saved backend URL. Testing connection...");
    await refreshAll();
    setSavedNote("Connection check completed.");
  };

  const mnmsDir =
    datasetsData?.datasets.find((d) => d.id === "mnms")?.local_dir ||
    "Configured via SAFE_MEDSAM_RAW_DIR / configs/paths.py";

  return (
    <div className="space-y-6 max-w-6xl mx-auto text-xs">
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {/* Configuration */}
        <div className="p-5 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] space-y-4">
          <div className="flex items-center gap-2 text-sm font-semibold">
            <Settings className="w-4 h-4 text-cyan-400" />
            Workstation & Backend Configuration
          </div>
          <form onSubmit={(e) => void handleApplyUrl(e)} className="space-y-2">
            <label className="block text-slate-500">FastAPI Backend URL</label>
            <div className="flex gap-2">
              <input
                type="url"
                value={apiUrl}
                onChange={(e) => setApiUrlState(e.target.value)}
                className="flex-1 px-2.5 py-1.5 rounded border border-slate-300 dark:border-[#223049] bg-slate-50 dark:bg-[#151f30] font-mono"
              />
              <button
                type="submit"
                className="px-3 py-1.5 rounded bg-cyan-600 text-white font-semibold hover:bg-cyan-500"
              >
                Save & Reconnect
              </button>
            </div>
            {savedNote && <div className="text-emerald-400">{savedNote}</div>}
          </form>

          <div className="space-y-2 pt-2 border-t border-slate-200 dark:border-[#223049]">
            <div className="flex justify-between items-center">
              <span className="text-slate-500">Theme Preference</span>
              <button
                type="button"
                onClick={toggleTheme}
                className="px-3 py-1.5 rounded border border-slate-300 dark:border-[#223049] font-medium"
              >
                Current: {theme === "dark" ? "Dark Medical Slate" : "Light Mode"} (Switch)
              </button>
            </div>
            <div className="flex justify-between items-center">
              <span className="text-slate-500">API Connectivity</span>
              <StatusBadge
                status={backendOnline ? "available" : "unavailable"}
                customLabel={backendOnline ? "Connected" : "Disconnected"}
              />
            </div>
            <div>
              <div className="text-slate-500">Configured M&Ms Dataset Directory</div>
              <div className="font-mono p-2 mt-1 rounded bg-slate-50 dark:bg-[#151f30] border border-slate-200 dark:border-[#223049] break-all">
                {mnmsDir}
              </div>
            </div>
            <div>
              <div className="text-slate-500">Active Checkpoint Status</div>
              <div className="font-mono p-2 mt-1 rounded bg-slate-50 dark:bg-[#151f30] border border-slate-200 dark:border-[#223049]">
                Base MedSAM ViT-B:{" "}
                {modelsData?.base_checkpoint_exists ? "Present (375,049,145 bytes)" : "Unavailable / Offline"}{" "}
                | Source Adapter:{" "}
                {modelsData?.trained_adapter_exists ? "Trained" : "Pending training"}
              </div>
            </div>
          </div>
        </div>

        {/* System Information */}
        <div className="p-5 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] space-y-3">
          <div className="flex items-center gap-2 text-sm font-semibold">
            <Server className="w-4 h-4 text-teal-400" />
            Runtime & Hardware Information
          </div>
          <div className="grid grid-cols-2 gap-2 text-slate-600 dark:text-slate-300">
            <span>Python Version:</span>
            <span className="font-mono">{systemInfo?.python_version || "Not available"}</span>
            <span>PyTorch Version:</span>
            <span className="font-mono">{systemInfo?.pytorch_version || "Not available"}</span>
            <span>CUDA Available:</span>
            <span className="font-mono">
              {systemInfo ? String(systemInfo.cuda_available) : "Not available"}
            </span>
            <span>GPU Device:</span>
            <span className="font-mono">{systemInfo?.gpu_name || "Not available"}</span>
            <span>Free Physical Disk:</span>
            <span className="font-mono">
              {systemInfo?.disk_free_gb !== undefined && systemInfo?.disk_free_gb !== null
                ? `${systemInfo.disk_free_gb} GB`
                : "Not available"}
            </span>
            <span>Active Workspace:</span>
            <span className="font-mono truncate">{systemInfo?.active_workspace || "Not available"}</span>
          </div>
        </div>
      </div>

      {/* Documentation & Research Limitations */}
      <div className="p-5 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] space-y-4">
        <div className="flex items-center gap-2 text-sm font-semibold">
          <BookOpen className="w-4 h-4 text-cyan-400" />
          Project Methodology, Limitations & User Guide
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-slate-600 dark:text-slate-300">
          <div className="space-y-2">
            <h3 className="font-semibold text-slate-900 dark:text-slate-100">User Guide</h3>
            <ul className="space-y-1 list-disc list-inside">
              <li>Inspect M&Ms availability and vendor splits in <strong>Dataset Explorer</strong>.</li>
              <li>Upload PNG/JPG/NIfTI scans or load the demo image in <strong>Medical Image Viewer</strong> and draw/adjust a bounding box.</li>
              <li>Run B0–B5 comparisons in <strong>Segmentation Studio</strong> with opacity/class overlays and export masks.</li>
              <li>Inspect TTA loss trajectories in <strong>TTA Monitor</strong> and rejection/rollback logs in <strong>Safety Centre</strong>.</li>
            </ul>
          </div>
          <div className="space-y-2">
            <h3 className="font-semibold text-slate-900 dark:text-slate-100">Known Research Limitations</h3>
            <ul className="space-y-1 list-disc list-inside">
              <li>Not a clinically validated medical device; research prototype only.</li>
              <li>Real M&Ms cardiac MRI dataset acquisition is pending manual registration; demonstration runs on <code>img_demo.png</code> use a CT liver image.</li>
              <li>Safety gate reduces negative transfer via label-free indicators but cannot guarantee clinical safety or replace radiologist review.</li>
              <li>Full-backbone fine-tuning and nnU-Net baselines remain deferred due to 6 GB VRAM scope.</li>
            </ul>
          </div>
        </div>

        {/* Model Availability Summary */}
        <div className="pt-2 border-t border-slate-200 dark:border-[#223049]">
          <h3 className="font-semibold mb-2 flex items-center gap-1.5">
            <CheckCircle2 className="w-3.5 h-3.5 text-teal-400" /> Model Availability Inventory
          </h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2">
            {(modelsData?.models || []).map((m) => (
              <div
                key={m.id}
                className="p-2.5 rounded border border-slate-200 dark:border-[#223049] bg-slate-50 dark:bg-[#151f30] space-y-1"
              >
                <div className="flex items-center justify-between gap-1">
                  <span className="font-semibold truncate">{m.id}</span>
                  <StatusBadge status={m.status} />
                </div>
                <div className="text-[11px] text-slate-500 truncate">{m.name}</div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
