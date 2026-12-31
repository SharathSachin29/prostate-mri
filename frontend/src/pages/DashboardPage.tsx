import React from "react";
import { useNavigate } from "react-router-dom";
import {
  ArrowRight,
  Cpu,
  Database,
  FileCheck2,
  FlaskConical,
  HardDrive,
  ShieldCheck,
  Terminal,
} from "lucide-react";
import { useApp } from "../context/AppContext";
import { StatusBadge } from "../components/StatusBadge";
import { EmptyState } from "../components/EmptyState";

export const DashboardPage: React.FC = () => {
  const navigate = useNavigate();
  const {
    backendOnline,
    health,
    systemInfo,
    modelsData,
    datasetsData,
    experiments,
    activityLog,
  } = useApp();

  const activeDs =
    datasetsData?.datasets.find((d) => d.status === "available") ||
    datasetsData?.datasets.find((d) => d.id === "prostate");
  const availableModels =
    modelsData?.models.filter((m) => m.status === "available").length ?? 0;
  const totalModels = modelsData?.models.length ?? 8;

  return (
    <div className="space-y-6 max-w-7xl mx-auto">
      {/* Header Hero */}
      <div className="p-5 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div className="space-y-1.5">
          <div className="flex items-center gap-2">
            <h1 className="text-xl font-bold tracking-tight">SAFE-MedSAM</h1>
            <StatusBadge
              status={backendOnline ? "available" : "unavailable"}
              customLabel={backendOnline ? "API Online" : "Offline / Demo"}
            />
          </div>
          <p className="text-xs text-slate-600 dark:text-slate-300 max-w-3xl">
            Safety-Aware Label-Free Test-Time Adaptation of MedSAM Across Unseen Medical
            Imaging Scanners (Course 22AIE213 · Problem ID MD4 · Team 51).
          </p>
          <p className="text-xs text-cyan-600 dark:text-cyan-400 font-medium">
            Stage: {systemInfo?.research_stage || "Backend disconnected — running frontend demonstration shell"}
          </p>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => navigate("/viewer")}
            className="px-3 py-2 rounded-md text-xs font-medium border border-slate-300 dark:border-[#223049] hover:bg-slate-100 dark:hover:bg-[#151f30]"
          >
            Open Image Viewer
          </button>
          <button
            type="button"
            onClick={() => navigate("/studio")}
            className="px-3.5 py-2 rounded-md text-xs font-semibold bg-cyan-600 text-white hover:bg-cyan-500 flex items-center gap-1.5"
          >
            Segmentation Studio
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Key Status Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="p-4 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] space-y-2">
          <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
            <span>Model Availability</span>
            <FileCheck2 className="w-4 h-4 text-cyan-400" />
          </div>
          <div className="text-lg font-bold">
            {backendOnline ? `${availableModels} / ${totalModels}` : "Not available"}
          </div>
          <div className="text-[11px] text-slate-500 dark:text-slate-400">
            Base MedSAM ViT-B:{" "}
            {health?.checkpoint_available ? "Verified (357.7 MiB)" : "Pending / Offline"}
          </div>
        </div>

        <div className="p-4 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] space-y-2">
          <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
            <span>Active MRI Dataset</span>
            <Database className="w-4 h-4 text-teal-400" />
          </div>
          <div className="text-lg font-bold">
            {activeDs ? (activeDs.status === "available" ? `${activeDs.nifti_count} NIfTI` : "Pending") : "Not available"}
          </div>
          <div className="text-[11px] text-slate-500 dark:text-slate-400">
            {activeDs?.status === "available"
              ? `${activeDs.id.toUpperCase()}: ${activeDs.patient_count} patients across ${activeDs.vendors.length} sites`
              : "Awaiting local MRI dataset"}
          </div>
        </div>

        <div className="p-4 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] space-y-2">
          <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
            <span>GPU Compute & VRAM</span>
            <Cpu className="w-4 h-4 text-cyan-400" />
          </div>
          <div className="text-lg font-bold truncate">
            {systemInfo?.gpu_name || "Not available"}
          </div>
          <div className="text-[11px] text-slate-500 dark:text-slate-400">
            {systemInfo?.gpu_total_mb
              ? `Free: ${systemInfo.gpu_free_mb} / ${systemInfo.gpu_total_mb} MiB (Alloc: ${systemInfo.gpu_allocated_mb} MiB)`
              : "Connect FastAPI backend to query CUDA"}
          </div>
        </div>

        <div className="p-4 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] space-y-2">
          <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
            <span>Storage & Adapter</span>
            <HardDrive className="w-4 h-4 text-teal-400" />
          </div>
          <div className="text-lg font-bold">
            {systemInfo?.disk_free_gb !== null && systemInfo?.disk_free_gb !== undefined
              ? `${systemInfo.disk_free_gb} GB Free`
              : "Not available"}
          </div>
          <div className="text-[11px] text-slate-500 dark:text-slate-400">
            Trained Adapter:{" "}
            {health?.trained_adapter_available ? "checkpoints/adapter_best.pth" : "Pending source training"}
          </div>
        </div>
      </div>

      {/* Methodology Overview */}
      <div className="p-5 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] space-y-3">
        <div className="flex items-center gap-2">
          <ShieldCheck className="w-4 h-4 text-cyan-400" />
          <h2 className="text-sm font-semibold">Research Methodology Overview</h2>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-5 gap-3 text-xs">
          {[
            {
              step: "1. Frozen ViT-B",
              desc: "Pretrained MedSAM encoder remains frozen (93.74M params) to fit 6 GB VRAM.",
            },
            {
              step: "2. Residual Adapter",
              desc: "Identity-initialized bottleneck adapter (70,208 params) on (256, 64, 64) embeddings.",
            },
            {
              step: "3. Label-Free TTA",
              desc: "Episodic updates using binary entropy minimization + box prompt consistency.",
            },
            {
              step: "4. Safety Gate",
              desc: "Evaluates drift, area change, stability, entropy & prompt consistency without target labels.",
            },
            {
              step: "5. Exact Rollback",
              desc: "Restores adapter & optimizer state identically when negative transfer is detected.",
            },
          ].map((item) => (
            <div
              key={item.step}
              className="p-3 rounded border border-slate-200 dark:border-[#223049] bg-slate-50 dark:bg-[#151f30]"
            >
              <div className="font-semibold text-cyan-600 dark:text-cyan-300">{item.step}</div>
              <p className="mt-1 text-slate-600 dark:text-slate-400">{item.desc}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Recent Experiments & System Log */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="p-5 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <FlaskConical className="w-4 h-4 text-cyan-400" />
              <h2 className="text-sm font-semibold">Recent Experiments</h2>
            </div>
            <button
              type="button"
              onClick={() => navigate("/history")}
              className="text-xs text-cyan-500 hover:underline"
            >
              View All
            </button>
          </div>
          {experiments.length === 0 ? (
            <EmptyState
              title="No Recorded API Experiments Yet"
              description="Run segmentation or TTA in Segmentation Studio or TTA Monitor to record verifiable runs."
            />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="text-left text-slate-500 border-b border-slate-200 dark:border-[#223049]">
                    <th className="py-2">ID</th>
                    <th className="py-2">Method</th>
                    <th className="py-2">Status</th>
                    <th className="py-2">Mode</th>
                  </tr>
                </thead>
                <tbody>
                  {experiments.slice(0, 5).map((exp) => (
                    <tr
                      key={exp.experiment_id}
                      className="border-b border-slate-100 dark:border-[#223049]/50"
                    >
                      <td className="py-2 font-mono">{exp.experiment_id}</td>
                      <td className="py-2">{exp.model}</td>
                      <td className="py-2">
                        <StatusBadge status={exp.status} />
                      </td>
                      <td className="py-2">
                        {exp.is_demonstration ? (
                          <StatusBadge status="demonstration_only" />
                        ) : (
                          "Verified"
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="p-5 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] space-y-3">
          <div className="flex items-center gap-2">
            <Terminal className="w-4 h-4 text-teal-400" />
            <h2 className="text-sm font-semibold">System Activity Log</h2>
          </div>
          <div className="max-h-60 overflow-y-auto space-y-2 text-xs font-mono">
            {activityLog.length === 0 ? (
              <div className="text-slate-500">No events logged in current session.</div>
            ) : (
              activityLog.map((entry) => (
                <div
                  key={entry.id}
                  className="p-2 rounded bg-slate-50 dark:bg-[#151f30] border border-slate-200 dark:border-[#223049] flex gap-2"
                >
                  <span className="text-slate-400 shrink-0">[{entry.timestamp}]</span>
                  <span
                    className={
                      entry.level === "error"
                        ? "text-rose-400"
                        : entry.level === "warn"
                        ? "text-amber-400"
                        : entry.level === "success"
                        ? "text-emerald-400"
                        : "text-cyan-400"
                    }
                  >
                    {entry.level.toUpperCase()}
                  </span>
                  <span className="text-slate-700 dark:text-slate-300">{entry.message}</span>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
