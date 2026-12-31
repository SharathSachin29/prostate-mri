import React, { useState } from "react";
import { Activity, Play } from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiClient } from "../api/client";
import { useApp } from "../context/AppContext";
import { MethodId } from "../types/api";
import { EmptyState } from "../components/EmptyState";
import { StatusBadge } from "../components/StatusBadge";

export const TTAMonitorPage: React.FC = () => {
  const {
    backendOnline,
    activeImageMeta,
    activePhase,
    activeSlice,
    activeBox,
    activeClass,
    lastSegResult,
    setLastSegResult,
    addLog,
    refreshAll,
  } = useApp();

  const [method, setMethod] = useState<MethodId>("B5");
  const [steps, setSteps] = useState(3);
  const [lr, setLr] = useState(0.0005);
  const [lambdaEntropy, setLambdaEntropy] = useState(1.0);
  const [lambdaConsistency, setLambdaConsistency] = useState(1.0);
  const [episodic, setEpisodic] = useState(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const executeTTA = async () => {
    setError(null);
    if (!backendOnline) {
      setError("Backend API is offline. Test-time adaptation requires FastAPI backend.");
      return;
    }
    if (!activeBox) {
      setError("Please draw a bounding box in the Medical Image Viewer first.");
      return;
    }
    setRunning(true);
    try {
      const res = await apiClient.runSegmentation({
        image_id: activeImageMeta.image_id,
        box: activeBox,
        phase_idx: activePhase,
        slice_idx: activeSlice,
        method,
        structure: activeClass,
        tta_steps: steps,
        tta_lr: lr,
        lambda_entropy: lambdaEntropy,
        lambda_consistency: lambdaConsistency,
        episodic,
        allow_demo_adapter: true,
      });
      setLastSegResult(res);
      addLog("success", `TTA run ${res.experiment_id} finished in ${res.adaptation_sec.toFixed(2)}s.`);
      await refreshAll();
    } catch (err) {
      const msg = err instanceof Error ? err.message : "TTA execution failed";
      setError(msg);
      addLog("error", msg);
    } finally {
      setRunning(false);
    }
  };

  const lossData = lastSegResult?.loss_history ?? [];

  return (
    <div className="space-y-6 max-w-7xl mx-auto">
      {/* Visual Workflow */}
      <div className="p-4 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623]">
        <div className="text-xs font-semibold mb-3 flex items-center gap-2">
          <Activity className="w-4 h-4 text-cyan-400" />
          Episodic Test-Time Adaptation Pipeline
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          {[
            "Input Image",
            "Baseline Prediction",
            "Adapter-Only Update",
            "Adapted Prediction",
            "Safety Assessment",
          ].map((stage, i, arr) => (
            <React.Fragment key={stage}>
              <div className="px-3 py-1.5 rounded bg-slate-100 dark:bg-[#151f30] border border-slate-200 dark:border-[#223049] font-medium">
                {stage}
              </div>
              {i < arr.length - 1 && <span className="text-cyan-500 font-bold">→</span>}
            </React.Fragment>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Configuration Panel */}
        <div className="lg:col-span-4 p-4 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] space-y-3 text-xs">
          <h2 className="text-sm font-semibold">Adaptation Configuration</h2>
          <label className="block space-y-1">
            <span className="text-slate-500">Adaptation Method</span>
            <select
              value={method}
              onChange={(e) => setMethod(e.target.value as MethodId)}
              className="w-full px-2.5 py-2 rounded border border-slate-300 dark:border-[#223049] bg-slate-50 dark:bg-[#151f30]"
            >
              <option value="B2">Entropy Minimization Only (B2)</option>
              <option value="B3">Prompt Consistency Only (B3)</option>
              <option value="B4">Combined TTA Ungated (B4)</option>
              <option value="B5">SAFE-MedSAM (Combined + Gate) (B5)</option>
            </select>
          </label>
          <label className="block space-y-1">
            <div className="flex justify-between">
              <span>Adaptation Steps</span>
              <span className="font-mono">{steps}</span>
            </div>
            <input
              type="range"
              min={1}
              max={10}
              value={steps}
              onChange={(e) => setSteps(Number(e.target.value))}
              className="w-full accent-cyan-500"
            />
          </label>
          <label className="block space-y-1">
            <span>Learning Rate</span>
            <input
              type="number"
              step="0.0001"
              value={lr}
              onChange={(e) => setLr(Number(e.target.value))}
              className="w-full px-2 py-1.5 rounded border border-slate-300 dark:border-[#223049] bg-slate-50 dark:bg-[#151f30] font-mono"
            />
          </label>
          <div className="grid grid-cols-2 gap-2">
            <label className="block space-y-1">
              <span>Entropy Weight</span>
              <input
                type="number"
                step="0.1"
                value={lambdaEntropy}
                onChange={(e) => setLambdaEntropy(Number(e.target.value))}
                className="w-full px-2 py-1.5 rounded border border-slate-300 dark:border-[#223049] bg-slate-50 dark:bg-[#151f30] font-mono"
              />
            </label>
            <label className="block space-y-1">
              <span>Consistency Weight</span>
              <input
                type="number"
                step="0.1"
                value={lambdaConsistency}
                onChange={(e) => setLambdaConsistency(Number(e.target.value))}
                className="w-full px-2 py-1.5 rounded border border-slate-300 dark:border-[#223049] bg-slate-50 dark:bg-[#151f30] font-mono"
              />
            </label>
          </div>
          <label className="flex items-center gap-2 pt-1">
            <input
              type="checkbox"
              checked={episodic}
              onChange={(e) => setEpisodic(e.target.checked)}
              className="accent-cyan-500"
            />
            <span>Episodic Reset Before Case (Recommended)</span>
          </label>
          <button
            type="button"
            disabled={running || !backendOnline}
            onClick={() => void executeTTA()}
            className="w-full px-3 py-2 rounded bg-cyan-600 text-white font-semibold hover:bg-cyan-500 disabled:opacity-50 flex items-center justify-center gap-1.5"
          >
            <Play className="w-3.5 h-3.5" />
            {running ? "Adapting..." : "Run Label-Free TTA"}
          </button>
          {error && (
            <div className="p-2 rounded bg-rose-500/15 text-rose-400 text-[11px]">{error}</div>
          )}
        </div>

        {/* Recorded Metrics & Chart */}
        <div className="lg:col-span-8 space-y-4">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
            <div className="p-3 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623]">
              <div className="text-slate-500">Trainable Params</div>
              <div className="text-base font-bold mt-1 font-mono">
                {lastSegResult ? lastSegResult.trainable_params.toLocaleString() : "70,208"}
              </div>
            </div>
            <div className="p-3 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623]">
              <div className="text-slate-500">Adaptation Duration</div>
              <div className="text-base font-bold mt-1 font-mono">
                {lastSegResult ? `${lastSegResult.adaptation_sec.toFixed(3)} s` : "Not available"}
              </div>
            </div>
            <div className="p-3 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623]">
              <div className="text-slate-500">GPU Peak VRAM</div>
              <div className="text-base font-bold mt-1 font-mono">
                {lastSegResult?.gpu_memory_mb ? `${lastSegResult.gpu_memory_mb} MiB` : "Not available"}
              </div>
            </div>
            <div className="p-3 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623]">
              <div className="text-slate-500">Model State</div>
              <div className="mt-1">
                {lastSegResult ? (
                  <StatusBadge status={lastSegResult.safety_decision.status} />
                ) : (
                  <StatusBadge status="not_evaluated" />
                )}
              </div>
            </div>
          </div>

          <div className="p-4 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623]">
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-sm font-semibold">Adaptation Loss Trajectory</h3>
              {lastSegResult?.is_demonstration && (
                <StatusBadge status="demonstration_only" />
              )}
            </div>
            {lossData.length === 0 ? (
              <EmptyState
                title="No TTA Loss Trajectory Recorded Yet"
                description="Execute a label-free adaptation run to plot actual entropy, prompt consistency, and combined loss values."
              />
            ) : (
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={lossData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#223049" />
                    <XAxis dataKey="step" stroke="#94a3b8" />
                    <YAxis stroke="#94a3b8" />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0f1623",
                        borderColor: "#223049",
                        fontSize: "12px",
                      }}
                    />
                    <Legend />
                    <Line
                      type="monotone"
                      dataKey="total_loss"
                      name="Combined Loss"
                      stroke="#06b6d4"
                      strokeWidth={2}
                    />
                    <Line
                      type="monotone"
                      dataKey="entropy_loss"
                      name="Entropy Loss"
                      stroke="#14b8a6"
                      strokeWidth={2}
                    />
                    <Line
                      type="monotone"
                      dataKey="consistency_loss"
                      name="Prompt Consistency"
                      stroke="#f59e0b"
                      strokeWidth={2}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
