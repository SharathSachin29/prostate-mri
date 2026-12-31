import React, { useState } from "react";
import { RotateCcw, Save, ShieldAlert, ShieldCheck } from "lucide-react";
import { useApp } from "../context/AppContext";
import { SafetyThresholdsSchema } from "../types/api";
import { StatusBadge } from "../components/StatusBadge";
import { EmptyState } from "../components/EmptyState";

export const SafetyCentrePage: React.FC = () => {
  const {
    activeSliceSrc,
    lastSegResult,
    safetyEvents,
    safetyThresholds,
    setSafetyThresholds,
    backendOnline,
  } = useApp();

  const [formTh, setFormTh] = useState<SafetyThresholdsSchema>(safetyThresholds);
  const [savedMsg, setSavedMsg] = useState<string | null>(null);

  const dec = lastSegResult?.safety_decision;
  const ind = (dec?.indicators || {}) as Record<string, number | boolean | undefined>;

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setSavedMsg(null);
    await setSafetyThresholds(formTh);
    setSavedMsg(
      backendOnline
        ? "Safety thresholds synchronized with backend."
        : "Thresholds updated locally (connect backend to persist to API)."
    );
  };

  return (
    <div className="space-y-6 max-w-7xl mx-auto">
      {/* Decision Pipeline Diagram */}
      <div className="p-4 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="text-sm font-semibold flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-cyan-400" />
            Safety-Aware Acceptance & Rollback Pipeline
          </div>
          {dec && <StatusBadge status={dec.status} />}
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          {[
            "Baseline Prediction",
            "Adapter Update (TTA)",
            "Label-Free Safety Assessment",
            "Accept or Reject",
            dec?.rolled_back ? "Rollback → Pre-Adaptation Mask" : "Final Output",
          ].map((node, i, arr) => (
            <React.Fragment key={node}>
              <div className="px-3 py-1.5 rounded bg-slate-100 dark:bg-[#151f30] border border-slate-200 dark:border-[#223049] font-medium">
                {node}
              </div>
              {i < arr.length - 1 && <span className="text-cyan-500 font-bold">→</span>}
            </React.Fragment>
          ))}
        </div>
        <p className="text-[11px] text-slate-500 dark:text-slate-400">
          Note: The label-free safety gate monitors numerical stability, collapse, drift, and prompt consistency to reduce negative transfer. It does <strong>not</strong> guarantee clinical safety.
        </p>
      </div>

      {/* Latest Case Safety Assessment */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-7 p-4 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold">Latest Case Safety Indicators</h2>
            {lastSegResult?.is_demonstration && <StatusBadge status="demonstration_only" />}
          </div>

          {!lastSegResult ? (
            <EmptyState
              title="No Case Evaluated Yet"
              description="Run SAFE-MedSAM (B5) in Segmentation Studio or TTA Monitor to inspect uncertainty, prompt consistency, disagreement, and rollback status."
            />
          ) : (
            <>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs">
                <div className="p-3 rounded bg-slate-50 dark:bg-[#151f30] border border-slate-200 dark:border-[#223049]">
                  <div className="text-slate-500">Safety Gate Decision</div>
                  <div className="mt-1">
                    <StatusBadge status={dec?.status || "not_evaluated"} />
                  </div>
                </div>
                <div className="p-3 rounded bg-slate-50 dark:bg-[#151f30] border border-slate-200 dark:border-[#223049]">
                  <div className="text-slate-500">Rollback Status</div>
                  <div className="font-semibold mt-1 flex items-center gap-1">
                    {dec?.rolled_back ? (
                      <>
                        <RotateCcw className="w-3.5 h-3.5 text-amber-400" />
                        Restored Exact Pre-State
                      </>
                    ) : (
                      "Not Rolled Back"
                    )}
                  </div>
                </div>
                <div className="p-3 rounded bg-slate-50 dark:bg-[#151f30] border border-slate-200 dark:border-[#223049]">
                  <div className="text-slate-500">Reasons</div>
                  <div className="font-mono text-[11px] mt-1">
                    {dec?.reasons.join(", ") || "—"}
                  </div>
                </div>
                <div className="p-3 rounded bg-slate-50 dark:bg-[#151f30] border border-slate-200 dark:border-[#223049]">
                  <div className="text-slate-500">Entropy (Pre → Post)</div>
                  <div className="font-mono font-semibold mt-1">
                    {typeof ind.pre_entropy === "number" ? ind.pre_entropy.toFixed(4) : "—"} →{" "}
                    {typeof ind.post_entropy === "number" ? ind.post_entropy.toFixed(4) : "—"}
                  </div>
                </div>
                <div className="p-3 rounded bg-slate-50 dark:bg-[#151f30] border border-slate-200 dark:border-[#223049]">
                  <div className="text-slate-500">Prompt Consistency L2</div>
                  <div className="font-mono font-semibold mt-1">
                    {typeof ind.post_prompt_consistency_l2 === "number"
                      ? ind.post_prompt_consistency_l2.toFixed(5)
                      : "—"}
                  </div>
                </div>
                <div className="p-3 rounded bg-slate-50 dark:bg-[#151f30] border border-slate-200 dark:border-[#223049]">
                  <div className="text-slate-500">Pre/Post Disagreement (1-Dice)</div>
                  <div className="font-mono font-semibold mt-1">
                    {typeof ind.pre_post_dice === "number"
                      ? (1 - ind.pre_post_dice).toFixed(4)
                      : "—"}
                  </div>
                </div>
                <div className="p-3 rounded bg-slate-50 dark:bg-[#151f30] border border-slate-200 dark:border-[#223049]">
                  <div className="text-slate-500">Adapter L2 Drift</div>
                  <div className="font-mono font-semibold mt-1">
                    {typeof ind.adapter_l2_drift === "number"
                      ? ind.adapter_l2_drift.toFixed(4)
                      : "—"}
                  </div>
                </div>
                <div className="p-3 rounded bg-slate-50 dark:bg-[#151f30] border border-slate-200 dark:border-[#223049]">
                  <div className="text-slate-500">Rel. FG Area Change</div>
                  <div className="font-mono font-semibold mt-1">
                    {typeof ind.relative_fg_change === "number"
                      ? `${(ind.relative_fg_change * 100).toFixed(1)}%`
                      : "—"}
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-3 gap-3 text-xs pt-2">
                <div className="space-y-1">
                  <div className="text-slate-500">Input Slice</div>
                  <img src={activeSliceSrc} alt="Input" className="rounded border border-[#223049] w-full" />
                </div>
                <div className="space-y-1">
                  <div className="text-slate-500">Baseline Mask (B1)</div>
                  {lastSegResult.b1_mask_base64_png ? (
                    <img
                      src={`data:image/png;base64,${lastSegResult.b1_mask_base64_png}`}
                      alt="Baseline Mask"
                      className="rounded border border-[#223049] w-full"
                    />
                  ) : (
                    <div className="aspect-square bg-slate-100 dark:bg-[#151f30] rounded flex items-center justify-center text-slate-500">
                      N/A
                    </div>
                  )}
                </div>
                <div className="space-y-1">
                  <div className="text-slate-500">Candidate Adapted Mask</div>
                  {lastSegResult.adapted_mask_base64_png ? (
                    <img
                      src={`data:image/png;base64,${lastSegResult.adapted_mask_base64_png}`}
                      alt="Adapted Mask"
                      className="rounded border border-[#223049] w-full"
                    />
                  ) : (
                    <div className="aspect-square bg-slate-100 dark:bg-[#151f30] rounded flex items-center justify-center text-slate-500">
                      N/A
                    </div>
                  )}
                </div>
              </div>
            </>
          )}
        </div>

        {/* Threshold Configuration */}
        <form
          onSubmit={(e) => void handleSave(e)}
          className="lg:col-span-5 p-4 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] space-y-3 text-xs"
        >
          <div className="flex items-center gap-2 font-semibold text-sm">
            <ShieldAlert className="w-4 h-4 text-teal-400" />
            Safety Threshold Configuration
          </div>
          <p className="text-[11px] text-slate-500">
            Calibrate on permitted source-domain validation data only—never on held-out target labels.
          </p>
          {(
            [
              ["min_fg_ratio", "Min Foreground Ratio"],
              ["max_fg_ratio", "Max Foreground Ratio"],
              ["max_relative_fg_change", "Max Relative FG Area Change"],
              ["min_pre_post_dice", "Min Pre/Post Stability Dice"],
              ["max_prompt_consistency_l2", "Max Prompt Consistency L2"],
              ["max_adapter_drift", "Max Adapter L2 Drift"],
              ["max_post_entropy", "Max Post-TTA Entropy"],
            ] as const
          ).map(([key, label]) => (
            <label key={key} className="flex items-center justify-between gap-3">
              <span className="text-slate-600 dark:text-slate-300">{label}</span>
              <input
                type="number"
                step="0.001"
                value={formTh[key]}
                onChange={(e) =>
                  setFormTh((prev) => ({ ...prev, [key]: Number(e.target.value) }))
                }
                className="w-28 px-2 py-1 rounded border border-slate-300 dark:border-[#223049] bg-slate-50 dark:bg-[#151f30] font-mono text-right"
              />
            </label>
          ))}
          <button
            type="submit"
            className="w-full px-3 py-2 rounded bg-teal-600 text-white font-semibold hover:bg-teal-500 flex items-center justify-center gap-1.5"
          >
            <Save className="w-3.5 h-3.5" /> Apply Safety Thresholds
          </button>
          {savedMsg && <div className="text-[11px] text-emerald-400">{savedMsg}</div>}
        </form>
      </div>

      {/* Safety Event History */}
      <div className="p-4 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] space-y-3">
        <h2 className="text-sm font-semibold">Safety Event History</h2>
        {safetyEvents.length === 0 ? (
          <EmptyState
            title="No Safety Events Recorded"
            description="Every SAFE-MedSAM / TTA run records its acceptance, rejection, and rollback decision here."
          />
        ) : (
          <div className="overflow-x-auto max-h-72">
            <table className="w-full text-xs">
              <thead className="bg-slate-100 dark:bg-[#151f30]">
                <tr className="text-left text-slate-500">
                  <th className="p-2">Event ID</th>
                  <th className="p-2">Timestamp</th>
                  <th className="p-2">Method</th>
                  <th className="p-2">Decision</th>
                  <th className="p-2">Rollback</th>
                  <th className="p-2">Reasons</th>
                </tr>
              </thead>
              <tbody>
                {safetyEvents.map((ev) => (
                  <tr
                    key={ev.event_id}
                    className="border-b border-slate-100 dark:border-[#223049]/50"
                  >
                    <td className="p-2 font-mono">{ev.event_id}</td>
                    <td className="p-2 text-slate-500">{ev.timestamp_utc.slice(0, 19)}</td>
                    <td className="p-2">{ev.method}</td>
                    <td className="p-2">
                      <StatusBadge status={ev.decision.status} />
                    </td>
                    <td className="p-2">{ev.decision.rolled_back ? "Yes" : "No"}</td>
                    <td className="p-2 font-mono">{ev.decision.reasons.join(", ")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
