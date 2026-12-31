import React, { useMemo, useState } from "react";
import { GitCompare } from "lucide-react";
import { useApp } from "../context/AppContext";
import { StatusBadge } from "../components/StatusBadge";
import { EmptyState } from "../components/EmptyState";

const MODEL_MATRIX = [
  { id: "nnunet", name: "nnU-Net (Reference)", defaultStatus: "not_implemented" },
  { id: "B0", name: "MedSAM Zero-Shot (B0)", defaultStatus: "available" },
  { id: "full_finetune", name: "Fine-Tuned MedSAM (Full Backbone)", defaultStatus: "not_implemented" },
  { id: "B1", name: "Source-Trained Adapter (B1)", defaultStatus: "unavailable" },
  { id: "B2", name: "Entropy-Only TTA (B2)", defaultStatus: "available" },
  { id: "B3", name: "Prompt-Consistency-Only TTA (B3)", defaultStatus: "available" },
  { id: "B4", name: "Combined TTA Ungated (B4)", defaultStatus: "available" },
  { id: "B5", name: "SAFE-MedSAM (B5)", defaultStatus: "available" },
];

export const ModelComparisonPage: React.FC = () => {
  const { modelsData, metricsData } = useApp();
  const [filterText, setFilterText] = useState("");
  const [sortKey, setSortKey] = useState<"method" | "mean_3d_dice">("method");
  const [benchIdx, setBenchIdx] = useState(0);

  const summaries = metricsData?.benchmark_summaries ?? [];
  const activeSummary = summaries[benchIdx] || summaries[0];

  const statusMap = useMemo(() => {
    const m: Record<string, string> = {};
    modelsData?.models.forEach((mod) => {
      m[mod.id] = mod.status;
    });
    return m;
  }, [modelsData]);

  const benchmarkRows = useMemo(() => {
    const raw = activeSummary?.summary ?? [];
    const filtered = raw.filter((r) =>
      String(r.method || "")
        .toLowerCase()
        .includes(filterText.toLowerCase())
    );
    return [...filtered].sort((a, b) => {
      if (sortKey === "mean_3d_dice") {
        return Number(b.mean_3d_dice || 0) - Number(a.mean_3d_dice || 0);
      }
      return String(a.method || "").localeCompare(String(b.method || ""));
    });
  }, [activeSummary, filterText, sortKey]);

  return (
    <div className="space-y-6 max-w-7xl mx-auto">
      {/* Baseline Availability Matrix */}
      <div className="p-5 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] space-y-4">
        <div className="flex items-center gap-2">
          <GitCompare className="w-4 h-4 text-cyan-400" />
          <h2 className="text-sm font-semibold">Baseline & Proposed Method Availability</h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="text-left text-slate-500 border-b border-slate-200 dark:border-[#223049]">
                <th className="p-2">Method</th>
                <th className="p-2">Status</th>
                <th className="p-2">Experimental Benchmark</th>
              </tr>
            </thead>
            <tbody>
              {MODEL_MATRIX.map((row) => {
                const st = statusMap[row.id] || row.defaultStatus;
                const matched = benchmarkRows.find((b) => b.method === row.id);
                return (
                  <tr
                    key={row.id}
                    className="border-b border-slate-100 dark:border-[#223049]/50"
                  >
                    <td className="p-2 font-medium">{row.name}</td>
                    <td className="p-2">
                      <StatusBadge status={st} />
                    </td>
                    <td className="p-2 font-mono text-slate-500">
                      {matched
                        ? `Dice: ${Number(matched.mean_3d_dice).toFixed(4)} | HD95: ${Number(
                            matched.mean_3d_hd95_mm
                          ).toFixed(2)} mm`
                        : "Pending real evaluation"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Real Experimental Comparison Table */}
      <div className="p-5 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-sm font-semibold">
            Paired Benchmark Results{" "}
            {activeSummary?.prompt_mode ? `(${activeSummary.prompt_mode})` : "(Real Evaluation Only)"}
          </h2>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            {summaries.length > 1 && (
              <select
                value={benchIdx}
                onChange={(e) => setBenchIdx(Number(e.target.value))}
                className="px-2 py-1 rounded border border-slate-300 dark:border-[#223049] bg-slate-50 dark:bg-[#151f30]"
              >
                {summaries.map((s, idx) => (
                  <option key={s.source} value={idx}>
                    {s.source}
                  </option>
                ))}
              </select>
            )}
            <input
              type="text"
              placeholder="Filter method..."
              value={filterText}
              onChange={(e) => setFilterText(e.target.value)}
              className="px-2.5 py-1 rounded border border-slate-300 dark:border-[#223049] bg-slate-50 dark:bg-[#151f30]"
            />
            <select
              value={sortKey}
              onChange={(e) => setSortKey(e.target.value as "method" | "mean_3d_dice")}
              className="px-2 py-1 rounded border border-slate-300 dark:border-[#223049] bg-slate-50 dark:bg-[#151f30]"
            >
              <option value="method">Sort by Method</option>
              <option value="mean_3d_dice">Sort by Mean 3D Dice</option>
            </select>
          </div>
        </div>

        {benchmarkRows.length === 0 ? (
          <EmptyState
            title="No Genuine Benchmark Outputs Available Yet"
            description="After M&Ms training and evaluation (`scripts/evaluate.py`), real Dice, HD95 (mm), adaptation gain, negative-transfer rate, and paired harm metrics will populate here automatically."
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="text-left text-slate-500 border-b border-slate-200 dark:border-[#223049]">
                  <th className="p-2">Method</th>
                  <th className="p-2">Mean 3D Dice</th>
                  <th className="p-2">Mean 3D HD95 (mm)</th>
                  <th className="p-2">Adaptation Gain</th>
                  <th className="p-2">Neg. Transfer Rate</th>
                  <th className="p-2">Acceptance Rate</th>
                  <th className="p-2">Rollback Rate</th>
                </tr>
              </thead>
              <tbody>
                {benchmarkRows.map((r, i) => (
                  <tr
                    key={`${String(r.method)}_${i}`}
                    className="border-b border-slate-100 dark:border-[#223049]/50 font-mono"
                  >
                    <td className="p-2 font-sans font-semibold">{String(r.method)}</td>
                    <td className="p-2">{Number(r.mean_3d_dice).toFixed(4)}</td>
                    <td className="p-2">{Number(r.mean_3d_hd95_mm).toFixed(2)}</td>
                    <td className="p-2">{Number(r.mean_adaptation_gain_vs_ref).toFixed(4)}</td>
                    <td className="p-2">
                      {(Number(r.negative_transfer_rate) * 100).toFixed(1)}%
                    </td>
                    <td className="p-2">
                      {(Number(r.safety_acceptance_rate) * 100).toFixed(1)}%
                    </td>
                    <td className="p-2">{(Number(r.rollback_rate) * 100).toFixed(1)}%</td>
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
