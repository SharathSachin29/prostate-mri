import React, { useMemo, useState } from "react";
import { Download, History } from "lucide-react";
import { apiClient } from "../api/client";
import { useApp } from "../context/AppContext";
import { StatusBadge } from "../components/StatusBadge";
import { EmptyState } from "../components/EmptyState";

export const ExperimentHistoryPage: React.FC = () => {
  const { experiments, backendOnline } = useApp();
  const [query, setQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState("ALL");

  const filtered = useMemo(() => {
    return experiments.filter((exp) => {
      if (statusFilter !== "ALL" && exp.status !== statusFilter) return false;
      if (
        query &&
        !`${exp.experiment_id} ${exp.model} ${exp.dataset} ${exp.vendor}`
          .toLowerCase()
          .includes(query.toLowerCase())
      ) {
        return false;
      }
      return true;
    });
  }, [experiments, query, statusFilter]);

  const exportLocalJson = () => {
    const blob = new Blob([JSON.stringify(filtered, null, 2)], {
      type: "application/json",
    });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "safe_medsam_experiments.json";
    a.click();
  };

  return (
    <div className="space-y-5 max-w-7xl mx-auto">
      <div className="p-4 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 font-bold text-sm">
          <History className="w-4 h-4 text-cyan-400" />
          Experiment Run History ({filtered.length})
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <input
            type="text"
            placeholder="Search ID, model, dataset..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            className="px-2.5 py-1.5 rounded border border-slate-300 dark:border-[#223049] bg-slate-50 dark:bg-[#151f30]"
          />
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="px-2 py-1.5 rounded border border-slate-300 dark:border-[#223049] bg-slate-50 dark:bg-[#151f30]"
          >
            <option value="ALL">All Statuses</option>
            <option value="completed">Completed</option>
            <option value="failed">Failed</option>
            <option value="running">Running</option>
          </select>
          {backendOnline ? (
            <a
              href={apiClient.getExportExperimentsUrl()}
              className="px-3 py-1.5 rounded bg-cyan-600 text-white hover:bg-cyan-500 flex items-center gap-1"
            >
              <Download className="w-3.5 h-3.5" /> Export API JSON
            </a>
          ) : (
            <button
              type="button"
              onClick={exportLocalJson}
              className="px-3 py-1.5 rounded border border-slate-300 dark:border-[#223049] flex items-center gap-1"
            >
              <Download className="w-3.5 h-3.5" /> Export JSON
            </button>
          )}
        </div>
      </div>

      {filtered.length === 0 ? (
        <EmptyState
          title="No Experiment Records Found"
          description="Executed segmentation and test-time adaptation runs are logged persistently in results/logs/api_experiments.json."
        />
      ) : (
        <div className="rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] overflow-x-auto">
          <table className="w-full text-xs">
            <thead className="bg-slate-100 dark:bg-[#151f30]">
              <tr className="text-left text-slate-500 border-b border-slate-200 dark:border-[#223049]">
                <th className="p-3">Experiment ID</th>
                <th className="p-3">Timestamp</th>
                <th className="p-3">Dataset</th>
                <th className="p-3">Model</th>
                <th className="p-3">Status</th>
                <th className="p-3">Safety</th>
                <th className="p-3">Metrics</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((exp) => (
                <tr
                  key={exp.experiment_id}
                  className="border-b border-slate-100 dark:border-[#223049]/50"
                >
                  <td className="p-3 font-mono">{exp.experiment_id}</td>
                  <td className="p-3 text-slate-500">{exp.timestamp_utc.slice(0, 19)}</td>
                  <td className="p-3">{exp.dataset}</td>
                  <td className="p-3 font-semibold">{exp.model}</td>
                  <td className="p-3">
                    <StatusBadge status={exp.status} />
                  </td>
                  <td className="p-3">
                    {exp.safety_decision ? (
                      <StatusBadge status={exp.safety_decision.status} />
                    ) : (
                      "—"
                    )}
                  </td>
                  <td className="p-3 font-mono text-[11px]">
                    {exp.metrics ? JSON.stringify(exp.metrics) : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
