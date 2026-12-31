import React from "react";
import { BarChart3, Download } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { useApp } from "../context/AppContext";
import { EmptyState } from "../components/EmptyState";

export const AnalyticsPage: React.FC = () => {
  const { metricsData } = useApp();

  const trainingRows = metricsData?.training_history ?? [];
  const benchRows = metricsData?.benchmark_summaries?.[0]?.summary ?? [];

  const downloadJson = () => {
    const blob = new Blob([JSON.stringify(metricsData || {}, null, 2)], {
      type: "application/json",
    });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "safe_medsam_analytics.json";
    a.click();
  };

  const downloadCsv = () => {
    const rows = benchRows.length ? benchRows : trainingRows;
    if (!rows.length) return;
    const keys = Object.keys(rows[0]);
    const lines = [
      keys.join(","),
      ...rows.map((r) => keys.map((k) => JSON.stringify(r[k] ?? "")).join(",")),
    ];
    const blob = new Blob([lines.join("\n")], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "safe_medsam_analytics.csv";
    a.click();
  };

  return (
    <div className="space-y-6 max-w-7xl mx-auto">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <BarChart3 className="w-5 h-5 text-cyan-400" />
          <h1 className="text-base font-bold">Research Analytics & Ablation Telemetry</h1>
        </div>
        <div className="flex gap-2 text-xs">
          <button
            type="button"
            onClick={downloadCsv}
            disabled={!benchRows.length && !trainingRows.length}
            className="px-3 py-1.5 rounded border border-slate-300 dark:border-[#223049] disabled:opacity-40 flex items-center gap-1"
          >
            <Download className="w-3.5 h-3.5" /> Export CSV
          </button>
          <button
            type="button"
            onClick={downloadJson}
            className="px-3 py-1.5 rounded border border-slate-300 dark:border-[#223049] flex items-center gap-1"
          >
            <Download className="w-3.5 h-3.5" /> Export JSON
          </button>
        </div>
      </div>

      {/* Training Curves */}
      <div className="p-5 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] space-y-3">
        <h2 className="text-sm font-semibold">Source-Domain Adapter Training History</h2>
        {trainingRows.length === 0 ? (
          <EmptyState
            title="No Real Training History Yet"
            description="Once source-domain adapter training (`scripts/train_source_adapter.py`) runs on M&Ms, epoch loss and validation Dice curves appear here."
          />
        ) : (
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={trainingRows}>
                <CartesianGrid strokeDasharray="3 3" stroke="#223049" />
                <XAxis dataKey="epoch" stroke="#94a3b8" />
                <YAxis stroke="#94a3b8" />
                <Tooltip contentStyle={{ backgroundColor: "#0f1623", borderColor: "#223049" }} />
                <Legend />
                <Line type="monotone" dataKey="train_loss" stroke="#06b6d4" name="Train Loss" />
                <Line type="monotone" dataKey="val_loss" stroke="#f59e0b" name="Val Loss" />
                <Line type="monotone" dataKey="val_dice" stroke="#14b8a6" name="Val Dice" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>

      {/* Benchmark Bar Charts */}
      <div className="p-5 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] space-y-3">
        <h2 className="text-sm font-semibold">Ablation & Cross-Vendor Metrics (Dice / HD95 / Harm)</h2>
        {benchRows.length === 0 ? (
          <EmptyState
            title="No Real Benchmark Metrics Generated Yet"
            description="SAFE-MedSAM never fabricates Dice, HD95 (mm), or AUROC charts. Run `scripts/evaluate.py` after dataset acquisition to visualize real benchmarks."
          />
        ) : (
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={benchRows}>
                <CartesianGrid strokeDasharray="3 3" stroke="#223049" />
                <XAxis dataKey="method" stroke="#94a3b8" />
                <YAxis stroke="#94a3b8" />
                <Tooltip contentStyle={{ backgroundColor: "#0f1623", borderColor: "#223049" }} />
                <Legend />
                <Bar dataKey="mean_3d_dice" fill="#06b6d4" name="Mean 3D Dice" />
                <Bar dataKey="mean_3d_iou" fill="#3b82f6" name="Mean 3D IoU" />
                <Bar dataKey="safety_acceptance_rate" fill="#14b8a6" name="Acceptance Rate" />
                <Bar dataKey="negative_transfer_rate" fill="#f43f5e" name="Neg. Transfer Rate" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>
    </div>
  );
};
