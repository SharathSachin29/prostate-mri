import React from "react";
import type { AvailabilityStatus } from "../types/api";

const STYLES: Record<string, string> = {
  available:
    "bg-emerald-500/15 text-emerald-400 border-emerald-500/30 dark:text-emerald-300",
  accepted:
    "bg-emerald-500/15 text-emerald-500 border-emerald-500/30 dark:text-emerald-300",
  completed:
    "bg-cyan-500/15 text-cyan-600 border-cyan-500/30 dark:text-cyan-300",
  running: "bg-amber-500/15 text-amber-500 border-amber-500/30 dark:text-amber-300",
  unavailable:
    "bg-slate-500/15 text-slate-600 border-slate-500/30 dark:text-slate-400",
  not_implemented:
    "bg-slate-600/15 text-slate-500 border-slate-500/30 dark:text-slate-400",
  not_evaluated:
    "bg-slate-500/15 text-slate-500 border-slate-500/30 dark:text-slate-400",
  rejected: "bg-rose-500/15 text-rose-500 border-rose-500/30 dark:text-rose-300",
  rolled_back: "bg-amber-500/15 text-amber-500 border-amber-500/30 dark:text-amber-300",
  failed: "bg-rose-500/15 text-rose-500 border-rose-500/30 dark:text-rose-300",
  demonstration_only:
    "bg-teal-500/15 text-teal-600 border-teal-500/30 dark:text-teal-300",
};

const LABELS: Record<string, string> = {
  available: "Available",
  unavailable: "Unavailable",
  not_implemented: "Not Implemented",
  running: "Running",
  completed: "Completed",
  failed: "Failed",
  accepted: "Accepted",
  rejected: "Rejected",
  rolled_back: "Rolled Back",
  not_evaluated: "Not Evaluated",
  demonstration_only: "Demonstration Only",
};

export const StatusBadge: React.FC<{
  status: AvailabilityStatus | string;
  customLabel?: string;
}> = ({ status, customLabel }) => {
  const cls = STYLES[status] || STYLES.unavailable;
  return (
    <span
      className={`inline-flex items-center px-2 py-0.5 rounded text-xs font-medium border ${cls}`}
    >
      {customLabel || LABELS[status] || status}
    </span>
  );
};
