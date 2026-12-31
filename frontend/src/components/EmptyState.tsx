import React from "react";
import { Info } from "lucide-react";

export const EmptyState: React.FC<{
  title: string;
  description: string;
  action?: React.ReactNode;
}> = ({ title, description, action }) => (
  <div className="flex flex-col items-center justify-center text-center p-8 rounded-lg border border-dashed border-slate-300 dark:border-[#223049] bg-slate-50/60 dark:bg-[#0f1623]/60">
    <Info className="w-8 h-8 text-cyan-500 mb-3" />
    <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">{title}</h3>
    <p className="text-xs text-slate-600 dark:text-slate-400 max-w-md mt-1">{description}</p>
    {action && <div className="mt-4">{action}</div>}
  </div>
);
