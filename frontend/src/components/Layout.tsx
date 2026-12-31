import React, { useState } from "react";
import { NavLink, useLocation } from "react-router-dom";
import {
  Activity,
  BarChart3,
  ChevronLeft,
  ChevronRight,
  Database,
  Eye,
  GitCompare,
  History,
  LayoutDashboard,
  RefreshCw,
  Settings,
  ShieldCheck,
  Sliders,
  Sun,
  Moon,
  AlertTriangle,
} from "lucide-react";
import { useApp } from "../context/AppContext";

const NAV_ITEMS = [
  { to: "/", label: "Research Dashboard", icon: LayoutDashboard },
  { to: "/datasets", label: "Dataset Explorer", icon: Database },
  { to: "/viewer", label: "Medical Image Viewer", icon: Eye },
  { to: "/studio", label: "Segmentation Studio", icon: Sliders },
  { to: "/tta", label: "TTA Monitor", icon: Activity },
  { to: "/safety", label: "Safety Centre", icon: ShieldCheck },
  { to: "/comparison", label: "Model Comparison", icon: GitCompare },
  { to: "/analytics", label: "Research Analytics", icon: BarChart3 },
  { to: "/history", label: "Experiment History", icon: History },
  { to: "/settings", label: "Settings & Docs", icon: Settings },
];

export const Layout: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [collapsed, setCollapsed] = useState(false);
  const location = useLocation();
  const {
    theme,
    toggleTheme,
    backendOnline,
    health,
    systemInfo,
    demoMode,
    refreshAll,
    loadingStatus,
  } = useApp();

  const currentNav =
    NAV_ITEMS.find((n) => n.to === location.pathname) || NAV_ITEMS[0];

  return (
    <div className="min-h-screen flex bg-slate-100 text-slate-900 dark:bg-[#090d16] dark:text-slate-100">
      {/* Sidebar */}
      <aside
        className={`${
          collapsed ? "w-16" : "w-64"
        } shrink-0 flex flex-col border-r border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] transition-all duration-150`}
      >
        <div className="h-14 px-3 flex items-center justify-between border-b border-slate-200 dark:border-[#223049]">
          {!collapsed && (
            <div className="flex items-center gap-2 min-w-0">
              <div className="w-7 h-7 rounded bg-cyan-500/20 border border-cyan-500/40 flex items-center justify-center text-cyan-400 font-bold text-xs">
                SM
              </div>
              <div className="truncate">
                <div className="text-sm font-bold tracking-tight">SAFE-MedSAM</div>
                <div className="text-[10px] text-slate-500 dark:text-slate-400">
                  MD4 Capstone Workstation
                </div>
              </div>
            </div>
          )}
          <button
            type="button"
            onClick={() => setCollapsed((c) => !c)}
            aria-label="Toggle sidebar"
            className="p-1.5 rounded hover:bg-slate-100 dark:hover:bg-[#151f30] text-slate-500 dark:text-slate-400"
          >
            {collapsed ? <ChevronRight className="w-4 h-4" /> : <ChevronLeft className="w-4 h-4" />}
          </button>
        </div>

        <nav className="flex-1 py-3 px-2 space-y-1 overflow-y-auto">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === "/"}
              title={label}
              className={({ isActive }) =>
                `flex items-center gap-3 px-2.5 py-2 rounded-md text-xs font-medium transition-colors ${
                  isActive
                    ? "bg-cyan-500/15 text-cyan-600 dark:text-cyan-300 border border-cyan-500/30"
                    : "text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-[#151f30] hover:text-slate-900 dark:hover:text-slate-200 border border-transparent"
                }`
              }
            >
              <Icon className="w-4 h-4 shrink-0" />
              {!collapsed && <span className="truncate">{label}</span>}
            </NavLink>
          ))}
        </nav>

        {!collapsed && (
          <div className="p-3 border-t border-slate-200 dark:border-[#223049] text-[11px] text-slate-500 dark:text-slate-400 space-y-1">
            <div>Team 51 · 22AIE213</div>
            <div>Amrita Vishwa Vidyapeetham</div>
          </div>
        )}
      </aside>

      {/* Main Column */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Bar */}
        <header className="h-14 px-4 flex items-center justify-between border-b border-slate-200 dark:border-[#223049] bg-white/90 dark:bg-[#0f1623]/95 backdrop-blur-sm">
          <div className="flex items-center gap-2 text-xs">
            <span className="text-slate-500 dark:text-slate-400">SAFE-MedSAM</span>
            <span className="text-slate-400">/</span>
            <span className="font-semibold text-slate-900 dark:text-slate-100">
              {currentNav.label}
            </span>
          </div>

          <div className="flex items-center gap-2 flex-wrap">
            {demoMode && (
              <span className="px-2 py-1 rounded text-[11px] font-semibold bg-teal-500/15 text-teal-600 dark:text-teal-300 border border-teal-500/30">
                DEMONSTRATION MODE
              </span>
            )}
            <span
              className={`px-2 py-1 rounded text-[11px] font-medium border ${
                backendOnline
                  ? "bg-emerald-500/15 text-emerald-600 dark:text-emerald-300 border-emerald-500/30"
                  : "bg-rose-500/15 text-rose-500 dark:text-rose-300 border-rose-500/30"
              }`}
            >
              API: {backendOnline ? "Connected" : "Offline"}
            </span>
            <span className="hidden md:inline-flex px-2 py-1 rounded text-[11px] font-medium border border-slate-200 dark:border-[#223049] bg-slate-50 dark:bg-[#151f30] text-slate-600 dark:text-slate-300">
              GPU: {systemInfo?.gpu_name ? systemInfo.gpu_name : health?.cuda_available ? "CUDA Ready" : "Not available"}
            </span>
            <span className="hidden lg:inline-flex px-2 py-1 rounded text-[11px] font-medium border border-slate-200 dark:border-[#223049] bg-slate-50 dark:bg-[#151f30] text-slate-600 dark:text-slate-300">
              MedSAM: {health?.checkpoint_available ? "Loaded/Ready" : "Unavailable"}
            </span>

            <button
              type="button"
              onClick={() => void refreshAll()}
              disabled={loadingStatus}
              title="Refresh system status"
              className="p-1.5 rounded border border-slate-200 dark:border-[#223049] hover:bg-slate-100 dark:hover:bg-[#151f30]"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loadingStatus ? "animate-spin" : ""}`} />
            </button>
            <button
              type="button"
              onClick={toggleTheme}
              title="Toggle Dark / Light theme"
              className="p-1.5 rounded border border-slate-200 dark:border-[#223049] hover:bg-slate-100 dark:hover:bg-[#151f30]"
            >
              {theme === "dark" ? (
                <Sun className="w-3.5 h-3.5 text-amber-300" />
              ) : (
                <Moon className="w-3.5 h-3.5 text-slate-700" />
              )}
            </button>
          </div>
        </header>

        {/* Persistent Clinical Research Disclaimer */}
        <div className="px-4 py-1.5 bg-amber-500/10 border-b border-amber-500/25 text-amber-700 dark:text-amber-300 text-xs flex items-center gap-2">
          <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
          <span>Research prototype — not intended for clinical diagnosis or treatment.</span>
        </div>

        {/* Page Content */}
        <main className="flex-1 p-5 overflow-y-auto">{children}</main>
      </div>
    </div>
  );
};
