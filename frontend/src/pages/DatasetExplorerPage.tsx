import React, { useMemo, useState } from "react";
import { AlertTriangle, Database, FolderOpen } from "lucide-react";
import { useApp } from "../context/AppContext";
import { StatusBadge } from "../components/StatusBadge";
import { EmptyState } from "../components/EmptyState";

const FALLBACK_DATASETS = [
  {
    id: "mnms",
    name: "M&Ms — Multi-Centre, Multi-Vendor & Multi-Disease Cardiac MRI",
    status: "unavailable" as const,
    local_dir: "/home/sharath_sachin_s/projects/MedSAM-TTA/research_data/raw/mnms",
    nifti_count: 0,
    patient_count: 0,
    vendors: [] as string[],
    centers: [] as string[],
    splits: {} as Record<string, number>,
    instructions:
      "Register at https://www.ub.edu/mnms/ and extract NIfTI volumes into raw/mnms/.",
    patients: [],
  },
  {
    id: "mnms2",
    name: "M&Ms-2 — Multi-Disease, Multi-View & Multi-Center Cardiac MRI",
    status: "unavailable" as const,
    local_dir: "/home/sharath_sachin_s/projects/MedSAM-TTA/research_data/raw/mnms2",
    nifti_count: 0,
    patient_count: 0,
    vendors: [] as string[],
    centers: [] as string[],
    splits: {} as Record<string, number>,
    instructions:
      "Future extension dataset. Register at https://www.ub.edu/mnms-2/ when ready.",
    patients: [],
  },
  {
    id: "prostate",
    name: "Multi-Site Prostate MRI (Cross-Centre Benchmark)",
    status: "unavailable" as const,
    local_dir: "/home/sharath_sachin_s/projects/MedSAM-TTA/research_data/raw/prostate",
    nifti_count: 0,
    patient_count: 0,
    vendors: [] as string[],
    centers: [] as string[],
    splits: {} as Record<string, number>,
    instructions:
      "Future extension dataset. Place multi-site prostate NIfTI volumes under raw/prostate/.",
    patients: [],
  },
];

export const DatasetExplorerPage: React.FC = () => {
  const { datasetsData } = useApp();
  const datasets = datasetsData?.datasets ?? FALLBACK_DATASETS;

  const [selectedId, setSelectedId] = useState("prostate");
  const [vendorFilter, setVendorFilter] = useState("ALL");
  const [centerFilter, setCenterFilter] = useState("ALL");

  const selected = useMemo(
    () => datasets.find((d) => d.id === selectedId) || datasets[0],
    [datasets, selectedId]
  );

  const filteredPatients = useMemo(() => {
    return selected.patients.filter((p) => {
      if (vendorFilter !== "ALL" && p.vendor !== vendorFilter) return false;
      if (centerFilter !== "ALL" && p.center !== centerFilter) return false;
      return true;
    });
  }, [selected.patients, vendorFilter, centerFilter]);

  return (
    <div className="space-y-6 max-w-7xl mx-auto">
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {datasets.map((ds) => (
          <button
            key={ds.id}
            type="button"
            onClick={() => {
              setSelectedId(ds.id);
              setVendorFilter("ALL");
              setCenterFilter("ALL");
            }}
            className={`text-left p-4 rounded-lg border transition-colors ${
              selected.id === ds.id
                ? "border-cyan-500 bg-cyan-500/10"
                : "border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] hover:border-slate-400 dark:hover:border-slate-600"
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 font-semibold text-sm">
                <Database className="w-4 h-4 text-cyan-400" />
                <span className="uppercase">{ds.id}</span>
              </div>
              <StatusBadge status={ds.status} />
            </div>
            <p className="text-xs text-slate-600 dark:text-slate-300 mt-2 line-clamp-2">
              {ds.name}
            </p>
            <div className="mt-3 text-[11px] text-slate-500 dark:text-slate-400 flex justify-between">
              <span>NIfTI files: {ds.nifti_count}</span>
              <span>Patients: {ds.patient_count}</span>
            </div>
          </button>
        ))}
      </div>

      {/* Selected Dataset Details */}
      <div className="p-5 rounded-lg border border-slate-200 dark:border-[#223049] bg-white dark:bg-[#0f1623] space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-bold">{selected.name}</h2>
            <p className="text-xs text-slate-500 font-mono mt-0.5 flex items-center gap-1.5">
              <FolderOpen className="w-3.5 h-3.5" />
              {selected.local_dir}
            </p>
          </div>
          <StatusBadge status={selected.status} />
        </div>

        {selected.status !== "available" && (
          <div className="p-4 rounded-md border border-amber-500/30 bg-amber-500/10 text-xs text-amber-800 dark:text-amber-200 flex items-start gap-2.5">
            <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
            <div className="space-y-1">
              <div className="font-semibold">Local Dataset Not Detected</div>
              <p>{selected.instructions}</p>
              <p className="text-[11px] opacity-90">
                Configure custom dataset paths via <code>SAFE_MEDSAM_RAW_DIR</code> or{" "}
                <code>configs/local_paths.json</code>, then run{" "}
                <code>python scripts/prepare_data.py --inspect-only</code>.
              </p>
            </div>
          </div>
        )}

        {/* Splits & Stats */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-xs">
          <div className="p-3 rounded border border-slate-200 dark:border-[#223049] bg-slate-50 dark:bg-[#151f30]">
            <div className="text-slate-500">NIfTI Volumes Detected</div>
            <div className="text-lg font-bold mt-1">{selected.nifti_count}</div>
          </div>
          <div className="p-3 rounded border border-slate-200 dark:border-[#223049] bg-slate-50 dark:bg-[#151f30]">
            <div className="text-slate-500">Scanner Vendors</div>
            <div className="text-sm font-semibold mt-1">
              {selected.vendors.length ? selected.vendors.join(", ") : "Not available"}
            </div>
          </div>
          <div className="p-3 rounded border border-slate-200 dark:border-[#223049] bg-slate-50 dark:bg-[#151f30]">
            <div className="text-slate-500">Prepared Splits</div>
            <div className="text-xs font-mono mt-1">
              {Object.keys(selected.splits).length
                ? Object.entries(selected.splits)
                    .map(([k, v]) => `${k}: ${v}`)
                    .join(" | ")
                : "Pending preparation"}
            </div>
          </div>
        </div>

        {/* Filters & Real Patient Browser */}
        <div className="flex flex-wrap items-center gap-3 pt-2">
          <label className="text-xs flex items-center gap-2">
            <span className="text-slate-500">Vendor:</span>
            <select
              value={vendorFilter}
              onChange={(e) => setVendorFilter(e.target.value)}
              className="px-2 py-1 rounded border border-slate-300 dark:border-[#223049] bg-white dark:bg-[#151f30] text-xs"
            >
              <option value="ALL">All Vendors</option>
              {selected.vendors.map((v) => (
                <option key={v} value={v}>
                  {v}
                </option>
              ))}
            </select>
          </label>
          <label className="text-xs flex items-center gap-2">
            <span className="text-slate-500">Centre:</span>
            <select
              value={centerFilter}
              onChange={(e) => setCenterFilter(e.target.value)}
              className="px-2 py-1 rounded border border-slate-300 dark:border-[#223049] bg-white dark:bg-[#151f30] text-xs"
            >
              <option value="ALL">All Centres</option>
              {selected.centers.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </label>
        </div>

        {filteredPatients.length === 0 ? (
          <EmptyState
            title="No Real Patient Records Available"
            description="Patient rows are populated strictly from downloaded NIfTI metadata and split manifests—never fabricated."
          />
        ) : (
          <div className="overflow-x-auto max-h-80">
            <table className="w-full text-xs">
              <thead className="sticky top-0 bg-slate-100 dark:bg-[#151f30]">
                <tr className="text-left text-slate-500 border-b border-slate-200 dark:border-[#223049]">
                  <th className="p-2">Patient ID</th>
                  <th className="p-2">Vendor</th>
                  <th className="p-2">Centre</th>
                  <th className="p-2">Phase</th>
                  <th className="p-2">Split</th>
                </tr>
              </thead>
              <tbody>
                {filteredPatients.map((p, idx) => (
                  <tr
                    key={`${p.patient_id}_${p.phase}_${idx}`}
                    className="border-b border-slate-100 dark:border-[#223049]/50"
                  >
                    <td className="p-2 font-mono">{p.patient_id}</td>
                    <td className="p-2">{p.vendor}</td>
                    <td className="p-2">{p.center}</td>
                    <td className="p-2">{p.phase}</td>
                    <td className="p-2">{p.split}</td>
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
