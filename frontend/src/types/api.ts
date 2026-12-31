export type AvailabilityStatus =
  | "available"
  | "unavailable"
  | "not_implemented"
  | "running"
  | "completed"
  | "failed";

export interface HealthResponse {
  status: string;
  service: string;
  timestamp_utc: string;
  checkpoint_available: boolean;
  trained_adapter_available: boolean;
  cuda_available: boolean;
}

export interface SystemInfoResponse {
  python_version: string;
  pytorch_version: string;
  cuda_available: boolean;
  cuda_version: string | null;
  gpu_name: string | null;
  gpu_total_mb: number | null;
  gpu_allocated_mb: number | null;
  gpu_free_mb: number | null;
  disk_free_gb: number | null;
  active_workspace: string;
  research_stage: string;
  disclaimer: string;
}

export interface ModelEntry {
  id: string;
  name: string;
  status: AvailabilityStatus;
  description: string;
  trainable_params?: number | null;
  total_params?: number | null;
  checkpoint_path?: string | null;
  reason?: string | null;
}

export interface ModelsResponse {
  base_checkpoint_exists: boolean;
  base_checkpoint_size_bytes: number | null;
  base_checkpoint_expected_bytes: number;
  trained_adapter_exists: boolean;
  models: ModelEntry[];
}

export interface DatasetPatientRow {
  patient_id: string;
  vendor: string;
  center: string;
  phase: string;
  split: string;
}

export interface DatasetEntry {
  id: string;
  name: string;
  status: AvailabilityStatus;
  local_dir: string;
  nifti_count: number;
  patient_count: number;
  vendors: string[];
  centers: string[];
  splits: Record<string, number>;
  instructions?: string | null;
  patients: DatasetPatientRow[];
}

export interface DatasetsResponse {
  datasets: DatasetEntry[];
}

export interface ImageMetadataResponse {
  image_id: string;
  filename: string;
  width: number;
  height: number;
  num_slices: number;
  num_phases: number;
  is_nifti: boolean;
  is_demo: boolean;
  voxel_spacing: number[] | null;
  orientation: string[] | null;
  default_box: number[] | null;
  note: string | null;
}

export interface SliceResponse {
  image_id: string;
  phase_idx: number;
  slice_idx: number;
  width: number;
  height: number;
  image_base64_png: string;
}

export type MethodId = "B0" | "B1" | "B2" | "B3" | "B4" | "B5" | "B6" | "B7" | "B8";

export interface SegmentationRequest {
  image_id: string;
  box: [number, number, number, number];
  phase_idx: number;
  slice_idx: number;
  method: MethodId;
  structure: string;
  tta_steps: number;
  tta_lr: number;
  lambda_entropy: number;
  lambda_consistency: number;
  episodic: boolean;
  allow_demo_adapter: boolean;
}

export interface SafetyDecisionSchema {
  status: "accepted" | "rejected" | "rolled_back" | "not_evaluated" | "demonstration_only";
  accepted: boolean;
  rolled_back: boolean;
  reasons: string[];
  indicators: Record<string, unknown>;
  risk_score?: number | null;
  calibration_version?: string | null;
}

export interface TTAStepMetric {
  step: number;
  total_loss: number;
  entropy_loss: number;
  consistency_loss: number;
}

export interface SegmentationResponse {
  experiment_id: string;
  status: AvailabilityStatus;
  is_demonstration: boolean;
  demonstration_label: string | null;
  method: string;
  image_id: string;
  width: number;
  height: number;
  box: number[];
  b0_mask_base64_png: string | null;
  b1_mask_base64_png: string | null;
  adapted_mask_base64_png: string | null;
  final_mask_base64_png: string | null;
  loss_history: TTAStepMetric[];
  safety_decision: SafetyDecisionSchema;
  inference_sec: number;
  adaptation_sec: number;
  gpu_memory_mb: number | null;
  trainable_params: number;
  message: string | null;
}

export interface SafetyThresholdsSchema {
  min_fg_ratio: number;
  max_fg_ratio: number;
  max_relative_fg_change: number;
  min_pre_post_dice: number;
  max_prompt_consistency_l2: number;
  max_adapter_drift: number;
  min_post_entropy: number;
  max_post_entropy: number;
}

export interface SafetyEventRecord {
  event_id: string;
  timestamp_utc: string;
  image_id: string;
  method: string;
  is_demonstration: boolean;
  decision: SafetyDecisionSchema;
}

export interface ExperimentRecordSchema {
  experiment_id: string;
  timestamp_utc: string;
  dataset: string;
  model: string;
  vendor: string;
  status: AvailabilityStatus;
  is_demonstration: boolean;
  config: Record<string, unknown>;
  metrics?: Record<string, unknown> | null;
  safety_decision?: SafetyDecisionSchema | null;
  output_files: string[];
  error_log?: string | null;
}

export interface MetricsOverviewResponse {
  training_history: Array<Record<string, number | string>>;
  benchmark_summaries: Array<{
    source: string;
    prompt_mode?: string;
    summary: Array<Record<string, unknown>>;
  }>;
  has_real_training_results: boolean;
  has_real_benchmark_results: boolean;
  note: string;
}

export interface ActivityLogEntry {
  id: string;
  timestamp: string;
  level: "info" | "warn" | "success" | "error";
  message: string;
}
