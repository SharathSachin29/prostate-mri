"""MRI preprocessing, patient/vendor split manifests, and embedding caching."""

from .embedding_cache import (
    check_storage_budget,
    estimate_embedding_cache_bytes,
    extract_and_save_embedding,
)
from .manifests import (
    PatientRecord,
    assert_no_patient_or_vendor_leakage,
    create_leave_one_vendor_out_splits,
    create_random_patient_splits,
    read_manifest_csv,
    verify_manifest_files,
    write_manifest_csv,
)
from .nifti_utils import (
    LoadedVolume,
    compute_oracle_box_from_mask,
    extract_cardiac_phase,
    load_nifti_volume,
    normalize_mri_slice,
    perturb_bounding_box,
    resize_slice_and_label,
    verify_image_label_alignment,
)

__all__ = [
    "LoadedVolume",
    "PatientRecord",
    "assert_no_patient_or_vendor_leakage",
    "check_storage_budget",
    "compute_oracle_box_from_mask",
    "create_leave_one_vendor_out_splits",
    "create_random_patient_splits",
    "estimate_embedding_cache_bytes",
    "extract_and_save_embedding",
    "extract_cardiac_phase",
    "load_nifti_volume",
    "normalize_mri_slice",
    "perturb_bounding_box",
    "read_manifest_csv",
    "resize_slice_and_label",
    "verify_image_label_alignment",
    "verify_manifest_files",
    "write_manifest_csv",
]
