"""Patient-level and vendor-level dataset manifests and leakage-free splitters.

NOTE: This module uses generic schema fields (``patient_id``, ``vendor``, ``phase``,
``image_path``, ``label_path``). Do NOT assume exact M&Ms CSV column names until
the real M&Ms dataset is downloaded and inspected.
"""

from __future__ import annotations

import csv
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class PatientRecord:
    """Metadata record for one cardiac phase/volume belonging to a patient."""

    patient_id: str
    vendor: str
    center: str
    phase: str
    image_path: str
    label_path: str
    phase_index: int = 0
    has_label: bool = True


def write_manifest_csv(records: Sequence[PatientRecord], out_path: Path | str) -> Path:
    """Write manifest records to CSV."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "patient_id",
        "vendor",
        "center",
        "phase",
        "image_path",
        "label_path",
        "phase_index",
        "has_label",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(asdict(rec))
    return path


def read_manifest_csv(path: Path | str) -> List[PatientRecord]:
    """Load manifest records from CSV."""
    records: List[PatientRecord] = []
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            records.append(
                PatientRecord(
                    patient_id=row["patient_id"],
                    vendor=row["vendor"],
                    center=row.get("center", ""),
                    phase=row.get("phase", ""),
                    image_path=row["image_path"],
                    label_path=row.get("label_path", ""),
                    phase_index=int(row.get("phase_index", 0)),
                    has_label=str(row.get("has_label", "True")).lower() == "true",
                )
            )
    return records


def verify_manifest_files(records: Sequence[PatientRecord]) -> List[str]:
    """Return a list of integrity errors (missing files, empty IDs/vendors)."""
    errors: List[str] = []
    for i, rec in enumerate(records):
        if not rec.patient_id.strip():
            errors.append(f"Row {i}: empty patient_id")
        if not rec.vendor.strip():
            errors.append(f"Row {i}: empty vendor")
        if not Path(rec.image_path).is_file():
            errors.append(f"Row {i} ({rec.patient_id}): missing image_path {rec.image_path}")
        if rec.has_label and (not rec.label_path or not Path(rec.label_path).is_file()):
            errors.append(f"Row {i} ({rec.patient_id}): missing label_path {rec.label_path}")
    return errors


def assert_no_patient_or_vendor_leakage(
    splits: Dict[str, Sequence[PatientRecord]],
    held_out_vendor: str,
) -> None:
    """Strictly verify zero patient overlap across splits and zero vendor leakage."""
    train_pts = {r.patient_id for r in splits.get("source_train", [])}
    val_pts = {r.patient_id for r in splits.get("source_val", [])}
    target_pts = {r.patient_id for r in splits.get("target_test", [])}

    if train_pts & val_pts:
        raise AssertionError(f"Patient leakage between source_train and source_val: {train_pts & val_pts}")
    if train_pts & target_pts:
        raise AssertionError(f"Patient leakage between source_train and target_test: {train_pts & target_pts}")
    if val_pts & target_pts:
        raise AssertionError(f"Patient leakage between source_val and target_test: {val_pts & target_pts}")

    for split_name in ("source_train", "source_val"):
        vendors = {r.vendor for r in splits.get(split_name, [])}
        if held_out_vendor in vendors:
            raise AssertionError(
                f"Target vendor '{held_out_vendor}' leaked into {split_name}!"
            )

    target_vendors = {r.vendor for r in splits.get("target_test", [])}
    if target_vendors and target_vendors != {held_out_vendor}:
        raise AssertionError(
            f"target_test contains unexpected vendors {target_vendors} (expected only {held_out_vendor})"
        )


def create_leave_one_vendor_out_splits(
    records: Sequence[PatientRecord],
    target_vendor: str,
    val_fraction: float = 0.2,
    seed: int = 42,
    require_labeled_source: bool = True,
) -> Dict[str, List[PatientRecord]]:
    """Split records strictly by patient_id into source_train, source_val, and target_test."""
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")

    target_records = [r for r in records if r.vendor == target_vendor]
    source_records = [
        r
        for r in records
        if r.vendor != target_vendor and (not require_labeled_source or r.has_label)
    ]

    source_patients = sorted({r.patient_id for r in source_records})
    if len(source_patients) < 2:
        raise ValueError(
            f"Need at least 2 source patients to form train/val splits; got {len(source_patients)}"
        )

    rng = random.Random(seed)
    rng.shuffle(source_patients)

    n_val = max(1, int(round(len(source_patients) * val_fraction)))
    if n_val >= len(source_patients):
        n_val = len(source_patients) - 1

    val_patient_set = set(source_patients[:n_val])
    train_patient_set = set(source_patients[n_val:])

    splits = {
        "source_train": [r for r in source_records if r.patient_id in train_patient_set],
        "source_val": [r for r in source_records if r.patient_id in val_patient_set],
        "target_test": target_records,
    }
    assert_no_patient_or_vendor_leakage(splits, held_out_vendor=target_vendor)
    return splits


def create_random_patient_splits(
    records: Sequence[PatientRecord],
    test_fraction: float = 0.20,
    val_fraction_of_train_pool: float = 0.10,
    seed: int = 42,
    require_labeled: bool = True,
) -> Dict[str, List[PatientRecord]]:
    """Split labeled records at patient level into 72% train / 8% val / 20% test.

    Preserves scanner vendor representation by stratifying per vendor across patients.
    Ensures zero patient overlap across train, val, and test splits.
    """
    filtered = [r for r in records if (not require_labeled or r.has_label)]
    by_vendor_patients: Dict[str, List[str]] = {}
    patient_vendor: Dict[str, str] = {}

    for rec in filtered:
        if rec.patient_id not in patient_vendor:
            patient_vendor[rec.patient_id] = rec.vendor
            by_vendor_patients.setdefault(rec.vendor, []).append(rec.patient_id)

    rng = random.Random(seed)
    train_pts, val_pts, test_pts = set(), set(), set()

    for vendor in sorted(by_vendor_patients.keys()):
        pts = sorted(by_vendor_patients[vendor])
        rng.shuffle(pts)
        n = len(pts)
        n_test = max(1, int(round(n * test_fraction))) if n >= 3 else 0
        test_slice = pts[:n_test]
        pool = pts[n_test:]
        n_val = max(1, int(round(len(pool) * val_fraction_of_train_pool))) if len(pool) >= 2 else 0
        val_slice = pool[:n_val]
        train_slice = pool[n_val:]

        test_pts.update(test_slice)
        val_pts.update(val_slice)
        train_pts.update(train_slice)

    if (train_pts & val_pts) or (train_pts & test_pts) or (val_pts & test_pts):
        raise AssertionError("Patient overlap detected in random patient splits.")

    return {
        "train": [r for r in filtered if r.patient_id in train_pts],
        "val": [r for r in filtered if r.patient_id in val_pts],
        "test": [r for r in filtered if r.patient_id in test_pts],
    }
