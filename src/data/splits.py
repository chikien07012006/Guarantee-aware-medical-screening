import math
import random
from collections import defaultdict

SPLITS = ("train", "val", "calibration", "test")


def patient_labels(rows: list[dict]) -> dict[str, int]:
    labels = defaultdict(int)
    for row in rows:
        patient = row["patient_id"]
        labels[patient] = max(labels[patient], int(row["label"]))
    return dict(labels)


def assign_patients(labels: dict[str, int], fractions: dict, seed: int) -> dict[str, str]:
    if set(fractions) != set(SPLITS):
        raise ValueError(f"Split fractions must name {', '.join(SPLITS)}")
    ratios = [float(fractions[name]) for name in SPLITS]
    if any(not 0 < ratio < 1 for ratio in ratios) or not math.isclose(sum(ratios), 1):
        raise ValueError("Split fractions must be positive and sum to one")

    rng = random.Random(seed)
    assignments = {}
    for label in (0, 1):
        patients = sorted(patient for patient in labels if labels[patient] == label)
        rng.shuffle(patients)
        quotas = [ratio * len(patients) for ratio in ratios]
        sizes = [math.floor(quota) for quota in quotas]
        by_remainder = sorted(range(len(SPLITS)), key=lambda i: -(quotas[i] - sizes[i]))
        for i in by_remainder[:len(patients) - sum(sizes)]:
            sizes[i] += 1
        start = 0
        for split, size in zip(SPLITS, sizes):
            assignments.update(dict.fromkeys(patients[start:start + size], split))
            start += size
    return assignments


def class_counts(rows: list[dict]) -> dict:
    labels = patient_labels(rows)
    images_positive = sum(int(row["label"]) for row in rows)
    patients_positive = sum(labels.values())
    return {
        "images": len(rows),
        "positive_images": images_positive,
        "negative_images": len(rows) - images_positive,
        "patients": len(labels),
        "positive_patients": patients_positive,
        "negative_patients": len(labels) - patients_positive,
    }


def split_summary(rows: list[dict]) -> tuple[dict, dict]:
    image_ids = set()
    hashes = set()
    patient_splits = {}
    lesion_patients = {}
    grouped = {split: [] for split in SPLITS}
    for row in rows:
        image, patient, lesion, split = (
            row["image_id"], row["patient_id"], row["lesion_id"], row["split"]
        )
        if not image or not patient or not lesion:
            raise ValueError("Split manifest has an empty image, patient, or lesion ID")
        if split not in grouped or str(row["label"]) not in {"0", "1"}:
            raise ValueError(f"Invalid split or label for {image}")
        if image in image_ids:
            raise ValueError(f"Image {image} occurs more than once")
        image_ids.add(image)
        digest = row["sha256"]
        if digest and digest in hashes:
            raise ValueError(f"Image {image} has duplicate file content")
        if digest:
            hashes.add(digest)
        if patient_splits.setdefault(patient, split) != split:
            raise ValueError(f"Patient {patient} overlaps splits")
        if lesion_patients.setdefault(lesion, patient) != patient:
            raise ValueError(f"Lesion {lesion} has conflicting patient IDs")
        grouped[split].append(row)

    counts = {split: class_counts(group) for split, group in grouped.items()}
    for split, count in counts.items():
        if not count["patients"]:
            raise ValueError(f"The {split} split has no patients")
    patients = {split: sorted(patient_labels(group)) for split, group in grouped.items()}
    return counts, patients


def calibration_sweep(rows: list[dict], fractions: list[float], seed: int) -> list[dict]:
    if not fractions or any(not 0 < fraction <= 1 for fraction in fractions):
        raise ValueError("Calibration sweep fractions must be in (0, 1]")
    if len(fractions) != len(set(fractions)):
        raise ValueError("Calibration sweep fractions must be unique")

    calibration = [row for row in rows if row["split"] == "calibration"]
    labels = patient_labels(calibration)
    rng = random.Random(seed)
    strata = [sorted(patient for patient in labels if labels[patient] == label)
              for label in (0, 1)]
    for stratum in strata:
        rng.shuffle(stratum)
    entries = []
    for fraction in sorted(fractions):
        selected = {
            patient
            for stratum in strata
            for patient in stratum[:math.ceil(fraction * len(stratum))]
        }
        entries.append({
            "fraction": fraction,
            "patient_ids": sorted(selected),
            "counts": class_counts([row for row in calibration if row["patient_id"] in selected]),
        })
    return entries
