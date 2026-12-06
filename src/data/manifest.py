import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .isic import FIELDS, audit_images, file_sha256, load_metadata, read_csv
from .splits import assign_patients, calibration_sweep, class_counts, patient_labels, split_summary

ARTIFACTS = ("manifest.csv", "patients.json", "calibration_sweep.json")


def write_json(path: Path, value: dict | list) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def freeze_manifest(
    config: dict, directory: Path, *, metadata_only: bool = False,
    exclude_invalid: bool = False, workers: int = 4,
) -> dict:
    if directory.exists():
        raise FileExistsError(f"{directory} already exists. Choose another manifest version.")
    if workers < 1:
        raise ValueError("Audit workers must be at least 1")
    data = config["data"]
    metadata = Path(data["metadata"])
    duplicate_csv = Path(data["duplicates"])
    image_dir = None if metadata_only else Path(data["image_dir"])
    input_hashes = {key: file_sha256(path) for key, path in (
        ("metadata", metadata), ("duplicates", duplicate_csv)
    )}
    images, demographics = load_metadata(metadata)
    raw_counts = class_counts(list(images.values()))
    rows, audit = audit_images(images, duplicate_csv, image_dir, workers, exclude_invalid)
    seed = data["split_seed"]
    fractions = data["split_fractions"]
    assignments = assign_patients(patient_labels(rows), fractions, seed)
    for row in rows:
        row["split"] = assignments[row["patient_id"]]
    counts, patients = split_summary(rows)
    sweep_fractions = sorted(config["calibration"]["sweep_fractions"])
    sweep = calibration_sweep(rows, sweep_fractions, seed)
    audit.update({
        "schema_version": 1,
        "manifest_version": directory.name,
        "source_sha256": input_hashes,
        "raw_counts": raw_counts,
        "missing_demographics": demographics,
        "split_seed": seed,
        "split_fractions": fractions,
        "split_counts": counts,
        "sweep_fractions": sweep_fractions,
    })
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temp:
        staging = Path(temp) / directory.name
        staging.mkdir()
        with (staging / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        write_json(staging / "patients.json", patients)
        write_json(staging / "calibration_sweep.json", sweep)
        audit["artifact_sha256"] = {name: file_sha256(staging / name) for name in ARTIFACTS}
        write_json(staging / "audit.json", audit)
        staging.rename(directory)
    return audit


def verify_manifest(
    directory: Path, *, config: dict | None = None, require_images: bool = False,
) -> tuple[list[dict], dict]:
    audit = read_json(directory / "audit.json")
    if audit["schema_version"] != 1 or audit["manifest_version"] != directory.name:
        raise ValueError(f"Unsupported manifest schema or mismatched version in {directory}")
    if require_images and not audit["images_verified"]:
        raise ValueError(f"{directory} is a metadata preview. Freeze a JPEG-verified manifest first.")
    for name in ARTIFACTS:
        if file_sha256(directory / name) != audit["artifact_sha256"][name]:
            raise ValueError(f"Checksum mismatch for {directory / name}")

    rows = read_csv(directory / "manifest.csv", FIELDS)
    counts, patients = split_summary(rows)
    if counts != audit["split_counts"] or patients != read_json(directory / "patients.json"):
        raise ValueError(f"Split counts or patient IDs disagree with the manifest in {directory}")
    for row in rows:
        if row["image_path"] != f'{row["image_id"]}.jpg' or Path(row["image_path"]).name != row["image_path"]:
            raise ValueError(f"Invalid JPEG path for {row['image_id']}")
        if bool(row["sha256"]) != audit["images_verified"]:
            raise ValueError(f"Inconsistent image verification for {row['image_id']}")
        row["label"] = int(row["label"])
    expected = assign_patients(patient_labels(rows), audit["split_fractions"], audit["split_seed"])
    if any(row["split"] != expected[row["patient_id"]] for row in rows):
        raise ValueError(f"Patient assignments disagree with the recorded split seed in {directory}")
    sweep = calibration_sweep(rows, audit["sweep_fractions"], audit["split_seed"])
    if sweep != read_json(directory / "calibration_sweep.json"):
        raise ValueError(f"Calibration sweep disagrees with the recorded split in {directory}")

    if config is not None:
        data = config["data"]
        if (data["split_seed"] != audit["split_seed"]
                or data["split_fractions"] != audit["split_fractions"]
                or sorted(config["calibration"]["sweep_fractions"]) != audit["sweep_fractions"]):
            raise ValueError(f"The config disagrees with the split or sweep settings in {directory}")
        for key in ("metadata", "duplicates"):
            if file_sha256(Path(data[key])) != audit["source_sha256"][key]:
                raise ValueError(f"The source {key} CSV changed since the manifest was frozen")
    return rows, audit
