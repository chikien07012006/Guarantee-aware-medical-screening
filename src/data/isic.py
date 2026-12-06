import csv
import hashlib
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

from PIL import Image

FIELDS = ("image_id", "patient_id", "lesion_id", "label", "image_path", "split", "sha256")
DEMOGRAPHICS = ("sex", "age_approx", "anatom_site_general_challenge")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path, fields: tuple[str, ...]) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = set(fields) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} is missing columns {', '.join(sorted(missing))}")
        return list(reader)


def load_metadata(path: Path) -> tuple[dict[str, dict], dict]:
    images = {}
    missing_demographics = dict.fromkeys(DEMOGRAPHICS, 0)
    for line, raw in enumerate(read_csv(path, ("image_name", "patient_id", "lesion_id", "target")), 2):
        image, patient, lesion, target = (
            (raw[key] or "").strip() for key in ("image_name", "patient_id", "lesion_id", "target")
        )
        if not re.fullmatch(r"[A-Za-z0-9_-]+", image) or not patient or not lesion:
            raise ValueError(f"Invalid image, patient or lesion ID at {path}:{line}")
        if image in images:
            raise ValueError(f"Duplicate metadata row for {image}")
        if target not in {"0", "1"}:
            raise ValueError(f"Expected binary target for {image}")
        diagnosis = (raw.get("diagnosis") or "").strip().lower()
        status = (raw.get("benign_malignant") or "").strip().lower()
        if diagnosis and (diagnosis == "melanoma") != (target == "1"):
            raise ValueError(f"Diagnosis disagrees with target for {image}")
        if status and status != ("malignant" if target == "1" else "benign"):
            raise ValueError(f"Benign/malignant status disagrees with target for {image}")
        images[image] = {
            "image_id": image,
            "patient_id": patient,
            "lesion_id": lesion,
            "label": int(target),
            "image_path": f"{image}.jpg",
            "sha256": "",
        }
        for key in DEMOGRAPHICS:
            if not (raw.get(key) or "").strip():
                missing_demographics[key] += 1
    return images, missing_demographics


def inspect_jpeg(path: Path) -> tuple[str, str]:
    try:
        content = path.read_bytes()
        with Image.open(BytesIO(content), formats=("JPEG",)) as image:
            image.load()
    except FileNotFoundError:
        return "", "missing"
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return "", "unreadable_jpeg"
    return hashlib.sha256(content).hexdigest(), ""


def audit_images(
    images: dict[str, dict], duplicate_csv: Path, image_dir: Path | None, workers: int,
    exclude_invalid: bool,
) -> tuple[list[dict], dict]:
    pairs = read_csv(duplicate_csv, ("image_name_1", "image_name_2"))
    parents = dict(zip(images, images))

    def representative(image: str) -> str:
        while image != parents[image]:
            parents[image] = parents[parents[image]]
            image = parents[image]
        return image

    def merge(left: str, right: str) -> None:
        lhs, rhs = images[left], images[right]
        if (lhs["patient_id"], lhs["label"]) != (rhs["patient_id"], rhs["label"]):
            raise ValueError(f"Duplicate images {left} and {right} disagree on patient or label")
        first, second = sorted((representative(left), representative(right)))
        parents[second] = first

    for pair in pairs:
        left, right = ((pair[key] or "").strip() for key in ("image_name_1", "image_name_2"))
        if left not in images or right not in images or left == right:
            raise ValueError(f"Invalid duplicate pair {left!r}, {right!r} in {duplicate_csv}")
        merge(left, right)

    image_ids = sorted(images)
    invalid = {}
    by_checksum = {}
    exact_duplicate_matches = 0
    if image_dir is not None:
        if not image_dir.is_dir():
            raise ValueError(f"JPEG directory {image_dir} does not exist")
        with ThreadPoolExecutor(max_workers=workers) as executor:
            checks = executor.map(inspect_jpeg, (image_dir / images[key]["image_path"]
                                                 for key in image_ids))
            for key, (checksum, error) in zip(image_ids, checks):
                if error:
                    invalid[key] = error
                    continue
                images[key]["sha256"] = checksum
                original = by_checksum.setdefault(checksum, key)
                if key != original:
                    exact_duplicate_matches += 1
                    merge(original, key)

    if invalid and not exclude_invalid:
        preview = ", ".join(f"{key} ({error})" for key, error in list(invalid.items())[:5])
        raise ValueError(f"Found {len(invalid)} missing or unreadable JPEGs: {preview}")

    groups = defaultdict(list)
    for key in image_ids:
        if key not in invalid:
            groups[representative(key)].append(key)
    kept, removed = [], {}
    for keys in groups.values():
        survivor, *duplicates = keys
        kept.append(images[survivor])
        removed.update(dict.fromkeys(duplicates, survivor))
    audit = {
        "images_verified": image_dir is not None,
        "official_duplicate_pairs": len(pairs),
        "exact_file_duplicate_matches": exact_duplicate_matches if image_dir is not None else None,
        "duplicate_images_excluded": len(removed),
        "duplicate_replacements": removed,
        "invalid_images_excluded": invalid,
    }
    return sorted(kept, key=lambda row: row["image_id"]), audit
