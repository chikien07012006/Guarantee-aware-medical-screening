import argparse
import math
import os
import platform
import resource
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from .data.config import load_config
from .data.isic import file_sha256
from .data.manifest import read_json, verify_manifest, write_json


def git_output(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def code_provenance() -> dict:
    root = Path(git_output("rev-parse", "--show-toplevel"))
    names = subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard",
         "--", "src", "configs", "requirements.txt"],
        text=True,
    ).split("\0")
    return {
        "commit": git_output("rev-parse", "HEAD"),
        "dirty": bool(git_output("status", "--porcelain")),
        "code_sha256": {name: file_sha256(root / name) for name in sorted(set(names))
                        if name and (root / name).is_file()},
    }


def artifact_checksums(run_dir: Path) -> dict:
    reserved = {run_dir / "run.json", run_dir / ".run.json.tmp"}
    return {
        path.relative_to(run_dir).as_posix(): file_sha256(path)
        for path in sorted(run_dir.rglob("*"))
        if path.is_file() and path not in reserved
    }


def save_run(run_dir: Path, record: dict) -> None:
    temp = run_dir / ".run.json.tmp"
    write_json(temp, record)
    temp.replace(run_dir / "run.json")


def record_run(config_path: Path, run_dir: Path, command: list[str]) -> int:
    config = load_config(config_path)
    manifest = Path(config["data"]["manifest_dir"])
    _, audit = verify_manifest(manifest, config=config, require_images=True)
    dataset_files = {**audit["artifact_sha256"], "audit.json": file_sha256(manifest / "audit.json")}
    calibration = config["calibration"]
    alpha, delta = (float(calibration[key]) for key in ("alpha", "delta"))
    if not (0 < alpha < 1 and 0 < delta < 1):
        raise ValueError("Calibration alpha and delta must be in (0, 1)")
    git = code_provenance()
    run_dir.mkdir(parents=True)
    snapshot = run_dir / "config.yaml"
    shutil.copyfile(config_path, snapshot)
    for name in ("patients.json", "calibration_sweep.json"):
        shutil.copyfile(manifest / name, run_dir / name)

    record = {
        "schema_version": 1,
        "status": "running",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "working_directory": str(Path.cwd()),
        "git": git,
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {dist.metadata["Name"]: dist.version for dist in metadata.distributions()
                     if dist.metadata["Name"]},
        "config_sha256": file_sha256(snapshot),
        "seed": config["seed"],
        "deterministic": config["deterministic"],
        "dataset": {
            "version": audit["manifest_version"],
            "directory": str(manifest),
            "split_seed": audit["split_seed"],
            "split_counts": audit["split_counts"],
            "file_sha256": dataset_files,
        },
        "calibration": {
            "alpha": alpha,
            "delta": delta,
            "full_split_positive_images": audit["split_counts"]["calibration"]["positive_images"],
            "full_split_positive_patients": audit["split_counts"]["calibration"]["positive_patients"],
            "minimum_independent_positives": math.ceil(math.log(delta) / math.log1p(-alpha)),
        },
    }
    save_run(run_dir, record)
    initial_usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    start = time.perf_counter()
    environment = os.environ.copy()
    environment["SCREENING_RUN_DIR"] = str(run_dir.resolve())
    environment["SCREENING_CONFIG"] = str(snapshot.resolve())
    environment["PYTHONHASHSEED"] = str(config["seed"] % (2 ** 32))
    environment["PYTHONUNBUFFERED"] = "1"
    if config["deterministic"]:
        environment.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with (run_dir / "console.log").open("w", encoding="utf-8") as log:
        try:
            result = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
            returncode = result.returncode
        except KeyboardInterrupt:
            returncode = 130
        except OSError as error:
            print(error, file=log)
            returncode = 1
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    record.update({
        "status": "succeeded" if returncode == 0 else "failed",
        "returncode": returncode,
        "resource_use": {
            "wall_seconds": time.perf_counter() - start,
            "child_cpu_seconds": ((usage.ru_utime - initial_usage.ru_utime)
                                  + (usage.ru_stime - initial_usage.ru_stime)),
            "child_peak_rss_bytes": usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
        },
        "artifact_sha256": artifact_checksums(run_dir),
    })
    calibration_result = run_dir / "calibration_result.json"
    if calibration_result.is_file():
        try:
            reported = read_json(calibration_result)
            record["calibration"]["result"] = {
                key: reported[key] for key in ("calibration_positives", "alpha_eff", "threshold")
            }
        except (KeyError, TypeError, ValueError, OSError):
            record["status"] = "failed"
            record["error"] = "Invalid calibration_result.json"
            returncode = returncode or 1
            record["returncode"] = returncode
    save_run(run_dir, record)
    return returncode


def verify_run(run_dir: Path, manifest_dir: Path | None = None) -> None:
    record = read_json(run_dir / "run.json")
    if record["schema_version"] != 1 or record["status"] == "running":
        raise ValueError(f"{run_dir} has an unsupported or unfinished run manifest")
    if artifact_checksums(run_dir) != record["artifact_sha256"]:
        raise ValueError(f"An artifact in {run_dir} is missing, changed, or unregistered")
    if record["artifact_sha256"]["config.yaml"] != record["config_sha256"]:
        raise ValueError(f"Config snapshot disagrees with {run_dir / 'run.json'}")
    config = load_config(run_dir / "config.yaml")
    directory = manifest_dir
    if directory is None:
        directory = Path(record["working_directory"]) / config["data"]["manifest_dir"]
    for name, digest in record["dataset"]["file_sha256"].items():
        if file_sha256(directory / name) != digest:
            raise ValueError(f"Frozen dataset file {name} changed since {run_dir} ran")


def main() -> None:
    parser = argparse.ArgumentParser(description="Record and verify a reproducible experiment.")
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser("run")
    run.add_argument("--config", type=Path, default=Path("configs/isic2020.yaml"))
    run.add_argument("--run-dir", type=Path, required=True)
    run.add_argument("command", nargs=argparse.REMAINDER)
    verify = actions.add_parser("verify")
    verify.add_argument("run_dir", type=Path)
    verify.add_argument("--manifest-dir", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "verify":
            verify_run(args.run_dir, args.manifest_dir)
            print(f"Verified artifacts in {args.run_dir}")
        else:
            command = args.command[1:] if args.command[:1] == ["--"] else args.command
            if not command:
                run.error("supply a command after --")
            print(f"Recording {args.run_dir}. Child output goes to console.log.", flush=True)
            returncode = record_run(args.config, args.run_dir, command)
            print(f"Run exited with {returncode}. Manifest at {args.run_dir / 'run.json'}")
            raise SystemExit(returncode if returncode >= 0 else 128 - returncode)
    except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
