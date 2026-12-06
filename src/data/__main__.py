import argparse
import json
from pathlib import Path

from .config import load_config
from .manifest import freeze_manifest, verify_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze or verify an ISIC 2020 patient manifest.")
    parser.add_argument("--config", type=Path, default=Path("configs/isic2020.yaml"))
    parser.add_argument("--manifest-dir", type=Path)
    commands = parser.add_subparsers(dest="action", required=True)
    freeze = commands.add_parser("freeze")
    verification = freeze.add_mutually_exclusive_group()
    verification.add_argument("--metadata-only", action="store_true")
    verification.add_argument("--exclude-invalid", action="store_true")
    freeze.add_argument("--workers", type=int, default=4)
    verify = commands.add_parser("verify")
    verify.add_argument("--require-images", action="store_true")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        directory = args.manifest_dir or Path(config["data"]["manifest_dir"])
        if args.action == "freeze":
            if args.metadata_only and args.manifest_dir is None:
                directory = directory.with_name(f"{directory.name}-metadata")
            audit = freeze_manifest(config, directory, metadata_only=args.metadata_only,
                                    exclude_invalid=args.exclude_invalid, workers=args.workers)
        else:
            _, audit = verify_manifest(directory, config=config, require_images=args.require_images)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps({"directory": str(directory), "images_verified": audit["images_verified"],
                      "split_counts": audit["split_counts"]}, indent=2))


if __name__ == "__main__":
    main()
