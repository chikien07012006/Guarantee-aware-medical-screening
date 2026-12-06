import csv
import shutil
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import torch
import yaml
from PIL import Image
from torch.utils.data import SequentialSampler, WeightedRandomSampler

if find_spec("src.data.loaders") is None:
    raise unittest.SkipTest("optional official ISIC pipeline is unavailable in this checkout")

from src.data.loaders import make_loaders, seed_everything
from src.data.manifest import freeze_manifest, read_json, verify_manifest
from src.data.splits import SPLITS, split_summary
from src.reproducibility import record_run, verify_run


class ISICFixture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.images = root / "train"
        self.images.mkdir()
        self.metadata = root / "metadata.csv"
        self.duplicates = root / "duplicates.csv"
        self.directory = root / "v1"
        self.rows = []
        for index in range(48):
            self.add_image(index, index, int(index < 12))
        self.add_image(48, 0, 1)
        self.write_metadata()
        self.duplicates.write_text("image_name_1,image_name_2\n", encoding="utf-8")
        self.config = {
            "seed": 42,
            "deterministic": True,
            "data": {
                "metadata": str(self.metadata),
                "duplicates": str(self.duplicates),
                "image_dir": str(self.images),
                "manifest_dir": str(self.directory),
                "split_seed": 42,
                "split_fractions": dict(zip(SPLITS, (0.50, 0.10, 0.20, 0.20))),
            },
            "loader": {
                "batch_size": 8, "num_workers": 0, "image_size": 16,
                "sampler": "inverse_frequency", "augment": True,
            },
            "calibration": {"alpha": 0.05, "delta": 0.05, "sweep_fractions": [0.25, 0.5, 1.0]},
        }

    def add_image(self, index, patient, label):
        image_id = f"img_{index:03d}"
        self.rows.append((image_id, f"patient_{patient:03d}", f"lesion_{index:03d}", label))
        image = Image.new("RGB", (18, 16), (5 * index % 256, index * 13 % 256, index))
        image.paste((255, 10, 30), (0, 0, 9, 8))
        image.save(self.images / f"{image_id}.jpg")

    def write_metadata(self):
        with self.metadata.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(("image_name", "patient_id", "lesion_id", "target"))
            writer.writerows(self.rows)

    def test_split_is_disjoint_and_independent_of_metadata_order(self):
        freeze_manifest(self.config, self.directory)
        rows, audit = verify_manifest(self.directory, config=self.config, require_images=True)
        self.assertEqual(sum(entry["patients"] for entry in audit["split_counts"].values()), 48)
        splits = read_json(self.directory / "patients.json")
        self.assertEqual(sum(map(len, splits.values())), len(set().union(*map(set, splits.values()))))
        self.assertEqual(rows[0]["split"], rows[-1]["split"])
        with self.assertRaisesRegex(FileExistsError, "already exists"):
            freeze_manifest(self.config, self.directory)
        self.rows.reverse()
        self.write_metadata()
        repeat = self.directory.with_name("repeat")
        freeze_manifest(self.config, repeat)
        self.assertEqual((repeat / "manifest.csv").read_bytes(),
                         (self.directory / "manifest.csv").read_bytes())
        rows[-1]["split"] = next(split for split in SPLITS if split != rows[0]["split"])
        with self.assertRaisesRegex(ValueError, "overlaps splits"):
            split_summary(rows)

    def test_duplicate_missing_and_corrupt_images_are_audited(self):
        self.add_image(49, 0, 1)
        self.add_image(50, 1, 1)
        self.write_metadata()
        self.duplicates.write_text("image_name_1,image_name_2\nimg_000,img_049\n",
                                   encoding="utf-8")
        shutil.copyfile(self.images / "img_000.jpg", self.images / "img_048.jpg")
        (self.images / "img_050.jpg").write_bytes(b"broken")
        (self.images / "img_001.jpg").unlink()
        with self.assertRaisesRegex(ValueError, "2 missing or unreadable"):
            freeze_manifest(self.config, self.directory)
        self.assertFalse(self.directory.exists())
        audit = freeze_manifest(self.config, self.directory, exclude_invalid=True)
        self.assertEqual(audit["duplicate_replacements"], {"img_048": "img_000",
                                                           "img_049": "img_000"})
        self.assertEqual(audit["invalid_images_excluded"], {"img_001": "missing",
                                                          "img_050": "unreadable_jpeg"})
        rows, _ = verify_manifest(self.directory, require_images=True)
        self.assertEqual(len(rows), 47)
        self.assertEqual(len({row["sha256"] for row in rows}), 47)

    def test_bad_metadata_and_metadata_preview(self):
        self.duplicates.write_text("image_name_1,image_name_2\nimg_000,img_001\n",
                                   encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "disagree on patient or label"):
            freeze_manifest(self.config, self.directory, metadata_only=True)
        self.duplicates.write_text("image_name_1,image_name_2\n", encoding="utf-8")
        freeze_manifest(self.config, self.directory, metadata_only=True)
        with self.assertRaisesRegex(ValueError, "metadata preview"):
            make_loaders(self.config)

    def test_nested_sweep_preserves_other_splits(self):
        freeze_manifest(self.config, self.directory)
        sweep = read_json(self.directory / "calibration_sweep.json")
        for smaller, larger in zip(sweep, sweep[1:]):
            self.assertLessEqual(set(smaller["patient_ids"]), set(larger["patient_ids"]))
        all_data = make_loaders(self.config)
        subset = make_loaders(self.config, calibration_fraction=0.25)
        for split in ("train", "val", "test"):
            self.assertEqual(all_data[split].dataset.rows, subset[split].dataset.rows)
        self.assertEqual({row["patient_id"] for row in subset["calibration"].dataset.rows},
                         set(sweep[0]["patient_ids"]))

    def test_loader_detects_image_changes_after_freezing(self):
        freeze_manifest(self.config, self.directory)
        dataset = make_loaders(self.config)["test"].dataset
        image = self.images / dataset.rows[0]["image_path"]
        image.write_bytes(image.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "JPEG checksum differs"):
            dataset[0]

    def test_train_sampler_and_seeded_transforms(self):
        freeze_manifest(self.config, self.directory)
        self.config["loader"]["num_workers"] = 2
        seed_everything(self.config["seed"])
        loaders = make_loaders(self.config)
        sampler = loaders["train"].sampler
        self.assertIsInstance(sampler, WeightedRandomSampler)
        rows = loaders["train"].dataset.rows
        class_weight = {label: sum(weight.item() for row, weight in zip(rows, sampler.weights)
                                   if row["label"] == label) for label in (0, 1)}
        self.assertAlmostEqual(class_weight[0], class_weight[1])
        for split in ("val", "calibration", "test"):
            loader = loaders[split]
            self.assertIsInstance(loader.sampler, SequentialSampler)
            self.assertTrue(torch.equal(loader.dataset[0]["image"], loader.dataset[0]["image"]))

        original = next(iter(loaders["train"]))
        seed_everything(self.config["seed"])
        repeat = next(iter(make_loaders(self.config)["train"]))
        self.assertEqual(original["image_id"], repeat["image_id"])
        self.assertEqual(original["image"].shape, (8, 3, 16, 16))
        self.assertTrue(torch.equal(original["image"], repeat["image"]))
        self.assertEqual(original["label"].dtype, torch.float32)

    def test_run_manifest_captures_and_checks_artifacts(self):
        freeze_manifest(self.config, self.directory)
        config = self.directory.parent / "config.yaml"
        config.write_text(yaml.safe_dump(self.config), encoding="utf-8")
        output = self.directory.parent / "run"
        invoked = [sys.executable, "-c", "print('loader test')"]
        self.assertEqual(record_run(config, output, invoked), 0)
        record = read_json(output / "run.json")
        self.assertEqual(record["status"], "succeeded")
        self.assertEqual(record["calibration"]["minimum_independent_positives"], 59)
        self.assertTrue(record["git"]["commit"])
        self.assertEqual((output / "console.log").read_text(), "loader test\n")
        verify_run(output)
        (output / "console.log").write_text("modified", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing, changed, or unregistered"):
            verify_run(output)
