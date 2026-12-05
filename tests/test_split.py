from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.split import SPLITS, check_no_leakage, make_split, patient_split, split_counts

CSV = Path(__file__).resolve().parents[1] / "data/isic2020/train-metadata.csv"


def synthetic(n_patients=600, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_patients):
        n_img = int(rng.integers(2, 40))
        pos_patient = rng.random() < 0.2
        for i in range(n_img):
            rows.append((f"IMG_{p}_{i}", f"IP_{p}", int(pos_patient and rng.random() < 0.3)))
    return pd.DataFrame(rows, columns=["isic_id", "patient_id", "target"])


def test_no_leakage_and_full_coverage():
    df = synthetic()
    split = patient_split(df, seed=1)
    check_no_leakage(split)
    assert sorted(sum(split.values(), [])) == sorted(df.patient_id.unique())
    # every image lands in exactly one split
    assert sum(split_counts(df, split)[s]["images"] for s in SPLITS) == len(df)


def test_leakage_detector_fires():
    with pytest.raises(AssertionError):
        check_no_leakage({"train": ["a", "b"], "cal": ["b"], "val": [], "test": []})
    with pytest.raises(AssertionError):
        check_no_leakage({"train": ["a", "a"], "cal": [], "val": [], "test": []})


def test_deterministic_and_seed_sensitive_and_row_order_invariant():
    df = synthetic()
    assert patient_split(df, 3) == patient_split(df, 3)
    assert patient_split(df, 3) == patient_split(df.sample(frac=1, random_state=0), 3)
    assert patient_split(df, 3) != patient_split(df, 4)


def test_fractions_by_patient_and_stratified_positives():
    df = synthetic()
    split = patient_split(df, 0)
    n = df.patient_id.nunique()
    for name, frac in {"train": .5, "val": .1, "cal": .2, "test": .2}.items():
        assert abs(len(split[name]) / n - frac) < 0.01
    counts = split_counts(df, split)
    assert all(counts[s]["positives"] > 0 for s in SPLITS)


def test_too_few_calibration_positives_raises():
    df = synthetic(n_patients=600)
    df["target"] = 0
    df.loc[df.index[:30], "target"] = 1            # only 30 positives overall
    with pytest.raises(ValueError, match="need >= 59"):
        make_split(df, seed=0)


def test_minimum_counts_positive_patients_not_images():
    """Many positive images from few patients must not pass the >= 59 rule."""
    df = synthetic(n_patients=600)
    df["target"] = 0
    pos_patients = sorted(df.patient_id.unique())[:150]           # ~30 land in cal
    df.loc[df.patient_id.isin(pos_patients), "target"] = 1        # but with many images each
    split = patient_split(df, 0)
    c = split_counts(df, split)["cal"]
    assert c["positives"] >= 59 > c["positive_patients"]
    with pytest.raises(ValueError, match="calibration patients with a positive"):
        make_split(df, seed=0)


@pytest.mark.skipif(not CSV.exists(), reason="ISIC 2020 data not downloaded")
@pytest.mark.parametrize("seed", range(20))
def test_real_isic_split(seed):
    df = pd.read_csv(CSV)
    split, counts = make_split(df, seed)
    assert counts["cal"]["positive_patients"] >= 59
    if seed == 0:
        assert counts["cal"]["positive_patients"] == 85 and counts["cal"]["positives"] == 117   # split v1
    assert sum(c["images"] for c in counts.values()) == len(df) == 33126
    assert sum(c["positives"] for c in counts.values()) == 584
