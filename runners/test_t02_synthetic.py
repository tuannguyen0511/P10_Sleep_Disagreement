"""P10 T02 completely synthetic test, never opens any real Sleep-EDFx cache."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import h5py
import lightgbm as lgb
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from sleep_splits import make_edfx_splits, canonical_subject_id  # noqa: E402
from train_lgbm import (  # noqa: E402
    train_lgbm, evaluate, predict_labels, load_split_data, validate_h5_schema,
    FEATURE_NAMES,
)


def run() -> None:
    rng = np.random.RandomState(42)
    X = rng.standard_normal((1000, 10)).astype(np.float32)
    y = rng.randint(0, 5, 1000).astype(np.int8)
    model = train_lgbm(X[:800], y[:800], X[800:], y[800:], seed=42)
    assert isinstance(model, lgb.Booster)
    labels = predict_labels(model, X[800:])
    assert labels.shape == (200,), labels.shape
    assert all(0 <= int(label) <= 4 for label in labels)
    metrics = evaluate(model, X[800:], y[800:])
    assert {"kappa", "macro_f1", "accuracy", "per_class_f1"}.issubset(metrics.keys())
    assert all(np.isfinite(metrics[k]) for k in ("kappa", "macro_f1", "accuracy"))
    print("SYNTHETIC_LIGHTGBM_1000X10_TRAIN_EVAL=PASS", flush=True)

    assert canonical_subject_id("SC4001E0-PSG") == "SC400"
    assert canonical_subject_id("SC4002E0-PSG") == "SC400"
    assert canonical_subject_id("ST7011J0-PSG") == "ST701"
    assert canonical_subject_id("ST7012J0-PSG") == "ST701"
    print("SYNTHETIC_SAME_PATIENT_TWO_NIGHTS_GROUPED=PASS", flush=True)

    with tempfile.TemporaryDirectory(prefix="p10_t02_synthetic_") as tmp:
        path = Path(tmp) / "synthetic.h5"
        keys = ([f"SC4{i:02d}{night}E0-PSG" for i in range(10) for night in (1, 2)] +
                [f"ST7{i:02d}{night}J0-PSG" for i in range(5) for night in (1, 2)])
        with h5py.File(path, "w") as h5:
            data = h5.create_group("data")
            meta = h5.create_group("meta")
            string_dtype = h5py.string_dtype(encoding="utf-8")
            meta.create_dataset("feature_names", data=np.asarray(FEATURE_NAMES, dtype=object), dtype=string_dtype)
            meta.create_dataset("epoch_sec", data=30)
            for key in keys:
                g = data.create_group(key)
                f = rng.standard_normal((10, 10)).astype(np.float32)
                f[:, :4] = 0.0  # above PSD threshold
                f[0, :4] = -5.0  # single intentionally rejected epoch
                g.create_dataset("features", data=f)
                g.create_dataset("labels", data=np.arange(10, dtype=np.int8) % 5)
        # validate_h5_schema enforces >=150 actual groups; synthetic test need only split + filters.
        split = make_edfx_splits(str(path), seed=42)
        assert sum(split["subject_counts"].values()) == 15
        assert sum(split["group_counts"].values()) == 30
        owner = {}
        for part in ("train", "val", "test"):
            for key in split[part]:
                subject = canonical_subject_id(key)
                assert subject not in owner or owner[subject] == part
                owner[subject] = part
        split2 = make_edfx_splits(str(path), seed=42)
        assert split2 == split
        with open(path.with_name("edfx_splits_s42.json"), "r", encoding="utf-8") as f:
            assert json.load(f) == split
        feats, labs = load_split_data(str(path), split["train"])
        assert feats.shape[0] == 9 * len(split["train"])
        assert labs.shape == (feats.shape[0],)
    print("SYNTHETIC_SUBJECT_SPLIT_JSON_IDEMPOTENT_AND_PSD_FILTER=PASS", flush=True)
    print("SYNTHETIC_TEST_EXIT_CODE=0", flush=True)


if __name__ == "__main__":
    run()
