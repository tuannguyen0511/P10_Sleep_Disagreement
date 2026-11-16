"""P10 T02 runner for PC-A (Sleep-EDFx only). Run: python -I .../run_t02.py.

Outputs are never silently overwritten. No PSG-IPA, HMC, CAP or EIT paths.
"""
from __future__ import annotations
# Portable T11R release runner: --root is the local project workspace.
import sys as _t11r_sys
from pathlib import Path as _t11r_Path
if "--root" in _t11r_sys.argv:
    _t11r_i = _t11r_sys.argv.index("--root")
    if _t11r_i + 1 >= len(_t11r_sys.argv):
        raise SystemExit("--root requires a path")
    _T11R_ROOT = _t11r_Path(_t11r_sys.argv[_t11r_i + 1]).expanduser().resolve()
    del _t11r_sys.argv[_t11r_i:_t11r_i + 2]
else:
    _T11R_ROOT = _t11r_Path(__file__).resolve().parents[1]
if not _T11R_ROOT.is_dir():
    raise SystemExit("T11R_WORKSPACE_ROOT_NOT_FOUND")

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

import h5py
import lightgbm as lgb
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))  # -I hides src from module search
from sleep_splits import make_edfx_splits, canonical_subject_id  # noqa: E402
from train_lgbm import (  # noqa: E402
    validate_h5_schema, load_split_data, train_lgbm, evaluate,
)

H5_PATH = str(_T11R_ROOT / 'cache' / 'sleep_edfx_features.h5')
SPLIT_JSON = str(_T11R_ROOT / 'cache' / 'edfx_splits_s42.json')
MODEL_OUT = str(_T11R_ROOT / 'cache' / 'lgbm_hard_s42.txt')
METRICS_OUT = str(_T11R_ROOT / 'cache' / 't02_metrics.json')
SEED = 42
PSD_THRESHOLD = -15.0


def _publish_no_replace(src: Path, dst: Path) -> None:
    """Publish temporary file to destination without replacing existing one."""
    if dst.exists():
        raise FileExistsError(f"REFUSE_OVERWRITE={dst}")
    try:
        os.link(src, dst)
    except OSError:
        with src.open("rb") as read_stream, dst.open("xb") as write_stream:
            shutil.copyfileobj(read_stream, write_stream)
            write_stream.flush()
            os.fsync(write_stream.fileno())


def _check_split(split: dict) -> None:
    ids = [set(canonical_subject_id(g) for g in split[p]) for p in ("train", "val", "test")]
    if ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]:
        raise RuntimeError("STOP_PATIENT_LEAKAGE")


def main() -> int:
    ap = argparse.ArgumentParser(description="P10-T02: fixed LightGBM baseline on Sleep-EDFx H5 only")
    ap.add_argument("--preflight-only", action="store_true", help="Verify H5 and split only; never train")
    args = ap.parse_args()
    h5, split_file, model_file, metrics_file = map(Path, (H5_PATH, SPLIT_JSON, MODEL_OUT, METRICS_OUT))
    if args.preflight_only:
        print("P10_T02_PREFLIGHT_ONLY=YES", flush=True)
    else:
        print("P10_T02_TRAINING=LIGHTGBM_HARD_LABEL_ONLY", flush=True)
    print("PSG_IPA_READ=NO;HMC_READ=NO;CAP_READ=NO;DEEP_LEARNING=NO", flush=True)
    if not h5.is_file():
        raise FileNotFoundError(f"REQUIRED_T01_H5_NOT_FOUND={h5}")
    if split_file != h5.with_name("edfx_splits_s42.json"):
        raise RuntimeError("SPLIT_FILE_PATH_MISMATCH")
    if not args.preflight_only and (model_file.exists() or metrics_file.exists()):
        raise FileExistsError("REFUSE_OVERWRITE_EXISTING_MODEL_OR_METRICS")

    validate_h5_schema(str(h5))
    print("H5_SCHEMA_10_FEATURES_30SEC=PASS", flush=True)
    split = make_edfx_splits(str(h5), seed=SEED)
    _check_split(split)
    if args.preflight_only:
        print("T02_PREFLIGHT_PASS=YES", flush=True)
        return 0

    loaded = {}
    filtered = {}
    with h5py.File(h5, "r") as f:
        before = {part: int(sum(f["data"][k]["labels"].shape[0] for k in split[part]))
                  for part in ("train", "val", "test")}
    for part in ("train", "val", "test"):
        X, y = load_split_data(str(h5), split[part], bad_psd_threshold=PSD_THRESHOLD)
        loaded[part] = (X, y)
        filtered[part] = before[part] - len(y)
        counts = np.bincount(y.astype(np.int64), minlength=5)
        print(f"SPLIT_{part.upper()}_CLASS_COUNTS={','.join(map(str, counts.tolist()))}", flush=True)
        if not set(counts.nonzero()[0]) == {0, 1, 2, 3, 4}:
            raise ValueError(f"SPLIT_{part.upper()}_MISSING_CLASS_STOP")

    started = time.perf_counter()
    booster = train_lgbm(*loaded["train"], *loaded["val"], seed=SEED)
    train_s = time.perf_counter() - started
    print(f"T02_TRAIN_WALL_S={train_s:.3f}", flush=True)
    print(f"LIGHTGBM_BEST_ITERATION={booster.best_iteration}", flush=True)
    result = evaluate(booster, *loaded["test"])
    result.update({
        "seed": SEED,
        "source_dataset": "Sleep-EDFx 1.0.0 ONLY",
        "subject_id_rule": "first 5 chars SC4ss/ST7ss (true person, not night)",
        "split_subject_counts": split["subject_counts"],
        "split_group_counts": split["group_counts"],
        "split_epoch_counts_after_psd_filter": {p: int(len(loaded[p][1])) for p in ("train", "val", "test")},
        "split_epoch_counts_before_psd_filter": before,
        "psd_threshold": PSD_THRESHOLD,
        "psd_filtered_counts": filtered,
        "train_wall_s": float(train_s),
        "best_iteration": int(booster.best_iteration),
        "lgbm_version": lgb.__version__,
        "G1_kappa_pass": bool(result["kappa"] >= 0.70),
        "G1_macro_f1_expected": bool(result["macro_f1"] >= 0.60),
        "G1_N1_N3_nonzero_expected": bool(result["per_class_f1"]["N1"] > 0
                                        and result["per_class_f1"]["N3"] > 0),
    })

    # Write model to a unique private temporary file then publish without clobber.
    model_tmp = model_file.with_name(f".{model_file.name}.t02tmp.{os.getpid()}")
    metrics_tmp = metrics_file.with_name(f".{metrics_file.name}.t02tmp.{os.getpid()}")
    if model_tmp.exists() or metrics_tmp.exists():
        raise FileExistsError("OLD_TEMP_EXISTS_STOP")
    try:
        booster.save_model(str(model_tmp), num_iteration=booster.best_iteration or -1)
        trial = lgb.Booster(model_file=str(model_tmp))
        if trial.num_feature() != 10:
            raise ValueError("SAVED_LIGHTGBM_FEATURE_COUNT_MISMATCH")
        print("MODEL_TEMP_READBACK=PASS", flush=True)
        with metrics_tmp.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        with metrics_tmp.open("r", encoding="utf-8") as f:
            if "kappa" not in json.load(f):
                raise ValueError("METRICS_TEMP_READBACK_FAIL")
        _publish_no_replace(model_tmp, model_file)
        _publish_no_replace(metrics_tmp, metrics_file)
    finally:
        if model_tmp.exists():
            model_tmp.unlink()
        if metrics_tmp.exists():
            metrics_tmp.unlink()

    print("P10-T02 LIGHTGBM RESULTS", flush=True)
    print(f"MODEL_PATH={model_file}", flush=True)
    print(f"METRICS_PATH={metrics_file}", flush=True)
    print(f"SPLIT_PATH={split_file}", flush=True)
    print(f"TEST_KAPPA={result['kappa']:.6f}", flush=True)
    print(f"TEST_MACRO_F1={result['macro_f1']:.6f}", flush=True)
    print(f"TEST_ACCURACY={result['accuracy']:.6f}", flush=True)
    for name, score in result["per_class_f1"].items():
        print(f"TEST_F1_{name}={score:.6f}", flush=True)
    print(f"G1_KAPPA_GE_070={'PASS' if result['G1_kappa_pass'] else 'FAIL'}", flush=True)
    print(f"G1_MACRO_F1_GE_060={'PASS' if result['G1_macro_f1_expected'] else 'WARNING'}", flush=True)
    print(f"G1_N1_N3_NONZERO={'PASS' if result['G1_N1_N3_nonzero_expected'] else 'WARNING'}", flush=True)
    print("T02_EXECUTION_COMPLETE=YES", flush=True)
    if not result["G1_kappa_pass"]:
        print("DIRECTOR_DECISION_REQUIRED=G1_KAPPA_BELOW_070;NO_HYPERPARAMETER_TUNING", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as e:
        print(f"T02_ERROR={type(e).__name__}: {e}", flush=True)
        raise SystemExit(1)
