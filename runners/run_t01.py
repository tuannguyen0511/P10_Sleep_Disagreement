"""P10-T01 runner for PC-A. Run with python -I .../run_t01.py --workers 4."""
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
from pathlib import Path
import sys
import h5py
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))  # required by python -I, including spawn workers
from extract_features import process_dataset

SLEEP_EDFx_DIR = str(_T11R_ROOT.parent / 'data_raw' / 'sleep-edfx' / '1.0.0')
OUT_H5 = str(_T11R_ROOT / 'cache' / 'sleep_edfx_features.h5')


def verify_h5(out: Path) -> None:
    if not out.is_file():
        raise FileNotFoundError(f"H5_MISSING={out}")
    counts = np.zeros(5, dtype=np.int64)
    nan = inf = rows = 0
    with h5py.File(out, "r") as f:
        groups = sorted(f["data"].keys())
        if not groups:
            raise ValueError("H5 contains no recording groups")
        names = [x.decode("utf-8") if isinstance(x, bytes) else x
                 for x in f["meta/feature_names"][:]]
        if len(names) != 10:
            raise ValueError("Incorrect number of feature names")
        for key in groups:
            g = f[f"data/{key}"]
            feat, lab = g["features"][:], g["labels"][:]
            if feat.ndim != 2 or feat.shape[1] != 10 or feat.shape[0] != len(lab):
                raise ValueError(f"H5 shape mismatch: {key}")
            if feat.dtype != np.float32 or lab.dtype != np.int8:
                raise ValueError(f"H5 dtype mismatch: {key}")
            if np.any((lab < 0) | (lab > 4)):
                raise ValueError(f"H5 contains invalid/uncached labels: {key}")
            nan += int(np.isnan(feat).sum())
            inf += int(np.isinf(feat).sum())
            rows += len(lab)
            counts += np.bincount(lab, minlength=5)[:5]
        example = groups[0]
        print("P10-T01 H5 VERIFICATION")
        print(f"H5_GROUPS_READABLE={len(groups)}")
        print(f"H5_SAMPLE_GROUP={example}")
        print(f"H5_SAMPLE_FEATURE_SHAPE={tuple(f['data'][example]['features'].shape)}")
        print(f"H5_SAMPLE_LABEL_SHAPE={tuple(f['data'][example]['labels'].shape)}")
        print(f"H5_FEATURE_NAMES={','.join(names)}")
    print(f"H5_TOTAL_VALID_EPOCHS={rows}")
    print(f"H5_NAN_COUNT={nan}")
    print(f"H5_INF_COUNT={inf}")
    print(f"H5_GROUPS_GE_150={'PASS' if len(groups) >= 150 else 'WARNING'}")
    for i, label in enumerate(("W", "N1", "N2", "N3", "REM")):
        print(f"H5_LABEL_{label}={counts[i]} ({100*counts[i]/max(1,rows):.2f}%)")
    if nan or inf:
        raise ValueError("Nonfinite features found in H5")
    print("H5_FINITE_CHECK=PASS")


def main() -> int:
    ap = argparse.ArgumentParser(description="P10 T01 EEG features, Sleep-EDFx ONLY; no training")
    ap.add_argument("--workers", type=int, default=4, help="1..8 CPU processes (default 4)")
    ap.add_argument("--verify-only", action="store_true", help="Verify existing H5 without extraction")
    args = ap.parse_args()
    out = Path(OUT_H5)
    if args.verify_only:
        try:
            verify_h5(out)
            return 0
        except Exception as exc:
            print(f"H5_VERIFY_ERROR={type(exc).__name__}: {exc}", flush=True)
            return 1
    if out.exists():
        print(f"REFUSE_OVERWRITE_EXISTING_H5={out}", flush=True)
        return 2
    try:
        process_dataset(SLEEP_EDFx_DIR, OUT_H5, n_workers=args.workers)
        verify_h5(out)
    except Exception as exc:
        print(f"T01_ERROR={type(exc).__name__}: {exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
