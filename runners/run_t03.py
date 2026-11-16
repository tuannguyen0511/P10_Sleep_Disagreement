"""PC-A runner for P10-T03. No PSG-IPA; no modifications to T01 or T02.

Usage:
  python -I P10_Sleep_Disagreement/directives/run_t03.py --preflight-only
  python -I P10_Sleep_Disagreement/directives/run_t03.py [--extract-only]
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
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import h5py
import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from extract_raw import process_dataset_raw  # noqa: E402
from train_cnn import train_cnn  # noqa: E402
from model_cnn import TinyCNN1D  # noqa: E402
from sleep_splits import canonical_subject_id  # noqa: E402

EDFX_DIR = str(_T11R_ROOT.parent / 'data_raw' / 'sleep-edfx' / '1.0.0')
RAW_H5 = str(_T11R_ROOT / 'cache' / 'sleep_edfx_raw.h5')
FEAT_H5 = str(_T11R_ROOT / 'cache' / 'sleep_edfx_features.h5')
SPLIT_JSON = str(_T11R_ROOT / 'cache' / 'edfx_splits_s42.json')
MODEL_OUT = str(_T11R_ROOT / 'cache' / 'cnn_hard_s42.pt')
METRICS_OUT = str(_T11R_ROOT / 'cache' / 't03_metrics.json')
SEED = 42


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(4*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _publish_no_replace(temp: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f'OUTPUT_EXISTS_REFUSE_OVERWRITE={output}')
    try:
        os.link(temp, output)
    except OSError:
        with temp.open('rb') as src, output.open('xb') as dst:
            shutil.copyfileobj(src, dst)
            dst.flush()
            os.fsync(dst.fileno())


def _validate_split_and_h5(require_raw: bool) -> dict:
    feat, split = Path(FEAT_H5), Path(SPLIT_JSON)
    for p in (feat, split):
        if not p.is_file():
            raise FileNotFoundError(f'REQUIRED_FROZEN_T01_T02_INPUT_MISSING={p}')
    sp = json.loads(split.read_text(encoding='utf-8'))
    if int(sp['seed']) != SEED or not {'train', 'val', 'test'}.issubset(sp):
        raise ValueError('FROZEN_SPLIT_INVALID')
    groups = sum((sp[k] for k in ('train', 'val', 'test')), [])
    if len(groups) != len(set(groups)):
        raise ValueError('DUPLICATED_RECORDINGS_IN_SPLIT')
    ids = [set(map(canonical_subject_id, sp[k])) for k in ('train', 'val', 'test')]
    if ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]:
        raise ValueError('PATIENT_OVERLAP_DETECTED')
    with h5py.File(feat, 'r') as f:
        if set(f['data'].keys()) != set(groups) or len(groups) != 197:
            raise ValueError('T01_GROUPS_NOT_MATCHING_FROZEN_T02_SPLIT')
        if f['meta/feature_names'].shape != (10,) or float(f['meta/fs'][()]) != 100:
            raise ValueError('T01_FEATURE_SCHEMA_MISMATCH')
        epochs = sum(int(f['data'][k]['labels'].shape[0]) for k in groups)
    print(f'T03_FROZEN_T01_FEATURE_GROUPS={len(groups)};EPOCHS={epochs}', flush=True)
    print(f'T03_FROZEN_T02_SPLIT_SUBJECTS={len(ids[0])},{len(ids[1])},{len(ids[2])};OVERLAP=0', flush=True)
    if require_raw:
        raw = Path(RAW_H5)
        if not raw.is_file():
            raise FileNotFoundError('RAW_H5_NOT_FOUND')
        with h5py.File(raw, 'r') as r, h5py.File(feat, 'r') as f:
            if set(r['data'].keys()) != set(groups):
                raise ValueError('RAW_GROUP_KEYS_DIFFER_FROM_T01')
            if float(r['meta/fs'][()]) != 100 or float(r['meta/epoch_sec'][()]) != 30:
                raise ValueError('RAW_FS_EPOCH_INVALID')
            raw_total = 0
            for key in groups:
                rg = r['data'][key]
                y = rg['labels'][:]
                if rg['epochs'].shape != (len(y), 3000):
                    raise ValueError(f'RAW_SHAPE_INVALID={key}')
                if not np.array_equal(y, f['data'][key]['labels'][:]):
                    raise ValueError(f'RAW_LABELS_MISMATCH_T01={key}')
                inds = rg['epoch_indices'][:]
                if len(inds) != len(y) or (len(inds)>1 and np.any(np.diff(inds)<=0)):
                    raise ValueError(f'RAW_EPOCH_INDICES_INVALID={key}')
                raw_total += len(y)
            if raw_total != epochs:
                raise ValueError('RAW_H5_TOTAL_ROW_COUNT_MISMATCH')
            print(f'T03_RAW_H5_SCHEMA_AND_LABELS=PASS;GROUPS=197;ROWS={raw_total}', flush=True)
    return sp


def main() -> int:
    ap = argparse.ArgumentParser(description='P10-T03 TinyCNN1D single-seed CPU training')
    ap.add_argument('--preflight-only', action='store_true')
    ap.add_argument('--extract-only', action='store_true')
    ap.add_argument('--workers', type=int, default=2, help='EDF extraction workers; default 2 to coexist with EIT')
    args = ap.parse_args()
    if args.preflight_only and args.extract_only:
        raise ValueError('Cannot combine --preflight-only and --extract-only')
    print(f'P10_T03_MODE={"PREFLIGHT" if args.preflight_only else "EXTRACT_ONLY" if args.extract_only else "RUN"}', flush=True)
    print('SOURCE=Sleep-EDFx ONLY;PSG_IPA_READ=NO;HMC_READ=NO;CAP_READ=NO;T02_RETRAIN=NO', flush=True)
    print(f'PYTORCH_VERSION={torch.__version__};TORCH_CUDA_AVAILABLE={torch.cuda.is_available()}', flush=True)
    _validate_split_and_h5(require_raw=False)
    if args.preflight_only:
        print('T03_PREFLIGHT_PASS=YES;TRAINING_EXECUTED=NO', flush=True)
        return 0
    if args.workers not in (1,2,3,4):
        raise ValueError('Extraction workers must be 1-4 on PC-A')
    if Path(MODEL_OUT).exists() or Path(METRICS_OUT).exists():
        raise FileExistsError('EXISTING_T03_MODEL_OR_METRICS;REFUSE_RETRAIN')

    raw_h5 = Path(RAW_H5)
    if not raw_h5.exists():
        print('T03_START_RAW_EXTRACTION=YES', flush=True)
        process_dataset_raw(EDFX_DIR, RAW_H5, workers=args.workers)
    else:
        print('T03_EXISTING_RAW_H5_REUSE=YES', flush=True)
    _validate_split_and_h5(require_raw=True)
    if args.extract_only:
        print('T03_EXTRACT_ONLY_PASS=YES;TRAINING_EXECUTED=NO', flush=True)
        return 0

    started = time.perf_counter()
    print('T03_TRAIN_START=YES;SEED=42;MAX_EPOCHS=50;PATIENCE=10;BATCH=256;LR=0.001', flush=True)
    metrics = train_cnn(RAW_H5, SPLIT_JSON, seed=SEED, epochs_max=50,
                        patience=10, batch_size=256, lr=1e-3,
                        model_out=MODEL_OUT, features_h5=FEAT_H5)
    best_state = metrics.pop('checkpoint')
    metrics['t03_runner_wall_s'] = time.perf_counter() - started
    metrics['feature_h5_sha256'] = _sha256(Path(FEAT_H5))
    metrics['split_json_sha256'] = _sha256(Path(SPLIT_JSON))
    metrics['raw_h5_sha256'] = _sha256(Path(RAW_H5))
    metrics['T02_baseline_frozen'] = 'kappa=0.568839; unchanged'

    model_path, met_path = Path(MODEL_OUT), Path(METRICS_OUT)
    model_tmp = model_path.with_name(f'.{model_path.name}.tmp.{os.getpid()}')
    met_tmp = met_path.with_name(f'.{met_path.name}.tmp.{os.getpid()}')
    if model_tmp.exists() or met_tmp.exists():
        raise FileExistsError('TEMP_OUTPUT_ALREADY_EXISTS')
    try:
        torch.save({'state_dict': best_state, 'seed': SEED, 'architecture':'TinyCNN1D',
                    'best_epoch': metrics['best_epoch']}, model_tmp)
        probe = torch.load(model_tmp, map_location='cpu', weights_only=True)
        model = TinyCNN1D(5)
        model.load_state_dict(probe['state_dict'], strict=True)
        print('T03_MODEL_TEMP_READBACK=PASS', flush=True)
        with met_tmp.open('x', encoding='utf-8', newline='\n') as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        _publish_no_replace(model_tmp, model_path)
        _publish_no_replace(met_tmp, met_path)
    finally:
        for p in (model_tmp, met_tmp):
            if p.exists():
                p.unlink()
    print('P10_T03_FINAL_REPORT', flush=True)
    print(f'T03_MODEL_OUT={model_path}', flush=True)
    print(f'T03_METRICS_OUT={met_path}', flush=True)
    print(f'T03_EPOCHS_RUN={metrics["epochs_run"]};BEST_EPOCH={metrics["best_epoch"]};'
          f'EARLY_STOPPED={metrics["early_stopped"]}', flush=True)
    print(f'T03_TRAIN_WALL_S={metrics["train_wall_s"]:.2f}', flush=True)
    for metric in ('accuracy', 'kappa', 'macro_f1'):
        print(f'TEST_{metric.upper()}={metrics[metric]:.6f}', flush=True)
    for name, score in metrics['per_class_f1'].items():
        print(f'TEST_F1_{name}={score:.6f}', flush=True)
    print(f'G1_KAPPA_GE_070={"PASS" if metrics["G1_kappa_pass"] else "FAIL"}', flush=True)
    print(f'G1_MACRO_F1_GE_060={"PASS" if metrics["G1_macro_f1_expected"] else "WARNING"}', flush=True)
    print(f'G1_N1_F1_GT_030={"PASS" if metrics["G1_N1_f1_gt_030_expected"] else "WARNING"}', flush=True)
    if not metrics['G1_kappa_pass']:
        print('DIRECTOR_DECISION_REQUIRED=G1_FAIL;NO_RETRAIN_OR_TUNING', flush=True)
    print('T03_EXECUTION_COMPLETE=YES', flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'T03_ERROR={type(exc).__name__}: {exc}', flush=True)
        raise SystemExit(1)
