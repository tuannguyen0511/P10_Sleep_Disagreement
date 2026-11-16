"""P10-T06 read-only frozen audit, no training or hyperparameter modifications.

Run --preflight-only first. Inspect the report. Then use
--run --preflight-reviewed. No overwriting of T01-T04 or previous T06 outputs.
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
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from audit_t06 import PREREG_LOCK, inspect_annotation_structure, validate_inputs, run_t06

ROOT = Path(str(_T11R_ROOT))
CACHE = ROOT / 'cache'
PSG = Path(str(_T11R_ROOT.parent / 'data_raw' / 'psg-ipa' / '1.0.0' / 'Sleep_stages'))
PATHS = {
    'hard': CACHE / 'cnn_hard_s42.pt',
    'soft': CACHE / 'cnn_soft_s42.pt',
    'psg_h5': CACHE / 'psg_ipa_data.h5',
    'edfx_raw': CACHE / 'sleep_edfx_raw.h5',
    'edfx_feat': CACHE / 'sleep_edfx_features.h5',
    'split': CACHE / 'edfx_splits_s42.json',
    't04': CACHE / 't04_results.json',
    't03': CACHE / 't03_metrics.json',
    'psg_root': PSG,
}


def main() -> int:
    parser = argparse.ArgumentParser(description='P10-T06 frozen-model audit')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight-only', action='store_true')
    mode.add_argument('--run', action='store_true')
    parser.add_argument('--preflight-reviewed', action='store_true')
    args = parser.parse_args()
    if not PREREG_LOCK:
        raise RuntimeError('PREREG_LOCK_NOT_ENABLED')
    import torch
    torch.set_num_threads(4)
    print('P10_T06=START;CPU_ONLY=YES;SEED=42;PREREG_LOCK=TRUE;TRAINING_EXECUTED=NO', flush=True)
    t0 = time.perf_counter()
    info = validate_inputs(PATHS)
    print('T06_FROZEN_INPUTS=PASS;SPLIT_SUBJECTS='
          f'{info["train_subjects"]},{info["val_subjects"]},{info["test_subjects"]}', flush=True)
    if args.preflight_only:
        # Only metadata and aggregate TAL vocabulary/timing, never label arrays.
        summary = inspect_annotation_structure(PSG)
        print('T06_STRUCTURE_FILE_COUNTS=' + str(summary['file_counts']), flush=True)
        print(f'T06_STRUCTURE_GRID_BAD_FILES={summary["misaligned_grid_files"]};'
              f'UNKNOWN_STAGE_TERMS={len(summary["unknown_stage_terms"])};'
              f'ISSUES={len(summary["structural_issues"])}', flush=True)
        for source, entries in summary['raw_label_vocabulary'].items():
            print(f'T06_{source.upper()}_LABEL_VOCABULARY=' +
                  ';'.join(f'{e["raw_label"]}:{e["mapped_to"]}:{e["occurrences"]}'
                           for e in entries), flush=True)
        if summary['structural_issues'] or summary['misaligned_grid_files'] or summary['unknown_stage_terms']:
            raise RuntimeError('T06_PREFLIGHT_STRUCTURAL_GATE_FAILED')
        print('T06_PREFLIGHT_ONLY_PASS=YES;PREDICTIONS_WRITTEN=NO;TRAINING_EXECUTED=NO', flush=True)
        print(f'T06_PREFLIGHT_WALL_S={time.perf_counter()-t0:.2f}', flush=True)
        return 0
    if not args.preflight_reviewed:
        raise ValueError('T06_REQUIRES_--preflight-reviewed')
    for name in ('t06_audit.json', 't06_pred_psgipa.npz', 't06_pred_edfx_test.npz'):
        if (CACHE / name).exists():
            raise FileExistsError(f'T06_EXISTING_OUTPUT_STOP={name}')
    result = run_t06(PATHS, CACHE)
    # Director-ready aggregate report, never dump local epoch-level NPZs.
    for section in ('C', 'D', 'G', 'H', 'I'):
        print('T06_REPORT_' + section + '=' + json.dumps(result[section], ensure_ascii=False,
                                                        separators=(',', ':')), flush=True)
    vocabulary = result['E_F']['raw_label_vocabulary']
    print('T06_REPORT_E_LABEL_MAPPING=' + json.dumps(vocabulary, ensure_ascii=False), flush=True)
    print('T06_REPORT_F_GRID=' + json.dumps({
        'file_counts': result['E_F']['file_counts'],
        'misaligned_grid_files': result['E_F']['misaligned_grid_files'],
        'max_grid_error_s': result['E_F']['max_grid_error_s'],
        'per_psg_epoch_counts': {name: {
            'psg_epochs': item['psg_epochs'],
            'manual': [item['sources']['manual']['min_nominal_covered_epochs'],
                       item['sources']['manual']['max_nominal_covered_epochs']],
            'semiauto': [item['sources']['semiauto']['min_nominal_covered_epochs'],
                         item['sources']['semiauto']['max_nominal_covered_epochs']],
            'auto': [item['sources']['auto']['min_nominal_covered_epochs'],
                     item['sources']['auto']['max_nominal_covered_epochs']]}
            for name, item in result['E_F']['per_psg'].items()}}, ensure_ascii=False), flush=True)
    print(f'T06_WALL_S={time.perf_counter()-t0:.2f}', flush=True)
    print('T06_COMPLETED=YES;G4=' + result['G4']['overall'], flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'T06_ERROR={type(exc).__name__}:{exc}', flush=True)
        raise SystemExit(1)
