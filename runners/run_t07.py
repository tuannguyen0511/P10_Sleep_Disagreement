"""P10-T07 preflight and one-time preregistered human-label Part A audit.

Runs no model, reads no t06_pred_*.npz, writes no existing files.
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
import sys
import time
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'))
from partA_t07 import (PREREG_LOCK, SCORER_PAIRING, N_BOOT, preflight_t07,
                       run_partA)
from audit_t06 import PREREG_LOCK as T06_PREREG_LOCK

ROOT=Path(str(_T11R_ROOT))
CACHE=ROOT/'cache'
PSG=Path(str(_T11R_ROOT.parent / 'data_raw' / 'psg-ipa' / '1.0.0' / 'Sleep_stages'))
T06=CACHE/'t06_audit.json'


def main()->int:
    arg=argparse.ArgumentParser(description='P10-T07 preregistered, human-only Part A')
    mode=arg.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight-only',action='store_true')
    mode.add_argument('--run',action='store_true')
    arg.add_argument('--preflight-reviewed',action='store_true')
    args=arg.parse_args()
    if PREREG_LOCK is not False or T06_PREREG_LOCK is not True:
        raise RuntimeError('PREREG_LOCK_SCOPE_WRONG')
    print('P10_T07_START=YES;T06_FROZEN_LOCK=TRUE;T07_UNLOCKED_HUMAN_ONLY=TRUE;'
          'MODEL_READ=NO;TRAINING=NO;SEED=42;SCORER_PAIRING='+SCORER_PAIRING,flush=True)
    t0=time.perf_counter()
    if args.preflight_only:
        result=preflight_t07(PSG,T06)
        # Print AFTER scanning all 125 real EDF+ files; no agreement statistics.
        print('T07_PREFLIGHT_PAIRING='+SCORER_PAIRING+';SOURCE_DOIS=10.13026/esx0-nw71,10.1371/journal.pone.0275530',flush=True)
        for row in result['per_psg']:
            print('T07_PREFLIGHT_PSG='+json.dumps(row,ensure_ascii=False,separators=(',',':')),flush=True)
        print('T07_PREFLIGHT_INCLUDED='+str(result['included_epochs'])+';TOTAL='+str(result['total_epochs']),flush=True)
        print('T07_PREFLIGHT_PASS=YES;AGREEMENT_NOT_COMPUTED=YES;OUTPUTS_WRITTEN=NO;'
              'HA4_MODE='+SCORER_PAIRING,flush=True)
        print(f'T07_PREFLIGHT_WALL_S={time.perf_counter()-t0:.2f}',flush=True)
        return 0
    if not args.preflight_reviewed:
        raise RuntimeError('T07_REQUIRES_--preflight-reviewed')
    for name in ('t07_votes.npz','t07_partA.json'):
        if (CACHE/name).exists():
            raise FileExistsError(f'T07_ALREADY_COMPLETED_OR_PARTIAL_STOP={name}')
    results=run_partA(PSG,T06,CACHE,ha4_mode=SCORER_PAIRING,n_boot=N_BOOT)
    # IMPORTANT: no statistical result is printed until the full computation completes.
    print('T07_ANALYSIS_COMPLETE=YES;B=10000;BLOCKS=10,20,40;HOLM=DEFERRED_TO_T09',flush=True)
    print('T07_REPORT_SAMPLE='+json.dumps(results['sample'],ensure_ascii=False),flush=True)
    for key in ('R','D','HA1','HA2','HA3','HA4','S1','S2','S3'):
        print('T07_REPORT_'+key+'='+json.dumps(results[key],ensure_ascii=False,separators=(',',':')),flush=True)
    for name, info in results['outputs'].items():
        print(f'T07_OUTPUT_{name.upper()}={info["path"]};SHA256={info["sha256"]}',flush=True)
    print(f'T07_WALL_S={time.perf_counter()-t0:.2f}',flush=True)
    print('T07_COMPLETED=YES;G5_PROTOCOL_EXECUTED=YES;MODEL_READ=NO;TRAINING=NO',flush=True)
    return 0

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as exc:
        print(f'T07_ERROR={type(exc).__name__}:{exc}',flush=True)
        raise SystemExit(1)
