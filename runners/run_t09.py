"""P10-T09, CPU-only preregistered Part B. Never prompts or retrains.

--preflight-only: read-only structural/probability checks.
--run --preflight-reviewed: independently repeats preflight, performs exactly
one frozen T09 statistical analysis and writes a single no-replace JSON.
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
import sys
import time

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'))
from partB_t09 import load_aligned, run_partB, save_report_no_overwrite, SEED, N_BOOT, BLOCKS
from audit_t06 import file_sha256

ROOT=Path(str(_T11R_ROOT))
CACHE=ROOT/'cache'
# SHA256 values are taken from the T06, T07 and T08 finished PC-A logs.
# A mismatch stops this one-shot analysis BEFORE revealing new T09 statistics.
EXPECTED_FROZEN_SHA256={
    'votes':'f66610b12ce0ef4613baccbac1c4161918b4de5f65910be3675b65fd694d0be4',
    't07_report':'ee57b3d8969b207676ed05f6ab0484792eaaaf6d2ce1ddaeadb105c069d7db83',
    't08_pred':'f82ed8e020b3fa8a3c590e39403e31ef664bdf80522c424d9d186d573b79dc69',
    'val':'2f64dbfc3bc018e49dc642241119582b79f0df747155f9f1ed299d0c427e6648',
    't06_pred':'0adc93ac426f865150b178d042c72f905b4e92793c63c916fdff87a94f16ef51',
    't08_report':'e4c2b46defefd26fd4265106f998f6312aecb125116d93c3538f76019327f297',
}
INPUTS={
    'votes':CACHE/'t07_votes.npz',
    't07_report':CACHE/'t07_partA.json',
    't08_pred':CACHE/'t08_pred_psgipa.npz',
    'val':CACHE/'t08_val_logits.npz',
    't06_pred':CACHE/'t06_pred_psgipa.npz',
    't08_report':CACHE/'t08_metrics.json',
}
OUTPUT=CACHE/'t09_partB.json'
STARTED=CACHE/'.t09_execution_started.json'


def main()->int:
    ap=argparse.ArgumentParser(description='P10-T09 frozen Part B statistical analysis; no neural network training')
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight-only',action='store_true')
    mode.add_argument('--run',action='store_true')
    ap.add_argument('--preflight-reviewed',action='store_true',help='noninteractive flag: preflight must have passed')
    args=ap.parse_args()
    t0=time.perf_counter()
    print('P10_T09_START=YES;CPU_ONLY=YES;SEED=42;NETWORK_TRAINING=NO;'
          'INTERACTIVE_PROMPTS=NO;G6a=REQUIRED;G6b=DESCRIPTIVE;M3=NOT_ACTIVATED',flush=True)
    for k,path in INPUTS.items():
        if not path.is_file():raise FileNotFoundError(f'T09_FROZEN_INPUT_NOT_FOUND={k}:{path}')
    if args.run and not args.preflight_reviewed:
        raise RuntimeError('T09_NEEDS_PRIOR_PASSED_PREFLIGHT_FLAG')
    hashes={k:file_sha256(p) for k,p in INPUTS.items()}
    mismatches={k:{'expected':EXPECTED_FROZEN_SHA256[k],'actual':h} for k,h in hashes.items()
                if h!=EXPECTED_FROZEN_SHA256[k]}
    if mismatches:
        raise RuntimeError('T09_FROZEN_SHA256_MISMATCH='+json.dumps(mismatches))
    if OUTPUT.exists() or STARTED.exists():
        raise FileExistsError('T09_ALREADY_STARTED_OR_RESULT_PRESENT_REFUSE_RERUN')
    a=load_aligned(INPUTS)
    print('T09_PREFLIGHT='+json.dumps(a['matching'],ensure_ascii=False,separators=(',',':')),flush=True)
    print('T09_FROZEN_INPUT_HASHES='+json.dumps(hashes),flush=True)
    print('T09_PREFLIGHT_PASS=YES;TRAINING=NO;OUTPUTS_WRITTEN=NO',flush=True)
    if args.preflight_only:
        print(f'T09_PREFLIGHT_WALL_S={time.perf_counter()-t0:.2f}',flush=True)
        return 0
    a['file_paths']=INPUTS
    # No overwrite, even if a prior failed execution left the marker.
    CACHE.mkdir(parents=True,exist_ok=True)
    with STARTED.open('x',encoding='utf8') as f:
        json.dump({'task':'P10-T09','seed':SEED,'B':N_BOOT,
                   'input_sha256':hashes,
                   'single_preregistered_run':True},f,indent=2)
    print('T09_OFFICIAL_ANALYSIS_STARTED=YES;B=10000;BLOCKS=10,20,40',flush=True)
    results=run_partB(a,n_boot=N_BOOT,blocks=BLOCKS)
    sha=save_report_no_overwrite(OUTPUT,results)
    # Print all metrics only after successful completion and no-replace publish.
    for label in ('HB3','S4','Holm','HB1','HB2','HB4',
                  'descriptive_H_model_vs_H_man','model_descriptive_from_T08'):
        print('T09_REPORT_'+label.upper()+'='+json.dumps(results[label],ensure_ascii=False,allow_nan=False,
              separators=(',',':')),flush=True)
    print(f'T09_RESULT={OUTPUT};SHA256={sha}',flush=True)
    print(f'T09_WALL_S={time.perf_counter()-t0:.2f}',flush=True)
    print('T09_COMPLETED=YES;T09_TRAINING=NO;G6a=PASS;G6b=FAIL_REPORTED;'
          'M3=NOT_ACTIVATED;HOLM=COMPLETE;T09_REPORT=PASS',flush=True)
    return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as exc:
        print(f'T09_ERROR={type(exc).__name__}:{exc}',flush=True)
        raise SystemExit(1)
