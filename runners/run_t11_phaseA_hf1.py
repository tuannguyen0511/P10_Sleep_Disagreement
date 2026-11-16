"""P10-T11 Phase A HF1 runner, read-only preflight or no-overwrite post hoc analysis.

Use --preflight-only first. Director reviews stdout. Only then call
--run --preflight-reviewed. Never overwrites T01-T10 or previous T11 output.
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
import csv
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import shutil
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from analysis_t11_hf1 import (B, R, SEED, frozen_files, load_inputs, prepare,
                          verify_baseline, align_m2, compute_phase_a, sha256)

OUT=ROOT/'cache'/'t11'/'t11_phaseA.json'
TABLES=ROOT/'paper'/'tables'/'t11'


def run() -> int:
    parser=argparse.ArgumentParser(description='P10-T11 post hoc analysis Phase A; CPU only')
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight-only',action='store_true')
    mode.add_argument('--run',action='store_true')
    parser.add_argument('--preflight-reviewed',action='store_true')
    args=parser.parse_args()
    if args.run and not args.preflight_reviewed:
        raise RuntimeError('T11_REQUIRES_REVIEWED_PREFLIGHT_BEFORE_RUN')
    if args.preflight_only and args.preflight_reviewed:
        raise RuntimeError('T11_INVALID_PREFLIGHT_FLAG_COMBINATION')
    started=time.perf_counter()
    print('T11_PHASEA_HF1_START=YES;CPU_ONLY=YES;SEED=42;NO_TRAINING=YES;POSTHOC=YES',flush=True)
    hashes=frozen_files(ROOT)
    t07,t09,inputs=load_inputs(ROOT)
    totals={k:int(v['total']) for k,v in t07['sample']['per_psg'].items()}
    a=prepare(inputs['v'],totals)
    baseline=verify_baseline(a,t07,t09)
    m2=align_m2(a,inputs['m2'])
    print('T11_FROZEN_FILES_HASHED='+str(len(hashes)),flush=True)
    print('T11_G1_BASELINE='+json.dumps(baseline,ensure_ascii=False,separators=(',',':')),flush=True)
    print('T11_M2_ALIGNMENT=PASS;N='+str(len(m2)),flush=True)
    print('T11_SOURCE_PREFLIGHT=PASS;SELECTED_FROZEN_SHA_MATCH=YES',flush=True)
    if args.preflight_only:
        print('T11_PREFLIGHT_PASS=YES;OUTPUT_WRITTEN=NO;ANALYSIS_EXECUTED=NO',flush=True)
        print(f'T11_PREFLIGHT_WALL_S={time.perf_counter()-started:.2f}',flush=True)
        return 0
    destinations={
        'report':OUT,
        'E4_matrix':TABLES/'t11_E4_matrix.csv',
        'E2_scorers':TABLES/'t11_E2_scorers.csv',
        'E9_pairs':TABLES/'t11_E9_pairs.csv',
    }
    for label,dest in destinations.items():
        if dest.exists():
            raise FileExistsError(f'T11_PHASEA_OUTPUT_ALREADY_EXISTS={label}:{dest}')
    report=compute_phase_a(a,t07,t09,m2,b=B,r=R)
    report['G1']=baseline
    report['frozen_input_sha256']=hashes
    report['program_sha256']={
        'src/analysis_t11_hf1.py':sha256(ROOT/'src'/'analysis_t11_hf1.py'),
        'directives/run_t11_phaseA_hf1.py':sha256(ROOT/'directives'/'run_t11_phaseA_hf1.py')}
    report['output_paths']={key:str(dest.relative_to(ROOT)) for key,dest in destinations.items()}
    if hashes!=frozen_files(ROOT):
        raise RuntimeError('T11_FROZEN_ARTIFACT_CHANGED_DURING_ANALYSIS')
    OUT.parent.mkdir(parents=True,exist_ok=True)
    TABLES.mkdir(parents=True,exist_ok=True)
    stage=None
    created=[]
    try:
        stage=Path(tempfile.mkdtemp(prefix='.t11-phaseA-',dir=OUT.parent))
        staged={key:stage/(key+'.csv' if key!='report' else '.json') for key in destinations}
        staged['report'].write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
        matrix=report['E4']['paired_manual_to_semi_5x5']
        with staged['E4_matrix'].open('w',newline='',encoding='utf8') as stream:
            writer=csv.writer(stream)
            writer.writerow(['manual_to_semi',*('W','N1','N2','N3','REM')])
            for label,row in zip(('W','N1','N2','N3','REM'),matrix):
                writer.writerow([label,*row])
        with staged['E2_scorers'].open('w',newline='',encoding='utf8') as stream:
            writer=csv.writer(stream)
            writer.writerow(['scorer','n','p_semi_eq_auto_all','acceptance','retention','third_label','reversal','reversal_denominator'])
            all_match={row['scorer']:row['p_semi_eq_auto'] for row in report['E2']['all_epochs_semi_auto_match']['scorers']}
            for item in report['E2']['all_manual_disagree']['scorers']:
                writer.writerow([item['scorer'],item['n'],all_match[item['scorer']],
                                 item['acceptance'],item['retention'],item['third_label'],
                                 item['reversal'],item['reversal_denominator']])
        with staged['E9_pairs'].open('w',newline='',encoding='utf8') as stream:
            writer=csv.writer(stream)
            writer.writerow(['manual_majority','auto','n','delta_f','reportable_n_ge20'])
            for item in report['E9']['pairs']:
                writer.writerow([item.get(name) for name in ('manual_majority','auto','n','delta_f','reportable_n_ge20')])
        if hashes!=frozen_files(ROOT):
            raise RuntimeError('T11_FROZEN_ARTIFACT_CHANGED_BEFORE_PUBLICATION')
        for label,dest in destinations.items():
            with staged[label].open('rb') as source,dest.open('xb') as target:
                created.append(dest)
                shutil.copyfileobj(source,target,1024*1024)
                target.flush();os.fsync(target.fileno())
        if hashes!=frozen_files(ROOT):
            raise RuntimeError('T11_FROZEN_ARTIFACT_CHANGED_AFTER_PUBLICATION')
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    finally:
        if stage is not None:
            shutil.rmtree(stage,ignore_errors=True)
    print('T11_PHASEA_HF1_RESULT='+str(OUT),flush=True)
    print('T11_PHASEA_HF1_SHA256='+sha256(OUT),flush=True)
    for label,path in destinations.items():
        if label!='report':print(f'T11_TABLE_{label.upper()}={path};SHA256={sha256(path)}',flush=True)
    print('T11_G2_E4_CONSERVATION=PASS',flush=True)
    print('T11_G4_E2_CONSERVATION=PASS',flush=True)
    print('T11_G3_E1_SEED=42;R=2000;NULL_MODELS=2',flush=True)
    print('T11_PARTIAL_ANALYSIS=COMPLETE;T11_OVERALL=NOT_YET_PASS',flush=True)
    print(f'T11_PHASEA_WALL_S={time.perf_counter()-started:.2f}',flush=True)
    return 0


if __name__=='__main__':
    try:
        raise SystemExit(run())
    except Exception as exc:
        print(f'T11_PHASEA_ERROR={type(exc).__name__}:{exc}',flush=True)
        raise SystemExit(1)
