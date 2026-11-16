"""P10-T11 B2 dual-montage release, Director-approved 2026-11-16.

Read-only --env-audit / --preflight-only. --run writes exclusively into T11.
Do not install packages or change any frozen T01-T10 or Phase A/B1 files.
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
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'directives'))

from analysis_t11_hf1 import (B, SEED, load_inputs, prepare, verify_baseline,
                              align_m2, sha256)
from analysis_t11_b2_dual import (MODES, APPROVAL_DATE, validate_montages,
                                  infer_dual_montage, dual_analysis, YASA_VERSION)
from extract_features import _parse_edf_header
from partB_t09 import load_aligned
from run_t11_phaseB2 import (_frozen, _input_paths, _read_oof, _versions,
                               _check_environment, EXPECTED_PREVIOUS,
                               FROZEN_CONSTRAINTS)

OUT = {
    'report': ROOT/'cache/t11/t11_phaseB2_dual.json',
    'probs': ROOT/'cache/t11/t11_yasa_m3_dual.npz',
}
BASE_B2_SHA = {
    'src/analysis_t11_b2.py': 'fa6e610481193abb22c4730d41ca90d161f15c4c729df722ed0058649a10a138',
    'directives/run_t11_phaseB2.py': 'fc932133a12abf215f38a763acf132dc25fc40b44bfec3260ad5086611690903',
}
SCRIPTS = ('src/analysis_t11_b2_dual.py',
           'directives/run_t11_phaseB2_dual.py',
           'directives/test_t11_b2_dual_synthetic.py')


def _sources(t07: dict) -> tuple[dict[str, Path], list[dict]]:
    root = ROOT.parent/'data_raw/psg-ipa/1.0.0/Sleep_stages/PSG'
    names = sorted(t07['sample']['per_psg'])
    paths = sorted(root.glob('*.edf')) if root.is_dir() else []
    if len(paths) != 5 or [p.stem for p in paths] != names:
        raise RuntimeError('B2D_PSG_EDF_FIVE_RECORDINGS_NOT_ALIGNED')
    psgs = dict(zip(names, paths))
    totals = {k: int(t07['sample']['per_psg'][k]['total']) for k in names}
    return psgs, validate_montages(psgs, names, totals, _parse_edf_header)


def _frozen_control_snapshot(frozen: dict, versions: dict) -> None:
    if _frozen() != frozen:
        raise RuntimeError('B2D_FROZEN_HASH_CHANGED')
    actual = _versions()
    for name in FROZEN_CONSTRAINTS:
        if actual[name] != versions[name]:
            raise RuntimeError('B2D_PROTECTED_VERSION_CHANGED='+name)


def _publish(result: dict, probs: dict, a: dict,
             frozen: dict, versions: dict) -> dict:
    """Stage and exclusive publish, rollback only newly created files on error."""
    if any(p.exists() for p in OUT.values()):
        raise FileExistsError('B2D_OUTPUT_ALREADY_EXISTS_NO_OVERWRITE')
    outdir = ROOT/'cache/t11'
    outdir.mkdir(parents=True, exist_ok=True)
    result['frozen_sha256'] = frozen
    result['script_sha256'] = {name: sha256(ROOT/name) for name in SCRIPTS}
    result['preexisting_t11_sha256'] = {
        name: sha256(ROOT/name) for name in EXPECTED_PREVIOUS}
    stage = None
    created = []
    try:
        stage = Path(tempfile.mkdtemp(prefix='.t11-b2d-', dir=outdir))
        jpath = stage/'report.json'; npath = stage/'prob.npz'
        jpath.write_text(json.dumps(result, indent=2, ensure_ascii=False,
                                    allow_nan=False)+'\n', encoding='utf-8')
        np.savez_compressed(npath, probs_main=probs['main'].astype('f4'),
                            probs_F4=probs['F4'].astype('f4'),
                            psg_id=a['ids'].astype('U32'),
                            epoch_idx=a['epoch'].astype('i4'))
        with np.load(npath, allow_pickle=False) as z:
            assert set(z.files) == {'probs_main','probs_F4','psg_id','epoch_idx'}
            for mode,key in (('main','probs_main'),('F4','probs_F4')):
                p = z[key].astype('f8')
                if (p.shape != (5111,5) or not np.isfinite(p).all() or
                    np.max(np.abs(p.sum(1)-1)) > 1e-5):
                    raise RuntimeError('B2D_STAGED_PROB_SHAPE_OR_SUM_FAIL='+mode)
        _frozen_control_snapshot(frozen, versions)
        for name, staged in (('report',jpath),('probs',npath)):
            dst = OUT[name]
            with staged.open('rb') as src, dst.open('xb') as output:
                created.append(dst)
                shutil.copyfileobj(src, output, 1024*1024)
                output.flush(); os.fsync(output.fileno())
        _frozen_control_snapshot(frozen, versions)
        return {name:sha256(path) for name,path in OUT.items()}
    except BaseException:
        for p in created:
            p.unlink(missing_ok=True)
        raise
    finally:
        if stage is not None:
            shutil.rmtree(stage, ignore_errors=True)


def _public_rec(value, replacements: dict[str,str]):
    if isinstance(value, dict):
        return {_public_rec(k, replacements): _public_rec(v, replacements)
                for k,v in value.items()}
    if isinstance(value, list):
        return [_public_rec(v, replacements) for v in value]
    if isinstance(value, str):
        return replacements.get(value, value)
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description='P10-T11 B2 dual montage YASA; no training')
    m = parser.add_mutually_exclusive_group(required=True)
    m.add_argument('--env-audit', action='store_true')
    m.add_argument('--preflight-only', action='store_true')
    m.add_argument('--run', action='store_true')
    parser.add_argument('--preflight-reviewed', action='store_true')
    args = parser.parse_args()
    if args.run and not args.preflight_reviewed:
        raise RuntimeError('B2D_RUN_REQUIRES_DIRECTOR_PREFLIGHT_REVIEWED')
    t0 = time.perf_counter()
    print('T11_B2D_START=YES;MONTAGE=DIRECTOR_APPROVED;POSTHOC=YES;NO_YASA_TRAINING=YES;SEED=42', flush=True)
    for name, expected_sha in BASE_B2_SHA.items():
        if not (ROOT/name).is_file() or sha256(ROOT/name) != expected_sha:
            raise RuntimeError('B2D_PREDECESSOR_SOURCE_SHA_CHANGED='+name)
    frozen = _frozen()
    t07, t09, inputs = load_inputs(ROOT)
    totals = {k:int(v['total']) for k,v in t07['sample']['per_psg'].items()}
    a = prepare(inputs['v'], totals)
    g1 = verify_baseline(a, t07, t09)
    p_m2 = align_m2(a, inputs['m2'])
    psgs, channel_audit = _sources(t07)
    versions = _versions()
    _check_environment(versions, strict=not args.env_audit)
    print('T11_B2D_G1='+json.dumps(g1,separators=(',',':')),flush=True)
    print('T11_B2D_CHANNELS='+json.dumps(channel_audit,ensure_ascii=False,separators=(',',':')),flush=True)
    print('T11_B2D_DEPENDENCIES='+json.dumps(versions,separators=(',',':')),flush=True)
    print('T11_B2D_FROZEN_INPUT_SHA=PASS;DIRECTOR_DATE='+APPROVAL_DATE,flush=True)
    if args.env_audit:
        print('T11_B2D_ENV_AUDIT_PASS=YES;INFERENCE=NO;OUTPUT=NO',flush=True)
        return 0
    a09 = load_aligned(_input_paths())
    if (a09['n'] != 5111 or a['n'] != 5111 or
        not np.array_equal(a09['v']['psg_id'].astype(str),a['ids']) or
        not np.array_equal(a09['v']['epoch_idx'], a['epoch']) or
        not np.allclose(a09['probs']['M2'],p_m2,atol=1e-6,rtol=0)):
        raise RuntimeError('B2D_T09_OR_EPOCH_ALIGNMENT_FAIL')
    baseline_scores = _read_oof(a,t09)
    if args.preflight_only:
        print('T11_B2D_PREFLIGHT_PASS=YES;N=5111;MODES=main,F4;INFERENCE=NO;OUTPUT=NO',flush=True)
        return 0
    if any(p.exists() for p in OUT.values()):
        raise FileExistsError('B2D_OUTPUT_ALREADY_EXISTS_REFUSE_RERUN')
    print('T11_B2D_YASA_INFERENCE=START;TWO_VARIANTS=YES',flush=True)
    probs, observations = infer_dual_montage(psgs,a)
    for mode in MODES:
        print(f'T11_B2D_INFERENCE_MODE={mode};N={len(probs[mode])};PROB_SUM=PASS',flush=True)
    print('T11_B2D_ANALYSES=E3b_E7_E8;T09_FUNCTIONS_REUSED=YES',flush=True)
    comparison = dual_analysis(a09, a, probs, t09, baseline_scores, n_boot=B)
    s4 = comparison['S4_montage_comparison']
    print('T11_B2D_S4='+json.dumps(s4,separators=(',',':')),flush=True)
    print('T11_B2D_PSG1_MAIN_KAPPA='+str(comparison['variants']['main']['E3b']['PSG_1_kappa']['kappa_vs_manual_majority']),flush=True)
    print('T11_B2D_PSG1_F4_KAPPA='+str(comparison['variants']['F4']['E3b']['PSG_1_kappa']['kappa_vs_manual_majority']),flush=True)
    report = {
        'task':'P10-T11', 'phase':'B2_DUAL_MONTAGE_POSTHOC',
        'director_approval':'APPROVED_WITH_MODIFICATION', 'approval_date':APPROVAL_DATE,
        'primary_variant':'main', 'sensitivity_variant':'F4',
        'G1':g1, 'G6':'YASA_BOTH_MODES_5111_EPOCHS_PROBABILITY_PASS',
        'E3b_main':comparison['variants']['main']['E3b'],
        'E3b_F4':comparison['variants']['F4']['E3b'],
        'E7_main':comparison['variants']['main']['E7'],
        'E7_F4':comparison['variants']['F4']['E7'],
        'E8_main':comparison['variants']['main']['E8_M3'],
        'E8_F4':comparison['variants']['F4']['E8_M3'],
        'S4_montage_comparison':s4,
        'channel_metadata': observations, 'preflight_channel_audit':channel_audit,
        'metadata_argument':None,'age_provided':False,'sex_provided':False,
        'preprocessing':'YASA default; no user filtering or rereferencing',
        'inference_only':True,'YASA_training_on_PSGIPA':False,
        'HB1_LoPO_logistic':'Existing frozen T09 ambiguity-analysis method (distinct from YASA training)',
        'YASA_training_subject_overlap':'UNVERIFIED',
        'versions':versions, 'bootstrap_seed':SEED,'bootstrap_B':B, 'bootstrap_block':10,
        'limitations':[
            'Two approved EEG montages, including per-recording central montage in main analysis.',
            'F4 sensitivity is not selected based on result; report both S4 signs.',
            'YASA training cohort overlap with PSG-IPA cannot be verified by channel audit.',
            'Only five independent PSG recordings; scorer-level and quintile estimates are clustered.',
            'All T11 work is post hoc and must not replace preregistered T01-T10 results.',
            'The five-PSG default-metadata YASA runs do not pass age or sex.']}
    anonymize={name:'PSG_'+str(i+1) for i,name in enumerate(a['names'])}
    report=_public_rec(report,anonymize)
    out_hashes=_publish(report,probs,a,frozen,versions)
    for label,digest in out_hashes.items():
        print(f'T11_B2D_OUTPUT_{label.upper()}={OUT[label]};SHA256={digest}',flush=True)
    print('T11_B2D_ANALYSIS_PASS=YES;T11_OVERALL=NOT_YET_ACCEPTED',flush=True)
    print('T11_B2D_WALL_S='+str(round(time.perf_counter()-t0,2)),flush=True)
    return 0


if __name__=='__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'T11_B2D_ERROR={type(exc).__name__}:{exc}',flush=True)
        raise SystemExit(1)
