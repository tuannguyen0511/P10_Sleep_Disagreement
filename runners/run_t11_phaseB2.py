"""P10-T11 B2. Offline EDF-channel/env audit, preflight, inference-only YASA M3.

All new outputs are T11-only. No existing file is overwritten.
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
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from analysis_t11_hf1 import (B, SEED, frozen_files, load_inputs, prepare,
                              verify_baseline,align_m2,sha256)
from analysis_t11_b2 import (resolve_channels,inference_yasa,e3b_summary,
                              e7_sensitivity,e8_m3,YASA_VERSION)
from extract_features import _parse_edf_header
from partB_t09 import load_aligned

EXPECTED_PREVIOUS={
 'cache/t11/t11_phaseA.json':'649cd7d5945b4ddfe0e55dc500e8ac06dee809dc215709d2583bcddce42fbab6',
 'paper/tables/t11/t11_E4_matrix.csv':'de7e3733ce0c1af59a74d126eb3fed48b6d764401b420848cadfabc2dcc2cf30',
 'paper/tables/t11/t11_E2_scorers.csv':'ada667c67f817ec988fa8e3f403bdcab85dbce965d960f2bb5386594dd0bd314',
 'paper/tables/t11/t11_E9_pairs.csv':'f65a39515633146d9e6fc751bec0c8c598179e3176078cdb22fc07acf5c0382d',
 'cache/t11/t11_phaseB1.json':'eb600c728903a7b66e43c10d72c79a64198d8bf77469771dbd3f7e4012eeab1b',
 'paper/tables/t11/TableE6_hypnogram.csv':'2a9855da36475c5f39cae7d72f7486b78193f50ad22cc07e348746d679e5e71c',
 'paper/tables/t11/TableE10_jackknife.csv':'1980eb6ce8a7412f4df8011c1e826250b3d56ec479efb9263dc3258b9a35074b',
 'paper/tables/t11/FigE11_data.csv':'def967c43e2de59797ebe7b263fffa194ed276753c4e97074eff1bd961b76303',
}
EXPECTED_EXTRA={
 'cache/t06_pred_psgipa.npz':'0adc93ac426f865150b178d042c72f905b4e92793c63c916fdff87a94f16ef51',
 'cache/t08_val_logits.npz':'2f64dbfc3bc018e49dc642241119582b79f0df747155f9f1ed299d0c427e6648',
}
OUTPUTS={
 'report':ROOT/'cache/t11/t11_phaseB2.json',
 'probabilities':ROOT/'cache/t11/t11_yasa_m3.npz',
}
DEPENDENCIES=('numpy','scipy','torch','lightgbm','scikit-learn','pandas','mne','yasa','antropy')
FROZEN_CONSTRAINTS={
 'numpy':'2.5.4','scipy':'1.18.1','torch':'2.15.0+cpu',
 'lightgbm':'4.7.0','scikit-learn':'1.9.1','pandas':'3.1.1'
}


def _versions() -> dict:
    result={}
    for name in DEPENDENCIES:
        try: result[name]=metadata.version(name)
        except metadata.PackageNotFoundError: result[name]='NOT_INSTALLED'
    return result


def _frozen() -> dict:
    out=frozen_files(ROOT)
    for rel,expected in {**EXPECTED_EXTRA,**EXPECTED_PREVIOUS}.items():
        p=ROOT/rel
        if not p.is_file():raise FileNotFoundError('B2_SOURCE_MISSING='+rel)
        got=sha256(p)
        if got!=expected:
            raise RuntimeError('B2_SOURCE_HASH_MISMATCH='+rel)
        out[rel]=got
    return out


def _montages(t07:dict) -> tuple[dict[str,Path],list[dict]]:
    root=ROOT.parent/'data_raw/psg-ipa/1.0.0/Sleep_stages/PSG'
    paths=sorted(root.glob('*.edf')) if root.is_dir() else []
    expected=set(t07['sample']['per_psg'])
    if len(paths)!=5 or set(p.stem for p in paths)!=expected:
        raise RuntimeError('B2_PSG_EDF_INVENTORY_NOT_EXACT_FIVE')
    summary=[]
    for k,p in enumerate(paths):
        hdr=_parse_edf_header(p)
        channels=resolve_channels(list(hdr['labels']))
        n=int(float(hdr['n_records'])*float(hdr['record_sec'])//30)
        frozen_total=int(t07['sample']['per_psg'][p.stem]['total'])
        if n!=frozen_total:
            raise RuntimeError('B2_EDF_T07_EPOCH_GRID_DIFFERENCE='+p.stem)
        rates={kind:float(hdr['samples_per_record'][hdr['labels'].index(c)]/hdr['record_sec'])
               for kind,c in channels.items() if kind in ('eeg','eog','emg')}
        if any(v<81 for v in rates.values()):
            raise RuntimeError('B2_YASA_CHANNEL_SAMPLING_RATE_BELOW_81_HZ='+p.stem)
        summary.append({'psg_id':'PSG_'+str(k+1),'n_original_epochs':n,
                        'channels':channels,'fs_hz':rates,'epoch_grid':'30s_from_EDF_start'})
    return {p.stem:p for p in paths},summary


def _check_environment(versions:dict,strict:bool) -> None:
    if sys.version_info <(3,11):raise RuntimeError('B2_YASA_NEEDS_PYTHON_3_11_OR_HIGHER')
    for name,expected in FROZEN_CONSTRAINTS.items():
        if versions[name]!=expected:
            raise RuntimeError(f'B2_ENV_FROZEN_VERSION_CHANGE={name};expected={expected};got={versions[name]}')
    if strict:
        for name in ('mne','yasa','antropy'):
            if versions[name]=='NOT_INSTALLED':raise RuntimeError('B2_DEPENDENCY_NOT_INSTALLED='+name)
        if versions['yasa']!=YASA_VERSION:
            raise RuntimeError('B2_YASA_VERSION_NOT_PINNED='+versions['yasa'])


def _input_paths()->dict:
    cache=ROOT/'cache'
    return {
        't07_report':cache/'t07_partA.json','t08_report':cache/'t08_metrics.json',
        'votes':cache/'t07_votes.npz','t08_pred':cache/'t08_pred_psgipa.npz',
        't06_pred':cache/'t06_pred_psgipa.npz','val':cache/'t08_val_logits.npz'}


def _read_oof(a:dict,t09:dict)->np.ndarray:
    with np.load(ROOT/'cache/t09_hb1_oof.npz',allow_pickle=False) as z:
        if not {'baseline_score','psg_id','epoch_idx','ambiguous'}.issubset(z.files):
            raise RuntimeError('B2_FROZEN_OOF_MISSING_KEYS')
        ids=z['psg_id'].astype(str)
        idx=np.asarray(z['epoch_idx'])
        if not np.array_equal(ids,a['ids']) or not np.array_equal(idx,a['epoch']):
            raise RuntimeError('B2_FROZEN_OOF_MISALIGNED')
        return np.asarray(z['baseline_score'],float).copy()


def _publish(report:dict,p:np.ndarray,a:dict,prior:dict,frozen:dict):
    if any(x.exists() for x in OUTPUTS.values()):
        raise FileExistsError('B2_OUTPUT_ALREADY_EXISTS_NO_OVERWRITE')
    report['inputs_sha256']=frozen
    report['previous_t11_sha256']=prior
    report['scripts_sha256']={rel:sha256(ROOT/rel) for rel in
             ('src/analysis_t11_b2.py','directives/run_t11_phaseB2.py')}
    stage=None
    created=[]
    try:
        stage=Path(tempfile.mkdtemp(prefix='.t11-phaseB2-',dir=ROOT/'cache/t11'))
        temp_json=stage/'report.json';temp_npz=stage/'m3.npz'
        temp_json.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
        np.savez_compressed(temp_npz, probs_m3=p.astype('f4'),
                             psg_id=a['ids'].astype('U32'),epoch_idx=a['epoch'].astype('i4'))
        with np.load(temp_npz,allow_pickle=False) as check:
            if check['probs_m3'].shape!=(5111,5):
                raise RuntimeError('B2_NPZ_READBACK_SHAPE_FAIL')
        if _frozen()!=frozen:
            raise RuntimeError('B2_FROZEN_CHANGED_BEFORE_PUBLISH')
        for key,source in [('report',temp_json),('probabilities',temp_npz)]:
            dest=OUTPUTS[key]
            with source.open('rb') as src,dest.open('xb') as dst:
                created.append(dest)
                shutil.copyfileobj(src,dst,1024*1024);dst.flush();os.fsync(dst.fileno())
        if _frozen()!=frozen:raise RuntimeError('B2_FROZEN_CHANGED_AFTER_PUBLISH')
    except BaseException:
        for pth in created: pth.unlink(missing_ok=True)
        raise
    finally:
        if stage is not None:shutil.rmtree(stage,ignore_errors=True)


def main()->int:
    parser=argparse.ArgumentParser(description='P10-T11 Phase B2 YASA M3 E7/E8 post hoc')
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--env-audit',action='store_true')
    mode.add_argument('--preflight-only',action='store_true')
    mode.add_argument('--run',action='store_true')
    parser.add_argument('--preflight-reviewed',action='store_true')
    args=parser.parse_args()
    if args.run and not args.preflight_reviewed:
        raise ValueError('B2_REAL_RUN_REQUIRES_PREFLIGHT_REVIEWED')
    t0=time.perf_counter()
    print('T11_B2_START=YES;POSTHOC=YES;INFERENCE_ONLY=YES;NO_TRAINING=YES;SEED=42',flush=True)
    frozen=_frozen()
    t07,t09,inputs=load_inputs(ROOT)
    totals={k:int(v['total']) for k,v in t07['sample']['per_psg'].items()}
    a=prepare(inputs['v'],totals)
    g1=verify_baseline(a,t07,t09)
    p_m2=align_m2(a,inputs['m2'])
    psgs,montage=_montages(t07)
    vers=_versions()
    print('T11_B2_G1='+json.dumps(g1,separators=(',',':')),flush=True)
    print('T11_B2_PSG_MONTAGE='+json.dumps(montage,ensure_ascii=False,separators=(',',':')),flush=True)
    print('T11_B2_VERSIONS='+json.dumps(vers,separators=(',',':')),flush=True)
    _check_environment(vers,strict=not args.env_audit)
    print('T11_B2_FROZEN_HASHES=PASS;T11_B2_PRIOR_SHA=PASS',flush=True)
    if args.env_audit:
        if vers['yasa']=='NOT_INSTALLED':
            print('T11_B2_INSTALL_REQUIRED=YES;INSTALL_NOT_EXECUTED=YES',flush=True)
        print('T11_B2_ENV_AUDIT_COMPLETE=YES;OUTPUT_WRITTEN=NO;INFERENCE_EXECUTED=NO',flush=True)
        return 0
    # The frozen T09 loader reuses T09 test definitions and validates original source alignment.
    a09=load_aligned(_input_paths())
    if a09['n']!=5111 or not np.array_equal(a09['v']['psg_id'].astype(str),a['ids']) or not np.array_equal(a09['v']['epoch_idx'],a['epoch']):
        raise RuntimeError('B2_T09_ALIGNMENT_FAIL')
    if not np.allclose(a09['probs']['M2'],p_m2,atol=1e-6,rtol=0):
        raise RuntimeError('B2_M2_ALIGNMENT_DIFFERENCE')
    oof=_read_oof(a,t09)
    if args.preflight_only:
        print('T11_B2_PREFLIGHT_PASS=YES;OUTPUT_WRITTEN=NO;INFERENCE_EXECUTED=NO',flush=True)
        print('T11_B2_PREFLIGHT_WALL_S='+str(round(time.perf_counter()-t0,2)),flush=True)
        return 0
    if any(dest.exists() for dest in OUTPUTS.values()):
        raise FileExistsError('B2_RESULT_EXISTS_REFUSE_OVERWRITE')
    print('T11_B2_YASA_INFERENCE=START;PSG=5',flush=True)
    prob,details=inference_yasa(psgs,a)
    print('T11_B2_YASA_PROBA_ALIGNMENT=PASS;EPOCHS=5111',flush=True)
    print('T11_B2_ANALYSIS=E3b_HB1_HB3_S4_HB4',flush=True)
    e3=e3b_summary(a09,prob,t09,oof,n_boot=B)
    print('T11_B2_ANALYSIS=E7_M1_M2_M3',flush=True)
    e7=e7_sensitivity(a09,{'M1':a09['probs']['M1'],'M2':a09['probs']['M2'],'M3':prob})
    print('T11_B2_ANALYSIS=E8_M3',flush=True)
    e8=e8_m3(a,prob,n_boot=B)
    if len(details)!=5 or prob.shape!=(5111,5) or np.max(np.abs(prob.sum(axis=1)-1))>1e-5:
        raise RuntimeError('B2_G6_PROB_OR_PSG_ACCEPTANCE_FAILED')
    if int(e8['n_S7'])!=494:
        raise RuntimeError('B2_G1_S7_DRIFT')
    report={'task':'P10-T11','phase':'B2_POSTHOC_YASA', 'G1':g1,
            'G6':'YASA_5111_EPOCHS_PROBABILITY_SUM_PASS',
            'E3b':e3,'E7':e7,'E8_M3':e8,
            'version':vers,'channel_metadata':details,
            'model_training':'NO','inference_on_PSGIPA':'YES',
            'independent_training_overlap':'NOT_VERIFIED',
            'seed':SEED,'bootstrap_B':B,'block_length':10,
            'limitations':['Five PSGs; model training cohort overlap not provably excluded',
                           'YASA classifier only inference; no calibration fitted to PSG-IPA',
                           'E7 quintile cells share PSG and should not be treated as 25 independent PSGs',
                           'T11 post hoc; not a replacement for T01-T10 preregistered findings']}
    # Mask original PSG identifiers in public JSON. The local NPZ preserves IDs only
    # to support exact private epoch alignment during later analyses.
    anonymous={name:'PSG_'+str(j+1) for j,name in enumerate(a['names'])}
    def mask_psg_ids(value):
        if isinstance(value,dict):
            return {k:mask_psg_ids(v) for k,v in value.items()}
        if isinstance(value,list):
            return [mask_psg_ids(v) for v in value]
        if isinstance(value,str):
            return anonymous.get(value,value)
        return value
    report=mask_psg_ids(report)
    _publish(report,prob,a,{k:sha256(ROOT/k) for k in EXPECTED_PREVIOUS},frozen)
    for name,path in OUTPUTS.items():
        print(f'T11_B2_OUTPUT_{name.upper()}={path};SHA256={sha256(path)}',flush=True)
    print('T11_B2_ANALYSIS_PASS=YES;T11_OVERALL=NOT_YET_ACCEPTED',flush=True)
    print('T11_B2_WALL_S='+str(round(time.perf_counter()-t0,2)),flush=True)
    return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as exc:
        print(f'T11_B2_ERROR={type(exc).__name__}:{exc}',flush=True)
        raise SystemExit(1)
