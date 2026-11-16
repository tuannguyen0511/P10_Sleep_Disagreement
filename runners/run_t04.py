"""P10-T04 PC-A runner. Preflight first, one soft training, PSG-IPA evaluation only.

Usage:
  python -I P10_Sleep_Disagreement/directives/run_t04.py --preflight-only
  # inspect preflight channels and stages before authorizing
  python -I P10_Sleep_Disagreement/directives/run_t04.py --run --preflight-reviewed

A partial failure after writing the soft model can be resumed safely: existing
soft model is reused, NEVER retrained or overwritten. Frozen T03 is read-only.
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

import h5py
import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'))
from extract_psgipa import preflight_psgipa,extract_psgipa_epochs
from train_soft_cnn import train_soft_cnn
from eval_hypotheses import evaluate_h1_h2_h3
from model_cnn import TinyCNN1D
from sleep_splits import canonical_subject_id

ROOT = Path(str(_T11R_ROOT))
C = ROOT/'cache'
RAW_H5=C/'sleep_edfx_raw.h5'
FEAT_H5=C/'sleep_edfx_features.h5'
SPLIT_JSON=C/'edfx_splits_s42.json'
PSGIPA_DIR=Path(str(_T11R_ROOT.parent / 'data_raw' / 'psg-ipa' / '1.0.0' / 'Sleep_stages'))
PSGIPA_H5=C/'psg_ipa_data.h5'
MODEL_HARD=C/'cnn_hard_s42.pt'
MODEL_SOFT=C/'cnn_soft_s42.pt'
METRICS_HARD=C/'t03_metrics.json'
SOFT_TRAIN_REPORT=C/'t04_soft_training.json'
RESULTS_OUT=C/'t04_results.json'


def _hash(path:Path)->str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def _publish_no_replace(tmp:Path,dest:Path)->None:
    if dest.exists():raise FileExistsError(f'OUTPUT_EXISTS_NO_REPLACE={dest}')
    try:os.link(tmp,dest)
    except OSError:
        with tmp.open('rb') as r,dest.open('xb') as w:
            shutil.copyfileobj(r,w,8*1024*1024)
            w.flush();os.fsync(w.fileno())


def _json_no_replace(obj:dict,dest:Path)->None:
    tmp=dest.with_name(f'.{dest.name}.partial.{os.getpid()}')
    if tmp.exists() or dest.exists():raise FileExistsError(f'JSON_OUTPUT_EXISTS={dest}')
    try:
        with tmp.open('x',encoding='utf8',newline='\n') as f:
            json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
            f.write('\n');f.flush();os.fsync(f.fileno())
        _publish_no_replace(tmp,dest)
    finally:
        if tmp.exists():tmp.unlink()


def _frozen_preflight()->None:
    for file in (RAW_H5,FEAT_H5,SPLIT_JSON,MODEL_HARD,METRICS_HARD):
        if not file.is_file():raise FileNotFoundError(f'FROZEN_INPUT_MISSING={file}')
    frozen=json.loads(METRICS_HARD.read_text(encoding='utf8'))
    if not frozen.get('G1_kappa_pass') or float(frozen['kappa'])<.70:
        raise ValueError('FROZEN_T03_HARD_G1_NOT_PASSED')
    split=json.loads(SPLIT_JSON.read_text(encoding='utf8'))
    if split.get('seed')!=42:raise ValueError('FROZEN_SPLIT_SEED_INVALID')
    parts=[split[k] for k in ('train','val','test')]
    ids=[set(map(canonical_subject_id,part)) for part in parts]
    if len(set(sum(parts,[]))) != sum(len(p) for p in parts) or any(ids[i]&ids[j] for i in range(3) for j in range(i+1,3)):
        raise ValueError('FROZEN_SPLIT_SUBJECT_OVERLAP')
    with h5py.File(RAW_H5,'r') as raw,h5py.File(FEAT_H5,'r') as feat:
        if len(raw['data'])!=197 or set(raw['data'])!=set(feat['data']) or set(raw['data'])!=set(sum(parts,[])):
            raise ValueError('FROZEN_197_GROUP_SCHEMA_INVALID')
        if float(raw['meta/fs'][()])!=100. or float(raw['meta/epoch_sec'][()])!=30.:
            raise ValueError('FROZEN_RAW_H5_FS_EPOCH_INVALID')
    ck=torch.load(MODEL_HARD,map_location='cpu',weights_only=True)
    if ck.get('architecture')!='TinyCNN1D':raise ValueError('INVALID_HARD_CHECKPOINT')
    TinyCNN1D(5).load_state_dict(ck['state_dict'],strict=True)
    print(f'FROZEN_T03_HARD_KAPPA={float(frozen["kappa"]):.6f};'
          f'EDFX_GROUPS=197;SUBJECT_SPLIT={len(ids[0])},{len(ids[1])},{len(ids[2])};OVERLAP=0',flush=True)
    print('FROZEN_T03_MODEL_READ_ONLY=YES;T02_NOT_RETRAINED=YES',flush=True)


def _soft_checkpoint()->None:
    if MODEL_SOFT.exists():
        ck=torch.load(MODEL_SOFT,map_location='cpu',weights_only=True)
        if ck.get('architecture')!='TinyCNN1D' or ck.get('epsilon')!=0.1 or ck.get('seed')!=42:
            raise ValueError('EXISTING_SOFT_CHECKPOINT_INVALID')
        TinyCNN1D(5).load_state_dict(ck['state_dict'],strict=True)
        print('T04_EXISTING_SOFT_MODEL_VALID=YES;RETRAIN=NO',flush=True)
        return
    if SOFT_TRAIN_REPORT.exists():
        raise FileExistsError('SOFT_TRAIN_REPORT_EXISTS_BUT_MODEL_MISSING;STOP')
    print('T04_SOFT_TRAINING_START=YES;ONE_SEED_ONE_TRAIN',flush=True)
    payload=train_soft_cnn(str(RAW_H5),str(SPLIT_JSON),seed=42,
                           epochs_max=50,patience=10,batch_size=256,lr=1e-3,
                           features_h5=str(FEAT_H5))
    state=payload.pop('checkpoint')
    if state is None:raise RuntimeError('NO_SOFT_BEST_CHECKPOINT')
    tmp=MODEL_SOFT.with_name(f'.{MODEL_SOFT.name}.partial.{os.getpid()}')
    if tmp.exists():raise FileExistsError('SOFT_CHECKPOINT_PARTIAL_ALREADY_EXISTS')
    try:
        torch.save({'state_dict':state,'seed':42,'architecture':'TinyCNN1D',
                    'epsilon':0.1,'best_epoch':payload['best_epoch']},tmp)
        ck=torch.load(tmp,map_location='cpu',weights_only=True)
        TinyCNN1D(5).load_state_dict(ck['state_dict'],strict=True)
        _publish_no_replace(tmp,MODEL_SOFT)
        print('T04_SOFT_MODEL_SAVED_READBACK=PASS',flush=True)
    finally:
        if tmp.exists():tmp.unlink()
    payload.update({'frozen_t03_hard_sha256':_hash(MODEL_HARD),
                    'frozen_split_sha256':_hash(SPLIT_JSON),
                    'psgipa_train_samples':0,'soft_checkpoint_sha256':_hash(MODEL_SOFT)})
    _json_no_replace(payload,SOFT_TRAIN_REPORT)
    print(f'T04_SOFT_TRAIN_COMPLETE=YES;EPOCHS_RUN={payload["epochs_run"]};'
          f'BEST_EPOCH={payload["best_epoch"]};TRAIN_WALL_S={payload["train_wall_s"]:.2f}',flush=True)


def main()->int:
    parser=argparse.ArgumentParser(description='P10-T04 frozen soft training and multi-rater evaluation')
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--preflight-only',action='store_true')
    group.add_argument('--run',action='store_true')
    group.add_argument('--eval-only',action='store_true',help='Evaluation only, never train')
    parser.add_argument('--preflight-reviewed',action='store_true',
                        help='Operator confirms PSG-IPA channel/stage preflight reviewed')
    args=parser.parse_args()
    print('P10_T04_CPU_ONLY=YES;SEED=42;PSGIPA_EVALUATION_ONLY=YES;HMC_READ=NO;CAP_READ=NO',flush=True)
    if torch.cuda.is_available():
        print('NOTICE_CUDA_PRESENT_BUT_NOT_USED=YES',flush=True)
    _frozen_preflight()
    preflight_psgipa(str(PSGIPA_DIR))
    if args.preflight_only:
        print('T04_PREFLIGHT_ONLY_PASS=YES;SOFT_TRAINING_EXECUTED=NO;PSG_WAVEFORM_READ=NO',flush=True)
        return 0
    if not args.preflight_reviewed:
        raise ValueError('REQUIRES_EXPLICIT_FLAG_--preflight-reviewed_AFTER_OPERATOR_REVIEW')
    if RESULTS_OUT.exists():
        raise FileExistsError(f'T04_RESULTS_ALREADY_EXIST_REFUSE_REEVAL={RESULTS_OUT}')
    if args.run:
        _soft_checkpoint()
    elif not MODEL_SOFT.exists():
        raise FileNotFoundError('SOFT_MODEL_MISSING_FOR_EVAL_ONLY')
    if not PSGIPA_H5.exists():
        extract_psgipa_epochs(str(PSGIPA_DIR),str(PSGIPA_H5),eeg_channel_hint='F4')
    else:
        with h5py.File(PSGIPA_H5,'r') as h5:
            if len(h5['data'])!=5 or not bool(h5['meta'].attrs.get('manual_only',False)):
                raise ValueError('EXISTING_PSGIPA_H5_SCHEMA_INVALID')
        print('PSGIPA_EXISTING_EVALUATION_H5_REUSED=YES',flush=True)
    result=evaluate_h1_h2_h3(str(MODEL_HARD),str(MODEL_SOFT),str(PSGIPA_H5),
                             str(RAW_H5),str(FEAT_H5),str(SPLIT_JSON),n_boot=1000,seed=42)
    result['provenance']={'hard_model_sha256':_hash(MODEL_HARD),
                          'soft_model_sha256':_hash(MODEL_SOFT),
                          'split_sha256':_hash(SPLIT_JSON),
                          'pipeline_version':'P10-T04-v1',
                          'psgipa_h5_rows':result['psgipa_summary']['n_epochs']}
    _json_no_replace(result,RESULTS_OUT)
    print(f'P10_T04_RESULTS_OUT={RESULTS_OUT}',flush=True)
    print(f'G2_H1_EPOCH_CRITERION={"PASS" if result["h1"]["pass_epoch_definition"] else "FAIL"}',flush=True)
    print(f'G3_H2_EPOCH_CRITERION={"PASS" if result["h2"]["pass"] else "FAIL"}',flush=True)
    print(f'H3_DESCRIPTIVE_PASS={result["h3"]["pass"]};NOT_INFERENTIAL=YES',flush=True)
    print('T04_COMPLETED=YES;RETRAINING_T03=NO;PSGIPA_TRAIN_EXAMPLES=0',flush=True)
    return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as exc:
        print(f'T04_ERROR={type(exc).__name__}: {exc}',flush=True)
        raise SystemExit(1)
