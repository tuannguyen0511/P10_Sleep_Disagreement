"""P10-T08 fixed single-seed CPU pipeline, zero interactive prompts.

--preflight-only | --extract | --train M1|M2 | --evaluate
No T07 votes, no PSG-IPA network training, no model-entropy/HB analysis.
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
from audit_t06 import file_sha256
from extract_hmc import preflight,extract_all
from train_t08 import split_hmc,train_one,evaluate_models,set_seed

ROOT=Path(str(_T11R_ROOT.parent))
PRJ=ROOT/'P10_Sleep_Disagreement'
CACHE=PRJ/'cache'
HMC=ROOT/'data_raw'/'hmc-sleep-staging'/'1.1'
PSGIPA=ROOT/'data_raw'/'psg-ipa'/'1.0.0'/'Sleep_stages'
HMC_H5=CACHE/'hmc_raw3.h5'
PSG_H5=CACHE/'psgipa_raw3.h5'
FROZEN_PSG=CACHE/'psg_ipa_data.h5'
SPLIT=CACHE/'hmc_splits_s42.json'
M1=CACHE/'m1_hmc_f4_s42.pt'
M2=CACHE/'m2_hmc_3ch_s42.pt'
VAL=CACHE/'t08_val_logits.npz'
PRED=CACHE/'t08_pred_psgipa.npz'
REPORT=CACHE/'t08_metrics.json'
LOCK=CACHE/'.t08_evaluation_started.json'


def check_prerequisites():
    a=CACHE/'t06_audit.json';b=CACHE/'t07_partA.json'
    for p in (a,b,FROZEN_PSG):
        if not p.is_file():raise FileNotFoundError(f'T08_FROZEN_INPUT_MISSING={p}')
    x=json.loads(a.read_text(encoding='utf8'))
    y=json.loads(b.read_text(encoding='utf8'))
    if x.get('G4',{}).get('overall')!='PASS' or y.get('preregistration',{}).get('locked') is not True:
        raise RuntimeError('T08_T06_G4_OR_T07_PREREG_NOT_FROZEN')
    if y.get('task')!='P10-T07': raise RuntimeError('T08_T07_RESULT_NOT_EXPECTED')
    # No opening, importing or inspection of t07_votes.npz.
    print(f'T08_FROZEN_T06_SHA256={file_sha256(a)};T07_REPORT_SHA256={file_sha256(b)}',flush=True)
    return x,y


def _addenda(t06:dict,t07:dict):
    """Report only from FROZEN aggregate JSON; never reconstruct T07 votes."""
    ha=t07['HA2'];h3=t07['HA3'];d=t07['D'];ha4=t07['HA4']
    s1=t07['S1']
    print('T08_T07_ADDENDUM_S1_DEFINITION=HIGH_MINUS_LOW_TERTILE_CONTRAST_WITHIN_AUTO_AGREES_AND_DISAGREES',flush=True)
    for group,val in s1.items():
        print('T08_T07_ADDENDUM_S1_'+group.upper()+'='+json.dumps(val),flush=True)
    print('T08_T07_ADDENDUM_S1_TERTILE_SUBGROUP_MEANS=NOT_IN_FROZEN_JSON;'
          'NO_T07_VOTES_ACCESS_IN_T08;DEFER_UNTIL_DIRECTOR_AUTHORIZES_SEPARATE_ANALYSIS',flush=True)
    print('T08_T07_ADDENDUM_EFFECTS_BY_PSG='+json.dumps({k:t07[k]['per_psg'] for k in ('HA1','HA2','HA3')}),flush=True)
    print('T08_T07_ADDENDUM_TERTILES='+json.dumps({'thresholds':ha['thresholds'],'size_and_means':ha['tertile']}),flush=True)
    print('T08_T07_ADDENDUM_S7_S10='+json.dumps({'total_S7':h3['s7_n'],'total_S10':h3['s10_n'],
      'per_psg':{k:{'S7':v['s7_epochs'],'S10':v['s10_epochs']} for k,v in d['per_psg'].items()}}),flush=True)
    print('T08_T07_ADDENDUM_SENSITIVITY='+json.dumps({k:{
      'block20':t07[k]['ci95_block20'],'block40':t07[k]['ci95_block40']}
      for k in ('HA1','HA2','HA3')}),flush=True)
    ds=ha4['d_values']
    print(f'T08_T07_ADDENDUM_HA4_D_VALUES={json.dumps(ds)};N_POSITIVE={sum(v>0 for v in ds)}',flush=True)
    print('T08_T07_ADDENDUM_D='+json.dumps({
       'percent_all12_manual':d['percent_all_12_agree_manual'],
       'percent_all12_semi':d['percent_all_12_agree_semi'],
       'kappa_auto_manual_majority':d['kappa_auto_vs_manual_majority'],
       'scorer_pairing':t07['preregistration']['ha4_mode'],
       'sources':ha4['pairing_source']}),flush=True)
    print('T08_T06_ADDENDUM_CLASSIFICATION='+json.dumps(t06['C'],ensure_ascii=False),flush=True)
    print('T08_T06_ADDENDUM_PROPER_SCORES='+json.dumps(t06['H'],ensure_ascii=False),flush=True)
    print('T08_T06_ADDENDUM_CHANNELS='+json.dumps(t06['I']['psgipa_per_recording']),flush=True)
    print('T08_T06_L_FULLTEXT_REVIEW=NOT_REPORTED_IN_T06_LOG;DIRECTOR_OR_TUAN_TO_SUPPLY;'
          'NO_CLAIM_OF_COMPLETION',flush=True)


def main():
    arg=argparse.ArgumentParser(description='P10-T08 HMC 3ch extraction + M1 M2, CPU seed42')
    opt=arg.add_mutually_exclusive_group(required=True)
    opt.add_argument('--preflight-only',action='store_true')
    opt.add_argument('--extract',action='store_true')
    opt.add_argument('--train',choices=('M1','M2'))
    opt.add_argument('--evaluate',action='store_true')
    args=arg.parse_args()
    set_seed()
    print('P10_T08_START=YES;SEED=42;CPU_THREADS=4;NO_T07_VOTES=YES;'
          'NO_HB1_HB4=YES;PSGIPA_NO_TRAINING=YES;NO_INTERACTIVE_PROMPTS=YES',flush=True)
    t0=time.perf_counter()
    t06,t07=check_prerequisites()
    if args.preflight_only:
        preflight(HMC,PSGIPA,ROOT)
        _addenda(t06,t07)
        print('T08_PREFLIGHT_ONLY_COMPLETE=YES;NO_MODEL_TRAINING=YES',flush=True)
    elif args.extract:
        # Every extraction source has been preflighted earlier; automatic no-prompt flow.
        info=extract_all(HMC,PSGIPA,FROZEN_PSG,HMC_H5,PSG_H5)
        s=split_hmc(HMC_H5,SPLIT) if not SPLIT.exists() else json.loads(SPLIT.read_text(encoding='utf-8'))
        if s['source_h5_sha256']!=file_sha256(HMC_H5):
            raise ValueError('T08_EXISTING_SPLIT_CACHE_CHANGED')
        print('T08_EXTRACT_COMPLETE=YES;HMC_RECORDS='+str(info['hmc']['groups'])+';'
              'PSGIPA_RECORDS='+str(info['psgipa']['groups'])+';'
              'PSGIPA_F4_MAX_ABS_DIFF_LE_1E6=PASS;SPLIT_SHA256='+file_sha256(SPLIT),flush=True)
    elif args.train:
        if not (HMC_H5.is_file() and PSG_H5.is_file() and SPLIT.is_file()):
            raise FileNotFoundError('T08_TRAIN_MISSING_EXTRACTED_INPUT')
        name=args.train
        ckpt=M1 if name=='M1' else M2
        started=CACHE/f'.t08_{name}_training_started.json'
        if started.exists() or ckpt.exists():
            raise FileExistsError(f'T08_NO_RETRAIN_EXISTING_MARKER_OR_CHECKPOINT={name}')
        with started.open('x',encoding='utf8') as f:
            json.dump({'task':'T08','model':name,'seed':42,'single_run':True},f)
        result=train_one(HMC_H5,SPLIT,ckpt,name)
        print(f'T08_{name}_TRAIN_RESULT='+json.dumps(result,default=float),flush=True)
    else:
        if not all(p.is_file() for p in (M1,M2,HMC_H5,PSG_H5,SPLIT)):
            raise FileNotFoundError('T08_EVAL_REQUIRES_BOTH_FROZEN_T08_MODELS_AND_H5')
        bounds=(float(t06['D']['human_loo_min']),float(t06['D']['human_loo_max']))
        result=evaluate_models(HMC_H5,PSG_H5,FROZEN_PSG,PSGIPA,SPLIT,M1,M2,
                               VAL,PRED,REPORT,LOCK,bounds)
        print('T08_REPORT_HMC_TEST='+json.dumps(result['hmc_test']),flush=True)
        print('T08_REPORT_PSGIPA='+json.dumps(result['psgipa']),flush=True)
        print('T08_REPORT_G6='+json.dumps(result['G6']),flush=True)
        print('T08_COMPLETED=YES;G6a='+result['G6']['G6a_M2_kappa_ge_065']+';'
              'G6b='+result['G6']['G6b_M2_within_human_LOO_range'],flush=True)
    print(f'T08_STEP_WALL_S={time.perf_counter()-t0:.2f}',flush=True)
    return 0

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as e:
        print(f'T08_ERROR={type(e).__name__}:{e}',flush=True)
        raise SystemExit(1)
