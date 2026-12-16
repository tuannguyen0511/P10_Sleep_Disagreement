#!/usr/bin/env python3
"""P10-T14b POST HOC PC-A runner. Read frozen cache and annotation text only.

--preflight-only: no writes.  --run --preflight-reviewed: double-run G4, then
exclusive writes of NEW T14b outputs. No training or model inference.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np
import scipy

def _public_root_from_argv():
    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument('--root', default=str(Path(__file__).resolve().parents[1]))
    _ns, _ = _ap.parse_known_args()
    return Path(_ns.root).expanduser().resolve()

ROOT = _public_root_from_argv()
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import analysis_t14b as b14
from analysis_t14 import load_annotations, x4_x5, load_json, align_models, vote_arrays, sha
from partA_t07 import _ha4
from analysis_t11_hf1 import e2 as t11_e2

RAW_DEFAULT=ROOT.parent/'data_raw'/'psg-ipa'/'1.0.0'/'Sleep_stages'
REQUIRED={
 'votes':'cache/t07_votes.npz', 'T07':'cache/t07_partA.json',
 'T09':'cache/t09_partB.json', 'T12_X2':'cache/t12/t12_X2.json',
 'T11_B1':'cache/t11/t11_phaseB1.json',
 'M3':'cache/t11/t11_yasa_m3_dual.npz',
 'M12':'cache/t08_pred_psgipa.npz',
 'T07_CODE':'src/partA_t07.py',
 'T11_CODE':'src/analysis_t11_hf1.py',
 'T12_CODE':'src/analysis_t12.py',
 'T14_CODE':'src/analysis_t14.py',
 'T14_REGISTRY':'cache/t14/t14_registry.json',
 'source':'src/analysis_t14b.py', 'runner':'directives/run_t14b.py',
 'tests':'directives/test_t14b_synthetic.py',
}
CSV_NAMES=('T14b_Y1_unedited_pairs.csv','T14b_Y2_Y3_headline.csv',
           'T14b_Y2_Y3_HA4_scorers.csv','T14b_Y2_Y3_edit.csv')
OUTPUT_REG='cache/t14b/t14b_registry.json'
OUTPUT_DETAIL='cache/t14b/t14b_details.json'
README='directives/T14b_README.txt'


def serial(obj):
    return (json.dumps(obj,sort_keys=True,indent=2,ensure_ascii=False,
            allow_nan=False)+'\n').encode('utf-8')


def csv_blob(rows,keys):
    h=io.StringIO(newline='')
    wr=csv.DictWriter(h,fieldnames=keys,lineterminator='\n',extrasaction='ignore')
    wr.writeheader()
    for row in rows:wr.writerow({k:row.get(k,'') for k in keys})
    return h.getvalue().encode('utf-8')


def protected_snapshot():
    """T14 G2 scope PLUS preserved T14 and existing directive files."""
    result={}
    for tree in ('cache','src','paper/P10_v1.1_work','paper/tables','directives'):
        root=ROOT/tree
        if not root.is_dir():raise RuntimeError('T14B_G2_MISSING_PROTECTED_TREE='+tree)
        for path in root.rglob('*'):
            if not path.is_file():continue
            key=path.relative_to(ROOT).as_posix()
            if (key=='src/analysis_t14b.py' or
                key in ('directives/run_t14b.py','directives/test_t14b_synthetic.py',README) or
                key.startswith('cache/t14b/') or key.startswith('paper/tables/t14b/')):
                continue
            result[key]=sha(path)
    return dict(sorted(result.items()))


def raw_files(raw):
    folder=raw/'Annotations'
    files=[]
    for session,n in (('manual',60),('semiauto',60),('auto',5)):
        found=sorted((folder/session).glob('*.txt'))
        if len(found)!=n:raise RuntimeError(f'T14B_ANNOTATION_COUNT_{session}={len(found)}')
        files.extend(found)
    return files


def load_source(raw):
    sources={key:ROOT/path for key,path in REQUIRED.items()}
    for path in raw_files(raw):sources['annotation/'+path.relative_to(raw).as_posix()]=path
    for key,path in sources.items():
        if not path.is_file():raise FileNotFoundError('T14B_REQUIRED_MISSING='+key+':'+str(path))
    hashes={k:sha(p) for k,p in sorted(sources.items())}
    def npz(k):
        with np.load(sources[k],allow_pickle=False) as z:
            return {key:z[key] for key in z.files}
    t07=load_json(sources['T07'])
    t09=load_json(sources['T09'])
    t12=load_json(sources['T12_X2'])
    b1=load_json(sources['T11_B1'])
    t14reg=load_json(sources['T14_REGISTRY'])
    if t14reg.get('task')!='P10-T14' or any(t14reg.get(f'G{i}')!='PASS' for i in range(1,6)):
        raise RuntimeError('T14B_T14_BASELINE_UNACCEPTED')
    votes=npz('votes')
    original=vote_arrays(votes,t07)
    models=align_models(original,npz('M3'),npz('M12'))
    totals={p:int(info['total']) for p,info in t07['sample']['per_psg'].items()}
    return dict(hashes=hashes,t07=t07,t09=t09,t12=t12,b1=b1,
                t14reg=t14reg,votes=votes,models=models,totals=totals)


def baseline_gate(source):
    a=b14.compute_t07_arrays(source['votes'])
    points=b14.estimand_points(a)
    t07=source['t07'];r14=source['t14reg'];
    expected={'HA1':t07['HA1']['estimate'],'HA2':t07['HA2']['estimate'],
      'HA3':t07['HA3']['estimate'],'S2_delta_g_S7':t07['S2']['mean_delta_g_S7']['estimate'],
      'S10':t07['HA3']['S10_effect']['estimate'],
      'S1_auto_agrees':t07['S1']['auto_agrees_manual_majority']['estimate'],
      'S1_auto_disagrees':t07['S1']['auto_disagrees_manual_majority']['estimate']}
    for k,target in expected.items():
        if abs(points[k]-float(target))>1e-9:
            raise RuntimeError(f'T14B_G1_FROZEN_REPLAY_{k}:{points[k]}:{target}')
    if (len(a['a'])!=5111 or int(a['s7'].sum())!=494 or
       abs(points['HA3']-.2090080971659919)>1e-9 or
       abs(points['S2_delta_g_S7']+.1931511470985155)>1e-9):
        raise RuntimeError('T14B_G1_S7_REPLAY')
    h=_ha4(a,unpaired=False)
    if abs(h['hodges_lehmann']-.04424431274548826)>1e-9:
        raise RuntimeError('T14B_G1_HA4_HL_REPLAY')
    if not np.allclose(h['d_values'],t07['HA4']['d_values'],atol=1e-9,rtol=0):
        raise RuntimeError('T14B_G1_HA4_SCORER_REPLAY')
    t=b14.make_t14_dict(a,source['totals'])
    mask,label=b14.t14.placebo_sets(t,{'M3_main':source['models']['M3_main']})['M3_main_P7']
    f0,f1=b14.t14.per_epoch_share(t,label)
    placebo=float((f1-f0)[mask].mean())
    if abs(placebo-(-.07391793142214728))>1e-9:
        raise RuntimeError('T14B_G1_M3_PLACEBO_REPLAY')
    orig_edit=b14.edit_stats(a)
    e2=t11_e2({'n':len(a['a']),'vm':a['V_man'],'vs':a['V_semi'],
             'auto':a['a'],'s7':a['s7']})
    acceptance=float(e2['all_manual_disagree']['pooled']['acceptance'])
    if (abs(orig_edit['All']['acceptance']-acceptance)>1e-12 or
            round(acceptance,3)!=.514):
        raise RuntimeError('T14B_G1_ACCEPTANCE_ALL_REPLAY='+str(acceptance))
    return a,orig_edit,e2


def test_isolated():
    path=ROOT/'directives/test_t14b_synthetic.py'
    spec=importlib.util.spec_from_file_location('_t14b_synthetic_tests',path)
    if not spec or not spec.loader:raise RuntimeError('T14B_TEST_IMPORT_SPEC')
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.run_tests()


def preflight(raw):
    first=protected_snapshot()
    source=load_source(raw)
    a,edit,e2=baseline_gate(source)
    records,files,lights=load_annotations(raw,source['b1']['E6'])
    if len(files)!=125:raise RuntimeError('T14B_G1_ANNOTATION_COUNT')
    if set(lights)!=set(source['totals']):raise RuntimeError('T14B_G1_PSG_MISMATCH')
    print('T14B_PREFLIGHT=PASS;POST_HOC=YES;OUTPUT_WRITTEN=NO;TRAINING=NO',flush=True)
    print('T14B_PROTECTED_FILE_COUNT='+str(len(first)),flush=True)
    print('T14B_INPUT_FILE_COUNT='+str(len(source['hashes'])),flush=True)
    return first,source,a,edit,e2,records


def old_metrics(source,original,edit,e2):
    t07=source['t07'];r14=source['t14reg'];p=b14.estimand_points(original)
    keys={'HA1':t07['HA1'],'HA2':t07['HA2'],
      'S1_auto_agrees':t07['S1']['auto_agrees_manual_majority'],
      'S1_auto_disagrees':t07['S1']['auto_disagrees_manual_majority'],
      'HA3':t07['HA3'],'S2_delta_g_S7':t07['S2']['mean_delta_g_S7'],
      'S10':t07['HA3']['S10_effect']}
    out={k:{'estimate':float(p[k]),'CI95':keys[k].get('ci95_block10'),
             'p':keys[k].get('p_raw_block10')} for k in b14.ESTIMANDS}
    out['HA4_HL']={'estimate':t07['HA4']['hodges_lehmann'],
          'CI95':t07['HA4']['hodges_lehmann_ci95'],'p':t07['HA4']['p_raw_two_sided']}
    rec=r14['X2_recording_headline']['delta_f_S7']
    sc=r14['X2_scorer_headline']['delta_f']
    pl=r14['X1_headline']['M3_main_P7']
    out['X2_recording_mean']={'estimate':rec['mean'],'CI95':rec['CI95_t_df4'],
          'p':rec['sign_test']['p_two_sided']}
    out['X2_scorer_HL']={'estimate':sc['HL'],'CI95':sc['CI95'],
          'p':sc['p_exact_two_sided']}
    out['X1_placebo_M3_P7']={'estimate':pl['delta_share_label'],'CI95':pl['CI95']}
    out['X1_placebo_auto_delta']={'estimate':pl['delta_share_auto']}
    for key,originalkey in [('All','all_manual_disagree'),('S7','S7'),
                            ('Unanimous','unanimous_other11_same_as_manual')]:
        for metric in ('acceptance','retention','third_label'):
            out[f'EDIT_{key}_{metric}']={'estimate':e2[originalkey]['pooled'][metric]}
    out['SEMI_AUTO_MATCH']={'estimate':e2['all_epochs_semi_auto_match']['pooled']}
    out['ALL_SEMI_AUTO_EPOCHS']={'estimate':edit['all_semi_equal_auto_epochs']['n_epochs']}
    return out


def scenario_metrics(q):
    out={k:{'estimate':v['estimate'],'CI95':v['CI95'],'p':v['p']} for k,v in q['estimands'].items()}
    out['HA4_HL']={'estimate':q['HA4']['HL'],'CI95':q['HA4']['CI95'],
                     'p':q['HA4']['p_exact_two_sided']}
    out['X2_recording_mean']={'estimate':q['X2_recording']['mean'],
        'CI95':q['X2_recording']['CI95_t_df4'],
        'p':q['X2_recording']['sign_test']['p_two_sided']}
    out['X2_scorer_HL']={'estimate':q['X2_scorer']['HL'],
        'CI95':q['X2_scorer']['CI95'],'p':q['X2_scorer']['p_exact_two_sided']}
    out['X1_placebo_M3_P7']={'estimate':q['X1_placebo']['delta_placebo'],
       'CI95':q['X1_placebo']['CI95']}
    out['X1_placebo_auto_delta']={'estimate':q['X1_placebo']['delta_auto']}
    for group in ('All','S7','Unanimous'):
        for metric in ('acceptance','retention','third_label'):
            out[f'EDIT_{group}_{metric}']={'estimate':q['edit'][group][metric]}
    out['SEMI_AUTO_MATCH']={'estimate':q['edit']['semi_auto_match']['share']}
    out['ALL_SEMI_AUTO_EPOCHS']={'estimate':q['edit']['all_semi_equal_auto_epochs']['n_epochs']}
    for metric in ('mean','q975','q999','p_sim_greater'):
        out[f'NULL_S7_{metric}']={'estimate':q['null'][metric]}
    for metric in ('SOREMP_REM_LT15','SE_LT85'):
        out[f'FLIPS_{metric}_changed']={'estimate':q['flips'][metric]['changed']}
        out[f'FLIPS_{metric}_moved_to_auto']={'estimate':q['flips'][metric]['moved_to_auto']}
    return out


def compute(source,original,orig_edit,e2,records,raw,b=10000,r=2000):
    from analysis_t12 import scorer_resample_null
    rows=b14.detect_identical_pairs(records,raw,original)
    identical=[(x['PSG'],x['scorer']) for x in rows if x['identical_bytes']]
    if identical!=[('SN1_SleepStages',4)]:
        raise RuntimeError('T14B_Y1_UNEXPECTED_IDENTICAL_PAIRS='+repr(identical))
    if not rows[3]['identical_decoded_full_stage']:
        raise RuntimeError('T14B_Y1_BYTE_EQUAL_BUT_STAGE_DIFFERENT')
    remaining=[x['semi_auto_agreement'] for x in rows if not x['identical_bytes']]
    votes=source['votes'];totals=source['totals']
    vm2,vs2=b14.omit_pair(votes,identical)
    a2=b14.compute_t07_arrays(votes,vm2,vs2)
    vm3,vs3=b14.omit_pair(votes,identical,all_scorer=4)
    a3=b14.compute_t07_arrays(votes,vm3,vs3)
    _,_,_,_,_,flips,fliprows=x4_x5(records,source['b1']['E6'])
    ids2=list(range(1,13));ids3=[i for i in range(1,13) if i!=4]
    print('T14B_COMPUTE=Y2_EXCLUDE_IDENTICAL_PAIR',flush=True)
    y2=b14.run_scenario(a2,source['models'],totals,fliprows,identical,ids2,b=b,r=r)
    print('T14B_COMPUTE=Y3_EXCLUDE_SCORER4',flush=True)
    y3=b14.run_scenario(a3,source['models'],totals,fliprows,identical,ids3,b=b,r=r,all_scorer=4)
    # Frozen null is computed with the same T12 function for an exact Original comparison.
    o12={'vm':original['V_man'],'auto':original['a'],'s7':original['s7'],
         's10':original['s10'],'df':original['df'],'dg':original['dg']}
    orgnull,_=scorer_resample_null(o12,n_rep=r,seed=42)
    src0=old_metrics(source,original,orig_edit,e2)
    orig_null=orgnull['S7']['delta_f']
    for k in ('mean','q975','q999','p_sim_greater'):
        src0['NULL_S7_'+k]={'estimate':orig_null[k]}
    original_flips=b14.flips_for_exclusions(fliprows,[])
    for key in ('SOREMP_REM_LT15','SE_LT85'):
        for metric in ('changed','moved_to_auto'):
            src0[f'FLIPS_{key}_{metric}']={'estimate':original_flips[key][metric]}
    new2=scenario_metrics(y2);new3=scenario_metrics(y3)
    if set(src0)!=set(new2) or set(src0)!=set(new3):
        raise RuntimeError('T14B_OUTPUT_METRIC_SET_DIFFERENCE='+repr(sorted(set(src0)^set(new2))))
    headline=[]
    for key in sorted(src0):
        old,new2row,new3row=src0[key],new2[key],new3[key]
        def range_(z):return z.get('CI95') or [None,None]
        headline.append({'post_hoc':True,'estimand':key,
           'original_estimate':old.get('estimate'), 'original_CI_low':range_(old)[0],
           'original_CI_high':range_(old)[1], 'original_p':old.get('p'),
           'Y2_estimate':new2row.get('estimate'), 'Y2_CI_low':range_(new2row)[0],
           'Y2_CI_high':range_(new2row)[1], 'Y2_p':new2row.get('p'),
           'Y3_estimate':new3row.get('estimate'), 'Y3_CI_low':range_(new3row)[0],
           'Y3_CI_high':range_(new3row)[1], 'Y3_p':new3row.get('p')})
    scorer_rows=[]
    orig_D=np.asarray(source['t07']['HA4']['d_values'],float)
    map2={r['scorer']:r['D'] for r in y2['HA4_per_scorer']}
    map3={r['scorer']:r['D'] for r in y3['HA4_per_scorer']}
    for i in range(1,13):
        scorer_rows.append({'post_hoc':True,'scorer':i,'original_D':float(orig_D[i-1]),
            'Y2_D':map2.get(i),'Y3_D':map3.get(i)})
    edit_rows=[]
    for group in ('All','S7','Unanimous'):
        for title,q in [('Original',orig_edit),('Y2',y2['edit']),('Y3',y3['edit'])]:
            e=q[group]
            edit_rows.append({'post_hoc':True,'scenario':title,'group':group,
                'n_pairs':e['n_pairs'],'acceptance':e['acceptance'],
                'retention':e['retention'],'third_label':e['third_label'],
                'share_semi_equals_auto':q['semi_auto_match']['share'],
                'n_epochs_all_semi_equal_auto':q['all_semi_equal_auto_epochs']['n_epochs']})
    reg={'task':'P10-T14b','status':'POST_HOC','post_hoc':True,'seed':42,
         'B':b,'R':r,'G1':'PASS','G2':'PASS','G3':'PASS','G4':'PASS','G5':'PASS',
         'no_training':True,'no_new_inference':True,'model_weights_opened':False,
         'inputs_sha256':source['hashes'],
         'versions':{'python':platform.python_version(),'numpy':np.__version__,
                     'scipy':scipy.__version__},
         'Y1_identical_pairs':[{'PSG':p,'scorer':s} for p,s in identical],
         'Y1_other_agreement_min':float(min(remaining)),
         'Y1_other_agreement_max':float(max(remaining)),
         'n_original_S7':int(original['s7'].sum()),
         'Y2_n_included':y2['n_included'],'Y2_n_S7':y2['n_S7'],
         'Y3_n_included':y3['n_included'],'Y3_n_S7':y3['n_S7'],
         'Y2_HA3_delta_f':y2['estimands']['HA3']['estimate'],
         'Y3_HA3_delta_f':y3['estimands']['HA3']['estimate'],
         'Y2_HA4_HL':y2['HA4']['HL'],'Y3_HA4_HL':y3['HA4']['HL'],
         'Y2_null':y2['null'],'Y3_null':y3['null'],
         'Y2_flips':y2['flips'],'Y3_flips':y3['flips']}
    details={'task':'P10-T14b','post_hoc':True,'Y1':{'identical_pairs':reg['Y1_identical_pairs'],
             'other_pair_agreement_range':[min(remaining),max(remaining)]},
             'Original':src0,'Y2':y2,'Y3':y3,'headline_rows':headline}
    files={OUTPUT_DETAIL:serial(details)}
    files['paper/tables/t14b/T14b_Y1_unedited_pairs.csv']=csv_blob(rows,
         ('post_hoc','PSG','scorer','identical_bytes','identical_decoded_full_stage',
           'n_analytic_epochs','semi_auto_agreement','sha256_semi','sha256_auto'))
    files['paper/tables/t14b/T14b_Y2_Y3_headline.csv']=csv_blob(headline,
         ('post_hoc','estimand','original_estimate','original_CI_low','original_CI_high','original_p',
           'Y2_estimate','Y2_CI_low','Y2_CI_high','Y2_p','Y3_estimate','Y3_CI_low','Y3_CI_high','Y3_p'))
    files['paper/tables/t14b/T14b_Y2_Y3_HA4_scorers.csv']=csv_blob(scorer_rows,
         ('post_hoc','scorer','original_D','Y2_D','Y3_D'))
    files['paper/tables/t14b/T14b_Y2_Y3_edit.csv']=csv_blob(edit_rows,
         ('post_hoc','scenario','group','n_pairs','acceptance','retention','third_label',
           'share_semi_equals_auto','n_epochs_all_semi_equal_auto'))
    reg['outputs_sha256_except_registry']={k:hashlib.sha256(v).hexdigest() for k,v in sorted(files.items())}
    files[OUTPUT_REG]=serial(reg)
    return reg,files


def ensure_new():
    expected=[ROOT/OUTPUT_REG,ROOT/OUTPUT_DETAIL,ROOT/README]
    expected.extend(ROOT/'paper'/'tables'/'t14b'/x for x in CSV_NAMES)
    if (ROOT/'cache/t14b').exists() or (ROOT/'paper/tables/t14b').exists() or any(p.exists() for p in expected):
        raise FileExistsError('T14B_OUTPUT_ALREADY_EXISTS_REFUSE_OVERWRITE')


def publish(outputs,readme):
    ensure_new()
    expected={OUTPUT_REG,OUTPUT_DETAIL}|{'paper/tables/t14b/'+x for x in CSV_NAMES}
    if set(outputs)!=expected:
        raise RuntimeError('T14B_UNEXPECTED_OUTPUT_SET;MISSING='+str(sorted(expected-set(outputs)))+
                         ';EXTRA='+str(sorted(set(outputs)-expected)))
    (ROOT/'cache/t14b').mkdir(exist_ok=False)
    (ROOT/'paper/tables/t14b').mkdir(exist_ok=False)
    for key,data in sorted(outputs.items()):
        path=ROOT/key
        with path.open('xb') as h:h.write(data)
        if sha(path)!=hashlib.sha256(data).hexdigest():
            raise RuntimeError('T14B_WRITE_SHA_MISMATCH='+key)
    with (ROOT/README).open('xb') as h:h.write(readme)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=ROOT, help='External workspace containing frozen inputs')
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight-only',action='store_true')
    mode.add_argument('--run',action='store_true')
    ap.add_argument('--preflight-reviewed',action='store_true')
    ap.add_argument('--raw',type=Path,default=RAW_DEFAULT)
    ap.add_argument('--bootstrap',type=int,default=10_000,help=argparse.SUPPRESS)
    ap.add_argument('--resamples',type=int,default=2_000,help=argparse.SUPPRESS)
    args=ap.parse_args()
    if args.run!=args.preflight_reviewed:
        raise RuntimeError('T14B_RUN_REQUIRES_PREFLIGHT_REVIEWED')
    if args.run and (args.bootstrap!=10000 or args.resamples!=2000):
        raise RuntimeError('T14B_OFFICIAL_REPLICATES_LOCKED_B10000_R2000')
    print('T14B_START=YES;POST_HOC=YES;SEED=42;TRAINING=NO;INFERENCE=NO',flush=True)
    frozen,source,original,orig_edit,e2,records=preflight(args.raw)
    if args.preflight_only:return
    ensure_new()
    test_isolated()
    print('T14B_G3=PASS',flush=True)
    print('=== RUN A ===',flush=True)
    reg,output_a=compute(source,original,orig_edit,e2,records,args.raw,
                         b=args.bootstrap,r=args.resamples)
    if frozen!=protected_snapshot():raise RuntimeError('T14B_G2_FROZEN_FILE_CHANGED_RUN_A')
    print('T14B_G2=PASS;PROTECTED_FILES='+str(len(frozen)),flush=True)
    print('=== RUN B DETERMINISM ===',flush=True)
    regb,output_b=compute(source,original,orig_edit,e2,records,args.raw,
                          b=args.bootstrap,r=args.resamples)
    if output_a!=output_b:
        changed=[k for k in sorted(set(output_a)|set(output_b)) if output_a.get(k)!=output_b.get(k)]
        raise RuntimeError('T14B_G4_BYTE_DIFFERENCE='+repr(changed))
    if frozen!=protected_snapshot():raise RuntimeError('T14B_G2_FROZEN_FILE_CHANGED_RUN_B')
    print('T14B_G4=PASS;TWO_RUNS_BYTE_IDENTICAL=YES',flush=True)
    readme=('P10-T14b POST HOC | review round 6 sensitivity to unedited semi-automatic scoring\n'
       'Y1: 60 scorer-recording annotation byte/full-stage/analytic agreement comparisons.\n'
       'Y2: excluded identical scorer-recording pair in both sessions, >=10 votes reselected.\n'
       'Y3: excluded scorer 4 across all five PSGs, 11-scorer exact signed-rank.\n'
       'T07 estimands and two-stage PSG circular-block bootstrap B=10000; seed=42.\n'
       'T12 independent manual scorer-resampling null R=2000; seed=42.\n'
       'No training, no new model inference, no weights accessed.\n'
       'G1 replay; G2 protected SHA; G3 synthetic; G4 deterministic; G5 no training/inference.\n'
       'Small counts 1..9 suppressed as <10 in public aggregations.\n'
       'Director determines scientific interpretation and manuscript changes.\n').encode('utf-8')
    publish(output_a,readme)
    if frozen!=protected_snapshot():raise RuntimeError('T14B_G2_FROZEN_FILE_CHANGED_AFTER_PUBLISH')
    print('T14B_G1=PASS;ORIGINAL_T07_HA4_X1_EDIT_REPLAY=YES',flush=True)
    print('T14B_G5=PASS;TRAINING=NO;INFERENCE=NO;WEIGHTS_NOT_OPENED=YES',flush=True)
    print('T14B_GATES='+json.dumps({f'G{i}':'PASS' for i in range(1,6)}),flush=True)
    print('T14B_Y1_IDENTICAL_PAIRS='+json.dumps(reg['Y1_identical_pairs']),flush=True)
    print('T14B_Y1_OTHER_AGREEMENT_RANGE='+json.dumps([reg['Y1_other_agreement_min'],reg['Y1_other_agreement_max']]),flush=True)
    print('T14B_Y2_Y3_HEADLINE='+json.dumps({k:reg[k] for k in ('Y2_n_S7','Y3_n_S7','Y2_HA3_delta_f','Y3_HA3_delta_f','Y2_HA4_HL','Y3_HA4_HL')}),flush=True)
    dd=load_json(ROOT/OUTPUT_DETAIL)
    print('T14B_FULL_HEADLINE_TABLE='+json.dumps(dd['headline_rows'],ensure_ascii=False),flush=True)
    print('T14B_HA4_SCORER_Y2_Y3='+json.dumps({
        'Y2':dd['Y2']['HA4_per_scorer'], 'Y3':dd['Y3']['HA4_per_scorer']},
        ensure_ascii=False),flush=True)
    print('T14B_EDIT_ORIGINAL_Y2_Y3='+json.dumps({
        'Original':dd['Original']['SEMI_AUTO_MATCH'],
        'Y2':dd['Y2']['edit'],'Y3':dd['Y3']['edit']},ensure_ascii=False),flush=True)
    print('T14B_Y2_NULL='+json.dumps(reg['Y2_null']),flush=True)
    print('T14B_Y3_NULL='+json.dumps(reg['Y3_null']),flush=True)
    print('T14B_Y2_FLIPS='+json.dumps(reg['Y2_flips']),flush=True)
    print('T14B_Y3_FLIPS='+json.dumps(reg['Y3_flips']),flush=True)
    for k in sorted(output_a):print('T14B_SHA256='+k+':'+sha(ROOT/k),flush=True)
    print('T14B_RUN_PASS=YES;G1_G5=PASS;POST_HOC=YES',flush=True)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        print('T14B_STOP='+type(exc).__name__+':'+str(exc),file=sys.stderr,flush=True)
        raise
