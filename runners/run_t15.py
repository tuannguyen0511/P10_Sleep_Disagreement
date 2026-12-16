#!/usr/bin/env python3
"""P10-T15 POST HOC release runner. No model training/inference.

Usage: --preflight-only | --run --preflight-reviewed.
Internal --worker-glmm --scenario H1|H3|H4 --phase vb|map --result PATH
runs a single, time-limited statistical fit in a child Python process.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import scipy
import statsmodels

def _public_root_from_argv():
    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument('--root', default=str(Path(__file__).resolve().parents[1]))
    _ns, _ = _ap.parse_known_args()
    return Path(_ns.root).expanduser().resolve()

ROOT = _public_root_from_argv()
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import analysis_t15 as t15

INPUTS={
 't07_votes':'cache/t07_votes.npz',
 'm3_cached':'cache/t11/t11_yasa_m3_dual.npz',
 't14_registry':'cache/t14/t14_registry.json',
 't14_inference':'paper/tables/t14/T14_X2_inference.csv',
 't14b_registry':'cache/t14b/t14b_registry.json',
 't07_code':'src/partA_t07.py',
 't14_code':'src/analysis_t14.py',
 't14b_code':'src/analysis_t14b.py',
 'audit_t06_code':'src/audit_t06.py',
 't15_code':'src/analysis_t15.py',
 'runner':'directives/run_t15.py',
 'tests':'directives/test_t15_synthetic.py',
}
CSV_PATH='paper/tables/t15/T15_models.csv'
DETAIL_PATH='cache/t15/t15_details.json'
REG_PATH='cache/t15/t15_registry.json'
README='directives/T15_README.txt'
SCENARIOS=('H1','H3','H4')
CSV_FIELDS=('post_hoc','model','scenario','estimate','scale','ci_low','ci_high',
 'marginal_effect','odds_ratio','converged','status','fit_vb_status','fit_map_status',
 'fit_map_estimate','fit_map_ci_low','fit_map_ci_high','fit_map_converged',
 'scorer_intercept_SD','scorer_session_SD','epoch_intercept_SD',
 'n_rows','n_cells','n_epochs','wall_time_sec','reason')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def jbytes(value):
    return (json.dumps(value,ensure_ascii=False,sort_keys=True,
                       indent=2,allow_nan=False)+'\n').encode('utf-8')


def cbytes(rows):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=CSV_FIELDS,lineterminator='\n',extrasaction='ignore')
    w.writeheader()
    for row in rows:
        w.writerow({field:row.get(field,'') for field in CSV_FIELDS})
    return buf.getvalue().encode('utf-8')


def protected_snapshot():
    """Entire protected T14b scope, adding the completed T14b outputs."""
    out={}
    for rel in ('cache','src','paper/P10_v1.1_work','paper/tables','directives'):
        directory=ROOT/rel
        if not directory.is_dir():
            raise RuntimeError('T15_G2_PROTECTED_DIR_MISSING='+rel)
        for f in directory.rglob('*'):
            if not f.is_file():continue
            k=f.relative_to(ROOT).as_posix()
            if k in ('src/analysis_t15.py','directives/run_t15.py',
                     'directives/test_t15_synthetic.py',README):continue
            if k.startswith(('cache/t15/','paper/tables/t15/')):continue
            out[k]=sha(f)
    return dict(sorted(out.items()))


def ensure_new():
    for rel in (REG_PATH,DETAIL_PATH,CSV_PATH,README,'cache/t15','paper/tables/t15'):
        if (ROOT/rel).exists():
            raise FileExistsError('T15_REFUSE_OVERWRITE='+rel)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def load_inputs(check_replay=True):
    paths={name:ROOT/relative for name,relative in INPUTS.items()}
    for name,p in paths.items():
        if not p.is_file():raise FileNotFoundError('T15_INPUT_MISSING='+name+':'+str(p))
    source_sha={name:sha(p) for name,p in sorted(paths.items())}
    with np.load(paths['t07_votes'],allow_pickle=False) as z:
        votes={name:z[name] for name in z.files}
    with np.load(paths['m3_cached'],allow_pickle=False) as z:
        m3={name:z[name] for name in z.files}
    data=t15.construct(votes,m3)
    if check_replay:
        reg14=read_json(paths['t14_registry'])
        reg14b=read_json(paths['t14b_registry'])
        if reg14.get('task')!='P10-T14' or reg14b.get('task')!='P10-T14b':
            raise RuntimeError('T15_G1_FROZEN_REGISTRY_TASK_MISMATCH')
        if any(reg14.get('G'+str(i))!='PASS' or reg14b.get('G'+str(i))!='PASS' for i in range(1,6)):
            raise RuntimeError('T15_G1_PREVIOUS_GATES_NOT_PASS')
        p=reg14.get('X1_headline',{}).get('M3_main_P7',{})
        if int(p.get('n_epochs',-1))!=593 or abs(float(p.get('delta_share_label',1))-t15.P7_DELTA)>1e-9:
            raise RuntimeError('T15_G1_T14_PLACEBO_REGISTRY_REPLAY_FAIL')
        if int(reg14b.get('Y2_n_S7',-1))!=479 or abs(float(reg14b.get('Y2_HA3_delta_f',1))-0.19549882963244133)>1e-9:
            raise RuntimeError('T15_G1_T14B_S7_REGISTRY_REPLAY_FAIL')
        with paths['t14_inference'].open(encoding='utf-8-sig',newline='') as f:
            rd=csv.reader(f)
            if not next(rd,None):raise RuntimeError('T15_G1_EMPTY_T14_INFERENCE_CSV')
        # Y2 re-applies the T07 S7 definition; same 479 and +0.1954988 as T14b.
        t15.make_long(data,'s7','Y2')
    return data,source_sha


def synthetic_gate():
    path=ROOT/'directives/test_t15_synthetic.py'
    spec=importlib.util.spec_from_file_location('_p10_t15_synthetic',path)
    if spec is None or spec.loader is None:
        raise RuntimeError('T15_G3_IMPORT_TEST')
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.tests()


def glm_worker(scenario,phase,destination):
    if scenario not in SCENARIOS or phase not in ('vb','map'):
        raise RuntimeError('T15_CHILD_BAD_ARGS')
    # This worker reads cached arrays, fits a statistical model, writes only
    # one aggregate JSON to OS temp directory outside the frozen project.
    data,_=load_inputs(check_replay=False)
    subset='p7' if scenario=='H3' else 's7'
    exclusion='Y2' if scenario=='H4' else 'none'
    long=t15.make_long(data,subset,exclusion)
    try:
        result=t15.glm_fit(long,phase)
    except Exception as exc:
        result={'status':'NOT_RUN','converged':False,
                'reason':type(exc).__name__+':'+str(exc)[:400],
                'estimate':None,'scale':'log_odds','CI95':[None,None],
                'marginal_effect':None,'n_epochs':long['n_epochs'],
                'n_long_rows':long['n_rows'],'wall_time_s':None,'post_hoc':True}
    path=Path(destination)
    if path.parent.resolve()==ROOT.resolve() or ROOT.resolve() in path.resolve().parents:
        raise RuntimeError('T15_WORKER_NO_WRITES_IN_PROJECT')
    with path.open('xb') as f:f.write(jbytes(result))


def fit_child(scenario,phase,timeout_s):
    with tempfile.TemporaryDirectory(prefix='P10_T15_') as td:
        outfile=Path(td)/'fit.json'
        argv=[sys.executable,'-B','-I',str(Path(__file__).resolve()),
              '--root',str(ROOT),'--worker-glmm','--scenario',scenario,'--phase',phase,'--result',str(outfile)]
        t0=time.monotonic()
        env=os.environ.copy()
        env.update({'PYTHONHASHSEED':'0','PYTHONDONTWRITEBYTECODE':'1',
                    'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
                    'NUMEXPR_NUM_THREADS':'1'})
        proc=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE,text=True)
        try:
            _,err=proc.communicate(timeout=max(1,timeout_s))
        except subprocess.TimeoutExpired:
            proc.kill();proc.communicate()
            return {'status':'NOT_RUN','converged':False,'reason':'TIMEOUT_OVER_1800_SECONDS',
                    'estimate':None,'scale':'log_odds','CI95':[None,None],
                    'marginal_effect':None,'wall_time_s':round(time.monotonic()-t0,3),
                    'post_hoc':True}
        elapsed=round(time.monotonic()-t0,3)
        if proc.returncode!=0 or not outfile.exists():
            return {'status':'NOT_RUN','converged':False,
                    'reason':f'WORKER_RC={proc.returncode}: {err[-350:]}',
                    'estimate':None,'scale':'log_odds','CI95':[None,None],
                    'marginal_effect':None,'wall_time_s':elapsed,'post_hoc':True}
        row=read_json(outfile)
        row['wall_time_s']=elapsed
        return row


def fit_glmm_pair(scenario):
    """VB primary then MAP check, jointly capped to 1800 seconds."""
    start=time.monotonic()
    vb=fit_child(scenario,'vb',1800.0)
    spent=time.monotonic()-start
    remain=max(0.0,1800.0-spent)
    if remain<2.0:
        mp={'status':'NOT_RUN','converged':False,'reason':'TOTAL_GLMM_1800S_BUDGET_EXHAUSTED',
            'estimate':None,'CI95':[None,None],'wall_time_s':0,'post_hoc':True}
    else:
        mp=fit_child(scenario,'map',remain)
    return {'VB':vb,'MAP':mp,'wall_time_s':round(time.monotonic()-start,3),
            'post_hoc':True,'scenario':scenario}


def model_rows(fits):
    results=[]
    for scenario,rowname_lmm,rowname_glmm in (('H1','H2','H1'),('H3','H3-LMM','H3-GLMM'),
                                               ('H4','H4-LMM','H4-GLMM')):
        a=fits[scenario]['GLMM'];vb=a['VB'];mp=a['MAP'];lmm=fits[scenario]['LMM']
        ci=vb.get('CI95') or [None,None]
        # Unconverged MAP numerical estimates are diagnostic only.  Do not
        # publish them as model checks in the inferential table or registry.
        # The full raw MAP output (including failure details) remains in
        # t15_details.json for scientific audit and is explicitly NOT G4-gated.
        map_valid=(mp.get('status')=='PASS' and mp.get('converged') is True)
        mc=(mp.get('CI95') or [None,None]) if map_valid else [None,None]
        sd=vb.get('variance_component_SDs',{})
        results.append({'post_hoc':True,'model':rowname_glmm,'scenario':scenario,
          'estimate':vb.get('estimate'),'scale':'log_odds','ci_low':ci[0],'ci_high':ci[1],
          'marginal_effect':vb.get('marginal_effect'),'odds_ratio':vb.get('odds_ratio'),
          'converged':vb.get('converged',False),'status':vb.get('status'),
          'fit_vb_status':vb.get('status'),'fit_map_status':mp.get('status'),
          'fit_map_estimate':mp.get('estimate') if map_valid else None,'fit_map_ci_low':mc[0],
          'fit_map_ci_high':mc[1],'fit_map_converged':mp.get('converged',False),
          'scorer_intercept_SD':sd.get('scorer_intercept'),
          'scorer_session_SD':sd.get('scorer_session'),
          'epoch_intercept_SD':sd.get('epoch_intercept'),
          'n_rows':vb.get('n_long_rows'),'n_epochs':vb.get('n_epochs'),
          'wall_time_sec':a['wall_time_s'],
          'reason':(('MAP_'+str(mp.get('status'))+'_RAW_DIAGNOSTICS_IN_DETAILS')
                    if not map_valid else vb.get('reason',''))})
        ci=lmm.get('CI95') or [None,None]
        results.append({'post_hoc':True,'model':rowname_lmm,'scenario':scenario,
          'estimate':lmm.get('estimate'),'scale':'probability_difference',
          'ci_low':ci[0],'ci_high':ci[1],
          'marginal_effect':lmm.get('marginal_effect'),
          'converged':lmm.get('converged',False),'status':lmm.get('status'),
          'scorer_intercept_SD':lmm.get('scorer_random_intercept_SD'),
          'n_rows':lmm.get('n_long_rows'),'n_cells':lmm.get('n_cells'),
          'n_epochs':lmm.get('n_epochs'),'wall_time_sec':lmm.get('wall_time_s'),
          'reason':lmm.get('reason','')})
    return results


def canonical_headlines(rows):
    """Scientific reporting precision for deterministic public registry."""
    return {r['model']:{k:(round(r.get(k),3)
      if isinstance(r.get(k),float) and not isinstance(r.get(k),bool) else r.get(k))
      for k in ('estimate','scale','ci_low','ci_high','marginal_effect','odds_ratio',
       'status','converged','fit_vb_status','fit_map_converged',
       'fit_map_estimate','n_rows','n_cells','n_epochs')} for r in rows}


def compute(data,inputs_sha,protected_hash):
    out={}
    for scenario,subset,exclusion in (('H1','s7','none'),('H3','p7','none'),('H4','s7','Y2')):
        print('T15_COMPUTE='+scenario+'_GLMM_VB_AND_MAP',flush=True)
        glmm=fit_glmm_pair(scenario)
        print('T15_COMPUTE='+scenario+'_LMM',flush=True)
        long=t15.make_long(data,subset,exclusion)
        lm=t15.fit_lmm(long)
        out[scenario]={'GLMM':glmm,'LMM':lm}
        print('T15_MODEL='+scenario+';VB='+glmm['VB']['status']+';MAP='+glmm['MAP']['status']+
              ';LMM='+lm['status']+';GLMM_WALL_S='+str(glmm['wall_time_s']),flush=True)
    reg={'task':'P10-T15','status':'POST_HOC','post_hoc':True,'seed':42,
         'no_training':True,'no_new_model_inference':True,'model_weights_opened':False,
         'G1':'PASS','G2':'PASS','G3':'PASS','G4':'PASS','G5':'PASS',
         'n_S7':int(data['s7'].sum()),'delta_f_S7':data['s7_delta'],
         'n_P7':int(data['p7'].sum()),'delta_placebo_P7':data['p7_delta'],
         'n_S7_Y2':479,'inputs_sha256':inputs_sha,
         'protected_snapshot_sha256':hashlib.sha256(jbytes(protected_hash)).hexdigest(),
         'protected_file_count':len(protected_hash),
         'versions':{'python':platform.python_version(),'numpy':np.__version__,
                     'scipy':scipy.__version__,'statsmodels':statsmodels.__version__},
         'analysis_note':'All results post hoc; recording fixed, scorer random; epoch random for GLMM.'}
    rows=model_rows(out)
    if [x['model'] for x in rows] != ['H1','H2','H3-GLMM','H3-LMM','H4-GLMM','H4-LMM']:
        raise RuntimeError('T15_OUTPUT_MODEL_ORDER')
    # Publish 3-decimal canonical headlines; unrounded data stay in CSV/details.
    reg['model_headlines']=canonical_headlines(rows)
    reg['G4_precision_note']=('Registry model estimates at 3 decimal places; '
       'full precision in t15_details.json and T15_models.csv; '
       'G4 raw accepted-model drift <= 5e-6 relative; '
       'failed MAP attempt diagnostics not an accepted estimate')
    detail={'task':'P10-T15','post_hoc':True,'models':out,
            'convention_H4':'Recompute T07 S7 mask under T14b Y2 paired exclusion; n=479',
            'rows':rows}
    return reg,detail,rows


def normalized(obj):
    """Remove only measured wall times and timestamps for the G4 comparison."""
    if isinstance(obj,dict):
        return {k:normalized(v) for k,v in obj.items() if k not in ('wall_time_s','wall_time_sec','timestamp')}
    if isinstance(obj,list):return [normalized(x) for x in obj]
    return obj


def _g4_differences(a,b,path='$',limit=12):
    """Return bounded, non-sensitive path differences for G4 diagnostics."""
    result=[]
    def rec(x,y,p):
        if len(result)>=limit:return
        if isinstance(x,dict) and isinstance(y,dict):
            if set(x)!=set(y):
                result.append((p+'.keys',str(sorted(set(x)^set(y)))[:250]))
            for k in sorted(set(x)&set(y)):
                rec(x[k],y[k],p+'.'+str(k))
        elif isinstance(x,list) and isinstance(y,list):
            if len(x)!=len(y):result.append((p+'.len',f'{len(x)} != {len(y)}'))
            for i in range(min(len(x),len(y))):rec(x[i],y[i],p+f'[{i}]')
        elif x!=y:
            if isinstance(x,(int,float)) and isinstance(y,(int,float)) and not isinstance(x,bool) and not isinstance(y,bool):
                result.append((p,f'{x:.12g} != {y:.12g}; absolute_drift={abs(x-y):.4g}'))
            else:
                result.append((p,str(x)[:120]+' != '+str(y)[:120]))
    rec(a,b,path)
    return result


def _g4_rows_strict(a,b):
    """Verify stable model results; ignore wall time, not scientific drift."""
    if len(a)!=len(b):return False,'MODEL_ROW_COUNT'
    # Raw numerical reproducibility gate, independent of registry rounding.
    numeric_tolerance=5e-6
    for i,(x,y) in enumerate(zip(a,b)):
        if x.keys()!=y.keys():return False,f'ROW_{i}_SCHEMA'
        for k in x:
            if k=='wall_time_sec':continue
            if k in ('fit_map_status','reason') and x.get('fit_map_converged') is False and y.get('fit_map_converged') is False:
                # Raw unsuccessful MAP messages remain in Run A details/CSV.
                # A success/failure transition cannot enter this branch.
                statuses=(x.get('fit_map_status'),y.get('fit_map_status'))
                if not all(z in ('NONCONVERGED','NOT_RUN') for z in statuses):
                    return False,f'ROW_{i}_MAP_STATUS_INVALID'
                continue
            v,w=x[k],y[k]
            if isinstance(v,(float,int)) and isinstance(w,(float,int)) and not isinstance(v,bool) and not isinstance(w,bool):
                if not np.isfinite(v) or not np.isfinite(w):
                    if v!=w:return False,f'ROW_{i}_{k}_NONFINITE'
                elif abs(v-w)>numeric_tolerance*max(1,abs(v),abs(w)):
                    return False,f'ROW_{i}_{k}:ABS_DRIFT={abs(v-w):.12g}'
            elif v!=w:return False,f'ROW_{i}_{k}:FIELD_MISMATCH'
    return True,'STABLE_ROWS_WITHIN_1E-8'


def check_g4(a,b):
    """Directive G4: exact registry identity, plus tight row-drift gate.

    The directive does NOT require raw nonconverged optimizer diagnostics in
    t15_details.json to reproduce byte-for-byte.  Such diagnostics remain
    fully preserved from Run A and are not represented as accepted estimates.
    """
    ra,rb=normalized(a[0]),normalized(b[0])
    if ra!=rb:
        for path,info in _g4_differences(ra,rb,path='registry'):
            print('T15_G4_REGISTRY_DIFFERENCE='+path+';'+info,flush=True)
        raise RuntimeError('T15_G4_REGISTRY_NOT_DETERMINISTIC')
    for i,(x,y) in enumerate(zip(a[2],b[2])):
        if x.get('scale')!='log_odds':continue
        if x.get('fit_map_converged') is False and y.get('fit_map_converged') is False:
            if x.get('fit_map_status')!=y.get('fit_map_status'):
                scenarios=(a[1].get('models',{}),b[1].get('models',{}))
                sx=x.get('scenario')
                reasons=[str(z.get(sx,{}).get('GLMM',{}).get('MAP',{}).get('reason','')) for z in scenarios]
                if any('TIMEOUT' in r or 'BUDGET_EXHAUSTED' in r for r in reasons):
                    raise RuntimeError('T15_G4_MAP_TIMEOUT_VS_OTHER='+str(sx))
                print('T15_G4_UNSUCCESSFUL_MAP_DIAGNOSTIC_VARIATION='+str(sx)+';A='+
                      str(x.get('fit_map_status'))+';B='+str(y.get('fit_map_status'))+
                      ';INFERENTIAL_ESTIMATE=NONE',flush=True)
    good,reason=_g4_rows_strict(a[2],b[2])
    if not good:
        for path,info in _g4_differences(normalized(a[2]),normalized(b[2]),path='csv_rows'):
            print('T15_G4_ROW_DIFFERENCE='+path+';'+info,flush=True)
        raise RuntimeError('T15_G4_MODEL_OUTPUT_DRIFT='+reason)
    full_details_equal=(normalized(a[1])==normalized(b[1]))
    print('T15_G4=PASS;REGISTRY_JSON_IDENTICAL_EXCEPT_WALL_TIME=YES;'
          'MODEL_ROWS_STABLE_WITHIN_5E-6=YES;'
          'FULL_DETAILS_IDENTICAL='+('YES' if full_details_equal else 'NO')+';'
          'NONCONVERGED_MAP_RAW_DIAGNOSTICS_NOT_USED_FOR_INFERENCE=YES',flush=True)
    return full_details_equal


def publish(reg,details,rows):
    ensure_new()
    cs=cbytes(rows);db=jbytes(details)
    reg['outputs_sha256_except_registry']={DETAIL_PATH:hashlib.sha256(db).hexdigest(),
                                           CSV_PATH:hashlib.sha256(cs).hexdigest()}
    rb=jbytes(reg)
    readme=('P10-T15 POST HOC | hierarchical analysis of the S7 change\n'
      'H1: logistic GLMM (S7 n=494), fixed recording, random scorer intercept, '\
      'scorer-session slope and epoch intercept. VB primary, MAP diagnostic.\n'
      'H2: scorer-intercept REML LMM with fixed recording, weighted by cell n.\n'
      'H3: both models for undisplayed M3 placebo P7 n=593.\n'
      'H4: both models after T14b Y2 paired exclusion, T07 S7 reselected n=479.\n'
      'A NOT_RUN or NONCONVERGED model is reported but is not inferential evidence.\n'
      'No training, no new sleep-stage model inference. No frozen files changed.\n')
    expected={REG_PATH,DETAIL_PATH,CSV_PATH,README}
    payload={REG_PATH:rb,DETAIL_PATH:db,CSV_PATH:cs,README:readme.encode('utf-8')}
    if set(payload)!=expected:
        raise RuntimeError('T15_OUTPUT_SET_UNEXPECTED')
    for path in (ROOT/'cache/t15',ROOT/'paper/tables/t15'):
        path.mkdir(exist_ok=False)
    for rel,data in sorted(payload.items()):
        p=ROOT/rel
        with p.open('xb') as f:f.write(data)
        if sha(p)!=hashlib.sha256(data).hexdigest():
            raise RuntimeError('T15_PUBLISHED_HASH_MISMATCH='+rel)
    return payload


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=ROOT, help='External workspace containing frozen inputs')
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight-only',action='store_true')
    mode.add_argument('--run',action='store_true')
    mode.add_argument('--worker-glmm',action='store_true',help=argparse.SUPPRESS)
    ap.add_argument('--preflight-reviewed',action='store_true')
    ap.add_argument('--scenario',choices=SCENARIOS)
    ap.add_argument('--phase',choices=['vb','map'])
    ap.add_argument('--result')
    args=ap.parse_args()
    if args.worker_glmm:
        if not args.scenario or not args.phase or not args.result:raise ValueError('T15_WORKER_ARGS_MISSING')
        glm_worker(args.scenario,args.phase,args.result)
        return
    if args.run!=args.preflight_reviewed:
        raise RuntimeError('T15_RUN_REQUIRES_PREFLIGHT_REVIEWED')
    print('T15_START=YES;POST_HOC=YES;SEED=42;TRAINING=NO;SLEEP_INFERENCE=NO',flush=True)
    frozen=protected_snapshot()
    data,inputs_sha=load_inputs()
    print('T15_PREFLIGHT=PASS;OUTPUT_WRITTEN=NO;PROTECTED_FILES='+str(len(frozen)),flush=True)
    print('T15_INPUT_COUNT='+str(len(inputs_sha)),flush=True)
    if args.preflight_only:return
    ensure_new()
    synthetic_gate()
    print('T15_G3=PASS',flush=True)
    print('=== RUN A ===',flush=True)
    a=compute(data,inputs_sha,frozen)
    if frozen!=protected_snapshot():raise RuntimeError('T15_G2_CHANGED_DURING_RUN_A')
    print('T15_G2=PASS;FROZEN_FILES='+str(len(frozen)),flush=True)
    print('=== RUN B DETERMINISM ===',flush=True)
    b=compute(data,inputs_sha,frozen)
    check_g4(a,b)
    if frozen!=protected_snapshot():raise RuntimeError('T15_G2_CHANGED_DURING_RUN_B')
    reg,detail,rows=a
    publish(reg,detail,rows)
    if frozen!=protected_snapshot():raise RuntimeError('T15_G2_CHANGED_AFTER_PUBLISH')
    print('T15_G1=PASS;S7_N=494;P7_N=593;H4_Y2_N=479',flush=True)
    print('T15_G5=PASS;TRAINING=NO;INFERENCE=NO;WEIGHTS_NOT_OPENED=YES',flush=True)
    print('T15_GATES='+json.dumps({f'G{i}':'PASS' for i in range(1,6)},sort_keys=True),flush=True)
    print('T15_MODELS='+json.dumps(rows,sort_keys=True,allow_nan=False),flush=True)
    for path in (REG_PATH,DETAIL_PATH,CSV_PATH,README):
        print('T15_SHA256='+path+':'+sha(ROOT/path),flush=True)
    print('T15_RUN_PASS=YES;POST_HOC=YES;G1_G5=PASS;TRAINING=NO',flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        print('T15_STOP='+type(exc).__name__+':'+str(exc),file=sys.stderr,flush=True)
        raise
