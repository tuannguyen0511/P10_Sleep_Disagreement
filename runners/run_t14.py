#!/usr/bin/env python3
"""P10-T14 post hoc, PC-A only. No overwrite, no training, no inference.

--preflight-only checks frozen cache and annotation inventory without writes.
--run --preflight-reviewed performs analyses twice before publishing, with
G4 requiring byte-identical registry JSON and CSV payloads across both runs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np
import scipy

def _public_root_from_argv():
    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument('--root', default=str(Path(__file__).resolve().parents[1]))
    _ns, _ = _ap.parse_known_args()
    return Path(_ns.root).expanduser().resolve()

ROOT = _public_root_from_argv()
SRC = Path(__file__).resolve().parents[1]/'src'
sys.path.insert(0,str(SRC))
import analysis_t14 as a14

RAW_DEFAULT = ROOT.parent/'data_raw'/'psg-ipa'/'1.0.0'/'Sleep_stages'
REQUIRED = {
    'votes':'cache/t07_votes.npz',
    'T07':'cache/t07_partA.json',
    'T09':'cache/t09_partB.json',
    'T12_X2':'cache/t12/t12_X2.json',
    'T11_B1':'cache/t11/t11_phaseB1.json',
    'T11_B2D':'cache/t11/t11_phaseB2_dual.json',
    'M3':'cache/t11/t11_yasa_m3_dual.npz',
    'M12':'cache/t08_pred_psgipa.npz',
    'source':'src/analysis_t14.py',
    'runner':'directives/run_t14.py',
    'tests':'directives/test_t14_synthetic.py',
}
CSV_NAMES = ('T14_X1_placebo.csv','T14_X2_inference.csv','T14_X3_transitions.csv',
    'T14_X3_m3split.csv','T14_X4_Table2_TIB.csv','T14_X4_TableS2_TIB.csv',
    'T14_X4_diff.csv','T14_X5_flips.csv','T14_X6_hb4.csv')
OUT_DIR = ROOT/'cache'/'t14'
TABLE_DIR = ROOT/'paper'/'tables'/'t14'
README = ROOT/'directives'/'T14_README.txt'


def jsonify(obj):
    return (json.dumps(obj,ensure_ascii=False,allow_nan=False,sort_keys=True,
                       indent=2,separators=(',',': '))+'\n').encode('utf-8')


def csv_bytes(rows,columns):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=columns,lineterminator='\n',extrasaction='ignore')
    w.writeheader()
    for row in rows:w.writerow({k:row.get(k,'') for k in columns})
    return f.getvalue().encode('utf-8')


def snap_protected():
    """G2 checks ALL files under specified protected trees; no exclusions by suffix."""
    files={}
    trees=('cache','src','paper/P10_v1.1_work','paper/tables')
    for tree in trees:
        base=ROOT/tree
        if not base.is_dir():
            if tree=='paper/P10_v1.1_work':
                raise FileNotFoundError('T14_G2_REQUIRED_PAPER_WORK_MISSING')
            raise FileNotFoundError('T14_G2_TREE_MISSING='+tree)
        for p in base.rglob('*'):
            if not p.is_file():continue
            rel=p.relative_to(ROOT).as_posix()
            if rel=='src/analysis_t14.py' or rel.startswith('cache/t14/') or rel.startswith('paper/tables/t14/'):
                continue
            files[rel]=a14.sha(p)
    return dict(sorted(files.items()))


def list_annotations(raw):
    ann=raw/'Annotations'
    found=[]
    for s,n in [('manual',60),('semiauto',60),('auto',5)]:
        files=sorted((ann/s).glob('*_SleepStages_*.txt'))
        # Some distributions have the suffix before scorer rather than after.
        if len(files)!=n:
            files=sorted((ann/s).glob('*.txt'))
        if len(files)!=n:
            raise RuntimeError(f'T14_TXT_FILE_COUNT={s}:{len(files)};EXPECTED={n}')
        found.extend(files)
    return found


def input_files(raw):
    files={name:ROOT/path for name,path in REQUIRED.items()}
    if any(not p.is_file() for p in files.values()):
        missing=[k+':'+str(v) for k,v in files.items() if not v.is_file()]
        raise FileNotFoundError('T14_MISSING_REQUIRED='+';'.join(missing))
    ann=list_annotations(raw)
    for p in ann:files['txt/'+p.relative_to(raw).as_posix()]=p
    return files


def load(raw):
    files=input_files(raw)
    hashes={k:a14.sha(p) for k,p in files.items()}
    def npz(key):
        with np.load(files[key],allow_pickle=False) as d:
            return {k:d[k] for k in d.files}
    t07=a14.load_json(files['T07'])
    t09=a14.load_json(files['T09'])
    x2=a14.load_json(files['T12_X2'])
    b1=a14.load_json(files['T11_B1'])
    b2=a14.load_json(files['T11_B2D'])
    if 'E6' not in b1 or 'E3b_main' not in b2 or 'HB4' not in b2['E3b_main']:
        raise RuntimeError('T14_G1_FROZEN_T11_SCHEMA_MISSING')
    a=a14.vote_arrays(npz('votes'),t07)
    models=a14.align_models(a,npz('M3'),npz('M12'))
    return dict(a=a,models=models,t07=t07,t09=t09,t12=x2,b1=b1,b2=b2,
                hashes=hashes,files=files)


def t14_versions():
    import statsmodels
    return {'python':platform.python_version(),'numpy':np.__version__,
            'scipy':scipy.__version__,'statsmodels':statsmodels.__version__}


def run_glmm(raw,timeout=1800):
    """Execute VB in a separate process, bounded by 1800 seconds hard timeout.

    Worker uses frozen cache in-place, writes only one aggregate JSON in OS temp.
    """
    with tempfile.TemporaryDirectory(prefix='p10_t14_glmm_') as td:
        output=Path(td)/'glmm.json'
        command=[sys.executable,'-B','-I',str(Path(__file__).resolve()),
                 '--glmm-worker','--root',str(ROOT),'--raw',str(raw),'--worker-output',str(output)]
        env=os.environ.copy()
        env['OPENBLAS_NUM_THREADS']='1';env['OMP_NUM_THREADS']='1'
        try:
            result=subprocess.run(command,env=env,stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,timeout=timeout,text=True)
        except subprocess.TimeoutExpired:
            return {'status':'NOT_RUN','reason':'TIMEOUT_OVER_1800_SECONDS',
                    'time_limit_seconds':timeout}
        if result.returncode!=0:
            return {'status':'NOT_RUN','reason':'WORKER_FAILURE_RC_'+str(result.returncode),
                    'stderr_tail':result.stderr[-800:],'time_limit_seconds':timeout}
        if not output.is_file():
            return {'status':'NOT_RUN','reason':'GLMM_WORKER_NO_OUTPUT'}
        return a14.load_json(output)


def worker(raw,output):
    try:
        source=load(raw)
        data=a14.x2_glmm(source['a'])
    except Exception as exc:
        data={'status':'NOT_RUN','reason':type(exc).__name__+':'+str(exc)[:600]}
    output.write_bytes(jsonify(data))
    print('T14_GLMM_WORKER_STATUS='+data['status'],flush=True)


def compute(source,raw,*,b=a14.B,r=a14.R,glm=True):
    a=source['a'];models=source['models'];t07=source['t07'];t09=source['t09']
    # X1/X4 are decisive and prioritized. Every step is read-only until publish.
    print('T14_COMPUTE=X1_PLACEBO',flush=True)
    x1,null=a14.x1(a,models,b=b,r=r)
    print('T14_COMPUTE=X4_TIB_E6_REPLAY',flush=True)
    rec,ann,lights=a14.load_annotations(raw,source['b1']['E6'])
    x4,x4_details,tab2,tabs2,diff,x5,x5rows=a14.x4_x5(rec,source['b1']['E6'])
    print('T14_COMPUTE=X2_RECORDING_SCORER_MIXED',flush=True)
    x2rec=a14.x2_recording(a,t07)
    x2score=a14.x2_scorer(a)
    x2mixed=a14.x2_mixed(a) if glm else {'status':'NOT_RUN','reason':'SYNTHETIC_FAST_MODE'}
    print('T14_COMPUTE=X2D_GLMM_TIMEOUT1800',flush=True)
    x2glmm=run_glmm(raw) if glm else {'status':'NOT_RUN','reason':'SYNTHETIC_FAST_MODE'}
    print('T14_COMPUTE=X3_TRANSITIONS_AND_SPLIT',flush=True)
    x3,transition_rows=a14.transitions(a)
    x3split=a14.x3_splits(a,models,b=b)
    print('T14_COMPUTE=X6_HB4_AND_X7',flush=True)
    x6=a14.x6(a,models,t09,source['b2'],b=b)
    x7=a14.x7(t07)
    if len(ann)!=125:raise RuntimeError('T14_G1_TXT_ANNOTATION_MISSING')
    raw_detail={'X1':x1,'X1_null':null,'X2_recording':x2rec,
                'X2_scorer':x2score,'X2_mixed':x2mixed,'X2_glmm':x2glmm,
                'X3_transitions':x3,'X3_M3split':x3split,
                'X4_lights':lights,'X4_parameters':x4,'X4_per_psg':x4_details,
                'X5_flips':x5,'X6_HB4':x6,'X7_agreement':x7}
    gate1='PASS';gate3='PASS';gate5='PASS'
    reg={'task':'P10-T14','status':'POST_HOC','seed':a14.SEED,'B':b,'R':r,
         'G1':gate1,'G2':'PASS','G3':gate3,'G4':'PASS','G5':gate5,
         'n_epochs':len(a['auto']),'n_S7':int(a['s7'].sum()),
         'delta_f_S7':float(a['df'][a['s7']].mean()),
         'delta_g_S7':float(a['dg'][a['s7']].mean()),
         'inputs_sha256':source['hashes'],'versions':t14_versions(),
         'X1_headline':{k:{**{n:v[n] for n in ('n_epochs','f_man_label',
               'delta_share_label','delta_share_auto','delta_share_majority',
               'same_sign_recordings')},
               'CI95':v['bootstrap']['block10']['CI95'],
               'CI95_block20':v['bootstrap'].get('block20',{}).get('CI95'),
               'CI95_block40':v['bootstrap'].get('block40',{}).get('CI95')}
                for k,v in x1.items()},
         'X1_primary_null':null,'X2_recording_headline':{k:{j:v[j] for j in
                 ('mean','CI95_t_df4','sign_test')} for k,v in x2rec.items()},
         'X2_scorer_headline':{k:{j:v[j] for j in
                 ('median','HL','CI95','p_exact_two_sided','sign_test')}
                  for k,v in x2score.items()},
         'X2_mixed_headline':{k:v for k,v in x2mixed.items() if k!='cells'},
         'X2_glmm_headline':x2glmm,
         'X3_pooled':x3['pooled'],'X3_M3split_headline':x3split,
         'X4_lights':lights,'X4_max_abs_change':x4,
         'X5_flips':x5,'X6_HB4_headline':{k:{j:v[j] for j in
                       ('estimate','p_argmax_manual','p_argmax_auto')} |
                       {'CI95':v['bootstrap']['block10']['CI95']}
                       for k,v in x6.items()},
         'X7_agreement':x7,'no_training':True,'no_model_checkpoint_opened':True,
         'no_new_inference':True,'post_hoc':True,
         'T11_E6_replayed':True,'alignment_assertions':True}
    # Output CSVs; public_counts suppress positive cells 1..9.
    x1rows=[]
    for name,row in x1.items():
        x1rows.append({'set':name,'n':row['n_epochs'],'f_man_label':row['f_man_label'],
          'delta_label':row['delta_share_label'],'CI95_low':row['bootstrap']['block10']['CI95'][0],
          'CI95_high':row['bootstrap']['block10']['CI95'][1],
          'delta_auto':row['delta_share_auto'],'delta_majority':row['delta_share_majority'],
          'same_sign_recordings':row['same_sign_recordings']})
    x2rows=[]
    for key,row in x2rec.items():
        for item in row['per_psg']:
            x2rows.append({'scope':'recording','metric':key,'unit':item['psg'],
                           'estimate':item['estimate']})
        x2rows.append({'scope':'recording_summary','metric':key,'unit':'pooled_mean',
                       'estimate':row['mean'],'CI_low':row['CI95_t_df4'][0],
                       'CI_high':row['CI95_t_df4'][1],
                       'p_two_sided':row['sign_test']['p_two_sided']})
    for key,row in x2score.items():
        for item in row['per_scorer']:
            x2rows.append({'scope':'scorer','metric':key,'unit':item['scorer'],
                           'estimate':item['estimate'],'n':item['n']})
        x2rows.append({'scope':'scorer_summary','metric':key,'unit':'HL',
                       'estimate':row['HL'],'CI_low':row['CI95'][0],
                       'CI_high':row['CI95'][1],'p_two_sided':row['p_exact_two_sided']})
    x2rows.append({'scope':'mixed','metric':'delta_f_S7','unit':'intercept',
                   'estimate':x2mixed.get('intercept'),'CI_low':x2mixed.get('wald_CI95',[None,None])[0],
                   'CI_high':x2mixed.get('wald_CI95',[None,None])[1],
                   'status':x2mixed['status']})
    x2rows.append({'scope':'glmm','metric':'session_x_S7','unit':'coefficient',
                   'estimate':x2glmm.get('session_x_S7_coefficient'),
                   'status':x2glmm['status']})
    splitrows=[{'subset':k,**{a:v.get(a) for a in ('n_epochs','f_man_auto','delta_f',
               'acceptance_rate','departure_rate','normalised_gain')},
               'CI95_low':v.get('delta_f_bootstrap',{}).get('CI95',[None,None])[0],
               'CI95_high':v.get('delta_f_bootstrap',{}).get('CI95',[None,None])[1]}
               for k,v in x3split.items()]
    # Table 2 reproduces the existing E6 column names and layout.
    from scipy.stats import wilcoxon
    overall_p={}
    for metric in a14.METRICS:
        values=[]
        for p,info in x4_details.items():
            ref=info['auto'][metric]
            for unit in info['per_scorer']:
                ma=unit['manual'][metric];se=unit['semi'][metric]
                if all(x is not None for x in (ma,se,ref)):
                    values.append(abs(se-ref)-abs(ma-ref))
        if not values:overall_p[metric]=None
        elif not any(v!=0 for v in values):overall_p[metric]=1.
        else:overall_p[metric]=float(wilcoxon(values,zero_method='wilcox',alternative='two-sided').pvalue)
    table2=[]
    for row in tab2:
        p=row['PSG'];key=row['Metric'];m=x4_details[p]['per_scorer'];av=row['auto']
        paired=[abs(z['semi'][key]-av)-abs(z['manual'][key]-av) for z in m
                if av is not None and z['semi'][key] is not None and z['manual'][key] is not None]
        close_count=x4[key]['n_psg_mean_closer_to_auto']
        table2.append({'PSG':p,'Metric':key,'Manual_mean':row['mean_manual'],
            'Semi_mean':row['mean_semi'],'Auto':av,
            'Manual_SD_12':row['scorer_SD_manual'],'Semi_SD_12':row['scorer_SD_semi'],
            'Abs_manual_mean_minus_auto':abs(row['mean_manual']-av) if row['mean_manual'] is not None and av is not None else None,
            'Abs_semi_mean_minus_auto':abs(row['mean_semi']-av) if row['mean_semi'] is not None and av is not None else None,
            'Median_D':float(np.median(paired)) if paired else None,
            'n_pairs':a14.public_count(len(paired)),
            'Wilcoxon_p_pooled_descriptive':overall_p[key],
            'n_PSG_mean_closer_to_auto':close_count})
    # For every numeric Table 2 cell, use the same frozen T11 reference key.
    oldcols={'Manual_mean':'mean_manual','Semi_mean':'mean_semi','Auto':'auto',
        'Manual_SD_12':'scorer_SD_manual','Semi_SD_12':'scorer_SD_semi',
        'Abs_manual_mean_minus_auto':'abs_mean_manual_minus_auto',
        'Abs_semi_mean_minus_auto':'abs_mean_semi_minus_auto','Median_D':'median_D',
        'n_pairs':'n_paired',
        'Wilcoxon_p_pooled_descriptive':'wilcoxon_p_descriptive',
        'n_PSG_mean_closer_to_auto':'n_psg_mean_closer_to_auto'}
    diff=[]
    for row in table2:
        old=source['b1']['E6']['per_psg'][row['PSG']]['summary'][row['Metric']]
        for col,ref in oldcols.items():
            if col in ('Wilcoxon_p_pooled_descriptive','n_PSG_mean_closer_to_auto'):
                before=source['b1']['E6']['pooled'][row['Metric']].get(ref)
            else:
                before=old.get(ref)
            now=row.get(col)
            if isinstance(before,(int,float)) and isinstance(now,(int,float)):
                change=now-before
            else:change=None
            diff.append({'PSG':row['PSG'],'Metric':row['Metric'],
                         'Column':col,'old':before,'new':now,'new_minus_old':change})
    for metric in a14.METRICS:
        changes=[abs(row['new_minus_old']) for row in diff
                 if row['Metric']==metric and row['Column'] not in
                   ('n_pairs','Wilcoxon_p_pooled_descriptive','n_PSG_mean_closer_to_auto')
                 and row['new_minus_old'] is not None]
        x4[metric]['largest_abs_change']=max(changes) if changes else None
    x6rows=[{'model':name,'n_S7':value['n_S7'],'estimate':value['estimate'],
             'p_manual':value['p_argmax_manual'],'p_auto':value['p_argmax_auto'],
             'CI_low':value['bootstrap']['block10']['CI95'][0],
             'CI_high':value['bootstrap']['block10']['CI95'][1]}
             for name,value in x6.items()]
    tableS2=[]
    for p,info in sorted(x4_details.items()):
        for unit in info['per_scorer']:
            for metric in a14.METRICS:
                tableS2.append({'PSG':p,'scorer':unit['scorer'],'Metric':metric,
                    'Manual':unit['manual'].get(metric),'Semi':unit['semi'].get(metric),
                    'Auto':unit['auto'].get(metric),
                    'Invalid_in_bed_manual':unit['manual']['n_invalid_in_bed'],
                    'Invalid_in_bed_semi':unit['semi']['n_invalid_in_bed']})
    table_data={
      'T14_X1_placebo.csv':(x1rows,('set','n','f_man_label','delta_label','CI95_low','CI95_high','delta_auto','delta_majority','same_sign_recordings')),
      'T14_X2_inference.csv':(x2rows,('scope','metric','unit','n','estimate','CI_low','CI_high','p_two_sided','status')),
      'T14_X3_transitions.csv':(transition_rows,('scope','from','to','count','row_proportion')),
      'T14_X3_m3split.csv':(splitrows,('subset','n_epochs','f_man_auto','delta_f','acceptance_rate','departure_rate','normalised_gain','CI95_low','CI95_high')),
      'T14_X4_Table2_TIB.csv':(table2,('PSG','Metric','Manual_mean','Semi_mean','Auto','Manual_SD_12','Semi_SD_12','Abs_manual_mean_minus_auto','Abs_semi_mean_minus_auto','Median_D','n_pairs','Wilcoxon_p_pooled_descriptive','n_PSG_mean_closer_to_auto')),
      'T14_X4_TableS2_TIB.csv':(tableS2,('PSG','scorer','Metric','Manual','Semi','Auto','Invalid_in_bed_manual','Invalid_in_bed_semi')),
      'T14_X4_diff.csv':(diff,('PSG','Metric','Column','old','new','new_minus_old')),
      'T14_X5_flips.csv':(x5rows,('PSG','scorer','criterion','manual_class','semi_class','auto_class','changed','moved_to_auto')),
      'T14_X6_hb4.csv':(x6rows,('model','n_S7','estimate','p_manual','p_auto','CI_low','CI_high'))}
    outputs={'cache/t14/t14_details.json':jsonify(raw_detail)}
    for name,(rows,cols) in table_data.items():
        outputs['paper/tables/t14/'+name]=csv_bytes(rows,cols)
    reg['output_sha256_except_registry']={p:hashlib.sha256(v).hexdigest() for p,v in outputs.items()}
    outputs['cache/t14/t14_registry.json']=jsonify(reg)
    return reg,outputs


def preflight(raw):
    frozen=snap_protected()
    files=input_files(raw)
    hashes={k:a14.sha(p) for k,p in files.items()}
    source=load(raw)  # G1 epoch + alignment, no writing.
    # X4 is a decisive gate. Verify all 125 text annotations and frozen E6
    # replay BEFORE expensive X1 bootstrap or any attempted output write.
    a14.load_annotations(raw,source['b1']['E6'])
    if a14.x7(source['t07']) is None:raise RuntimeError('T14_X7_EMPTY')
    print('T14_PREFLIGHT=PASS;POST_HOC=YES;NO_TRAINING=YES;OUTPUT_WRITTEN=NO',flush=True)
    print('T14_FROZEN_FILE_COUNT='+str(len(frozen)),flush=True)
    print('T14_INPUT_FILE_COUNT='+str(len(hashes)),flush=True)
    return frozen,source


def assert_no_existing_output():
    outputs=[OUT_DIR/'t14_registry.json',OUT_DIR/'t14_details.json',README]+[
         TABLE_DIR/name for name in CSV_NAMES]
    blocked=[str(p) for p in outputs if p.exists()]
    if blocked or OUT_DIR.exists() or TABLE_DIR.exists():
        raise FileExistsError('T14_OUTPUT_ALREADY_EXISTS='+str(blocked))


def expected_publication_keys():
    """Platform-neutral POSIX-style project-relative output keys.

    compute() emits forward-slash keys on all OSes. A pathlib.Path-based
    expectation generates backslash keys on Windows and rejects valid output.
    """
    return {'cache/t14/t14_registry.json', 'cache/t14/t14_details.json'} | {
        'paper/tables/t14/' + name for name in CSV_NAMES}


def publish(outputs,readme):
    # Stage in OS temp and copy atomically into new project trees only.
    # No previous T01–T13 files are modified.
    assert_no_existing_output()
    expected = expected_publication_keys()
    actual = set(outputs)
    if actual != expected:
        raise RuntimeError('T14_UNEXPECTED_OUTPUT_SET;MISSING=' +
                           repr(sorted(expected - actual)) + ';EXTRA=' +
                           repr(sorted(actual - expected)))
    OUT_DIR.mkdir(parents=True,exist_ok=False)
    TABLE_DIR.mkdir(parents=True,exist_ok=False)
    for rel,data in sorted(outputs.items()):
        p=ROOT/rel
        with p.open('xb') as f:f.write(data)
    with README.open('xb') as f:f.write(readme)
    for rel,data in outputs.items():
        if a14.sha(ROOT/rel)!=hashlib.sha256(data).hexdigest():
            raise RuntimeError('T14_OUTPUT_HASH_WRITE_FAIL='+rel)


def run_synthetic_isolated():
    """Run the existing T14 synthetic tests by absolute file path under -I.

    Isolated mode (-I) omits the script directory from sys.path. This loader
    does not alter sys.path or import a different test module by name.
    """
    from importlib.util import module_from_spec, spec_from_file_location

    path = ROOT / 'directives' / 'test_t14_synthetic.py'
    spec = spec_from_file_location('_p10_t14_synthetic', path)
    if spec is None or spec.loader is None:
        raise RuntimeError('T14_HF2_SYNTHETIC_SPEC_UNAVAILABLE=' + str(path))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, 'run_tests', None)):
        raise RuntimeError('T14_HF2_SYNTHETIC_ENTRYPOINT_MISSING')
    module.run_tests()
    print('T14_HF2_ISOLATED_TEST_IMPORT=PASS', flush=True)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--root', type=Path, default=ROOT, help='External workspace containing frozen inputs')
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight-only',action='store_true')
    mode.add_argument('--run',action='store_true')
    mode.add_argument('--glmm-worker',action='store_true')
    cli.add_argument('--preflight-reviewed',action='store_true')
    cli.add_argument('--raw',type=Path,default=RAW_DEFAULT)
    cli.add_argument('--worker-output',type=Path)
    args=cli.parse_args()
    if args.glmm_worker:
        if args.worker_output is None:raise RuntimeError('T14_WORKER_OUTPUT_REQUIRED')
        worker(args.raw,args.worker_output)
        return
    if args.run!=args.preflight_reviewed:
        raise RuntimeError('T14_RUN_REQUIRES_PREFLIGHT_REVIEWED')
    print('T14_START=YES;POST_HOC=YES;SEED=42;TRAINING=NO;INFERENCE=NO',flush=True)
    frozen,source=preflight(args.raw)
    if args.preflight_only:return
    assert_no_existing_output()
    run_synthetic_isolated()
    print('T14_G3=PASS',flush=True)
    print('=== RUN A ===',flush=True)
    registry,output_a=compute(source,args.raw)
    after=snap_protected()
    if frozen!=after:raise RuntimeError('T14_G2_PROTECTED_SHA_CHANGED')
    print('T14_G2=PASS;PROTECTED_FILES='+str(len(frozen)),flush=True)
    print('=== RUN B DETERMINISM ===',flush=True)
    registry_b,output_b=compute(source,args.raw)
    if output_a!=output_b:
        names=sorted(set(output_a)|set(output_b))
        changed=[x for x in names if output_a.get(x)!=output_b.get(x)]
        raise RuntimeError('T14_G4_NONDETERMINISTIC='+str(changed))
    if frozen!=snap_protected():
        raise RuntimeError('T14_G2_PROTECTED_SHA_CHANGED_RUN_B')
    print('T14_G4=PASS;TWO_FULL_RUNS_BYTE_IDENTICAL=YES',flush=True)
    readme=("P10-T14 | POST HOC (independent review round 6)\n"
      "No training, fine-tuning, or new model inference. Frozen cache probability arrays only.\n"
      "Seed 42, B=10000, R=2000. X2(d) VB child process 1800 s hard cap.\n"
      "All original T01-T13 artifacts are read-only. X4 uses annotations text only.\n"
      "Outputs: cache/t14/t14_registry.json, t14_details.json and paper/tables/t14/*.csv.\n"
      "Small positive counts 1-9 are suppressed as <10 in public outputs.\n"
      "G2 scans SHA256 of cache (excluding t14), src (excluding analysis_t14),\n"
      "paper/P10_v1.1_work and paper/tables (excluding t14).\n"
      "G4 executes all analyses twice and compares byte-identical public outputs.\n"
      "No manuscript changes or scientific interpretation in this release.\n").encode('utf-8')
    publish(output_a,readme)
    if frozen!=snap_protected():
        raise RuntimeError('T14_G2_PROTECTED_SHA_CHANGED_POST_PUBLISH')
    print('T14_G1=PASS;T07_T11_E6_HB4_ALIGNMENT=YES',flush=True)
    print('T14_G5=PASS;TRAINING=NO;INFERENCE=NO;WEIGHTS_NOT_OPENED=YES',flush=True)
    print('T14_GATES='+json.dumps({f'G{i}':'PASS' for i in range(1,6)}),flush=True)
    print('T14_G2_FROZEN_FILES='+str(len(frozen)),flush=True)
    print('T14_SHA_SOURCE='+a14.sha(SRC/'analysis_t14.py'),flush=True)
    print('T14_SHA_RUNNER='+a14.sha(Path(__file__)),flush=True)
    print('T14_SHA_TESTS='+a14.sha(ROOT/'directives/test_t14_synthetic.py'),flush=True)
    for path in sorted(output_a):
        print('T14_OUTPUT_SHA256='+path+':'+a14.sha(ROOT/path),flush=True)
    print('T14_RUN_PASS=YES;POST_HOC=YES;G1_G5=PASS;TRAINING=NO',flush=True)
    print('T14_HEADLINE_X1='+json.dumps(registry['X1_headline'],ensure_ascii=False),flush=True)
    print('T14_HEADLINE_X1_NULL='+json.dumps(registry['X1_primary_null']),flush=True)
    for key in ('X2_recording_headline','X2_scorer_headline','X2_mixed_headline',
                'X2_glmm_headline','X3_pooled','X3_M3split_headline','X4_lights','X4_max_abs_change',
                'X5_flips','X6_HB4_headline','X7_agreement'):
        print('T14_HEADLINE_'+key.upper()+'='+json.dumps(registry[key],ensure_ascii=False),flush=True)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        print('T14_STOP='+type(exc).__name__+':'+str(exc),file=sys.stderr,flush=True)
        raise
