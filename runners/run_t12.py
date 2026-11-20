#!/usr/bin/env python3
"""P10-T12 v1 post hoc review analyses, read-only preflight and exclusive publishing.

Run from original PC-A checkout: python -I directives/run_t12.py --preflight-only
Then: python -I directives/run_t12.py --run --preflight-reviewed
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np

def _t12r_root():
    from pathlib import Path as _Path
    import sys as _sys
    if '--root' in _sys.argv:
        _i=_sys.argv.index('--root')
        if _i+1 >= len(_sys.argv): raise SystemExit('--root requires a path')
        _v=_Path(_sys.argv[_i+1]).expanduser().resolve()
        del _sys.argv[_i:_i+2]
        if not _v.is_dir(): raise SystemExit('T12R_WORKSPACE_NOT_FOUND')
        return _v
    return _Path(__file__).resolve().parents[1]
ROOT=_t12r_root()
sys.path.insert(0,str(ROOT/'src'))
from analysis_t11_hf1 import (EXPECTED_HASH, load_inputs, prepare, verify_baseline,
                              sha256, redact_count)
from partB_t09 import load_aligned
from analysis_t12 import x1, scorer_resample_null, x3, x4, x5, x6

# These hashes were reported by the completed T11 audited release. Treat them as
# immutable inputs; never create or overwrite any T01--T11 artifact.
T11_LOCKED={
  'cache/t11/t11_phaseA.json':'649cd7d5945b4ddfe0e55dc500e8ac06dee809dc215709d2583bcddce42fbab6',
  'cache/t11/t11_phaseB1.json':'eb600c728903a7b66e43c10d72c79a64198d8bf77469771dbd3f7e4012eeab1b',
  'cache/t11/t11_phaseB2_dual.json':'9d9fd9322f80c6474401b71a65328a70dcb0fa7d628d8e0ffbff9b122a83496a',
  'cache/t11/t11_yasa_m3_dual.npz':'c0eb4279c0c80b5615c0ece54bfdfe65744acfcaf7e01f5afabe39ceec79a7e9',
  'cache/t11/t11_registry.json':'7acd26c25e252e1bef0ab868ff1c1fe920499896bcaebf382edc3aaabb904e36',
  'paper/tables/t11/TableE6_hypnogram.csv':'2a9855da36475c5f39cae7d72f7486b78193f50ad22cc07e348746d679e5e71c',
  'paper/tables/t11/TableT11_ReviewSummary.csv':'b5d9982916be5aaea16ab30603e77bf1723249a41cf8c56e8bce6a92ace27f35',
  'src/analysis_t11_hf1.py':'91b3a1b04aec8b5144e27a2ba3e9e26bb9e0756edc616765e4a3e0d49aa345a2',
  'src/analysis_t11_b1.py':'7052f837c7d168f7bd707da2d9d810fae86fcc69e044152580784a73c766ef49',
  'src/analysis_t11_b2.py':'fa6e610481193abb22c4730d41ca90d161f15c4c729df722ed0058649a10a138',
  'src/analysis_t11_b2_dual.py':'c8406ac95acad1fe3fcf6d1b0d45c8be825f46a98fb12b26f4c3e4616a8f7dd4',
}
# Existing T09 loader requires additional pretrained intermediate inputs, but does
# not rerun a model. Inference, fitting, and network access are never invoked.
T09_INPUTS={
    't07_report':'cache/t07_partA.json',
    't08_report':'cache/t08_metrics.json',
    'votes':'cache/t07_votes.npz',
    't08_pred':'cache/t08_pred_psgipa.npz',
    't06_pred':'cache/t06_pred_psgipa.npz',
    'val':'cache/t08_val_logits.npz',
}
OUTPUTS={
    'X1':'cache/t12/t12_X1.json',
    'X2':'cache/t12/t12_X2.json',
    'X2_draws':'paper/tables/t12/X2_null_draws.csv',
    'X3':'cache/t12/t12_X3.json',
    'X3_psg':'paper/tables/t12/TableX3_per_recording.csv',
    'X3_summary':'paper/tables/t12/TableX3_summary.csv',
    'X4':'cache/t12/t12_X4.json',
    'X4_scorers':'paper/tables/t12/TableX4_scorers.csv',
    'X5':'cache/t12/t12_X5.json',
    'X5_threshold':'paper/tables/t12/TableX5_threshold.csv',
    'X6':'cache/t12/t12_X6.json',
    'registry':'cache/t12/t12_registry.json',
    'manifest':'directives/t12_manifest.sha256',
}
SOURCE_FILES=('src/analysis_t12.py','directives/run_t12.py',
              'directives/test_t12_synthetic.py')


def digest_snapshot():
    """All existing project-file bytes in original research locations.

    Excludes only the new T12 outputs. The reported G5 scope excludes raw data
    outside the project, environment packages, and .git metadata.
    """
    paths=[]
    for subdir in ('src','directives','cache','models','splits','paper/tables','paper/figures'):
        base=ROOT/subdir
        if not base.exists():continue
        for p in base.rglob('*'):
            if not p.is_file():continue
            rel=p.relative_to(ROOT).as_posix()
            if rel.startswith('cache/t12/') or rel.startswith('paper/tables/t12/') or rel in ('directives/t12_manifest.sha256',*SOURCE_FILES):
                continue
            if '__pycache__' in p.parts or p.suffix in ('.pyc','.pyo') or p.name.startswith('.t12'):
                continue
            paths.append((rel,p))
    return {rel:sha256(p) for rel,p in sorted(paths)}


def frozen_gate():
    locked={**EXPECTED_HASH,**T11_LOCKED}
    for rel,want in locked.items():
        path=ROOT/rel
        if not path.is_file():raise FileNotFoundError('T12_REQUIRED_FROZEN_FILE_MISSING='+rel)
        got=sha256(path)
        if got!=want:raise RuntimeError('T12_SOURCE_FROZEN_SHA_CHANGED='+rel+':'+got)
    for rel in T09_INPUTS.values():
        if not (ROOT/rel).is_file():raise FileNotFoundError('T12_T09_ALIGNMENT_INPUT_MISSING='+rel)
    for rel in SOURCE_FILES:
        if not (ROOT/rel).is_file():raise FileNotFoundError('T12_NEW_SOURCE_MISSING='+rel)
    return {rel:sha256(ROOT/rel) for rel in sorted(locked)}


def _read_json(rel):return json.loads((ROOT/rel).read_text(encoding='utf-8-sig'))


def _models(a,source):
    path=ROOT/'cache/t11/t11_yasa_m3_dual.npz'
    with np.load(path,allow_pickle=False) as z:
        if not {'probs_main','probs_F4','psg_id','epoch_idx'}.issubset(z.files):
            raise RuntimeError('T12_M3_PROB_KEY_MISSING')
        if (not np.array_equal(z['psg_id'].astype(str),a['ids']) or
            not np.array_equal(z['epoch_idx'],a['epoch'])):
            raise RuntimeError('T12_M3_EPOCH_ALIGNMENT_FAILED')
        m3=z['probs_main'].astype(float).copy()
        f4=z['probs_F4'].astype(float).copy()
    models={'M1':source['probs']['M1'],'M2':source['probs']['M2'],
            'M3-main':m3,'M3-F4':f4}
    for key,p in models.items():
        if (p.shape!=(5111,5) or not np.isfinite(p).all() or np.any(p<0) or
            np.max(np.abs(p.sum(1)-1))>1e-5):
            raise RuntimeError('T12_MODEL_PROB_INVALID='+key)
    return models


def _csv(rows):
    if not rows:raise RuntimeError('T12_NO_CSV_ROWS')
    out=io.StringIO(newline='')
    fields=list(rows[0])
    w=csv.DictWriter(out,fieldnames=fields,extrasaction='raise')
    w.writeheader()
    for row in rows:
        if list(row)!=fields:raise RuntimeError('T12_CSV_UNSTABLE_COLUMNS')
        w.writerow({k:('n.a.' if v is None else v) for k,v in row.items()})
    return out.getvalue().encode('utf-8-sig')


def _write_json(value):
    return (json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode('utf-8')


def gate3_e6_csv(detail):
    path=ROOT/'paper/tables/t11/TableE6_hypnogram.csv'
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    lookup={(r['PSG'],r['Metric']):r for r in rows}
    if len(rows)!=len(detail) or len(lookup)!=len(detail):
        raise RuntimeError('T12_GATE3_E6_CSV_ROW_COUNT_DRIFT')
    for r in detail:
        old=lookup.get((r['PSG'],r['Metric']))
        if old is None:raise RuntimeError('T12_GATE3_E6_CSV_KEY_MISSING')
        for key,new,oldkey in [('man',r['SD_manual'],'Manual_SD_12'),
                               ('semi',r['SD_semi'],'Semi_SD_12')]:
            if not old[oldkey] or abs(float(old[oldkey])-new)>1e-6:
                raise RuntimeError('T12_GATE3_E6_CSV_SD_DIFF='+str((r['PSG'],r['Metric'],key)))
    return True


def run():
    cli=argparse.ArgumentParser()
    modes=cli.add_mutually_exclusive_group(required=True)
    modes.add_argument('--preflight-only',action='store_true')
    modes.add_argument('--run',action='store_true')
    cli.add_argument('--preflight-reviewed',action='store_true')
    args=cli.parse_args()
    if args.run != args.preflight_reviewed:
        raise RuntimeError('T12_REQUIRE_--run_--preflight-reviewed_TOGETHER')
    start=time.perf_counter()
    print('T12_START=YES;DATE=2026-11-17;POSTHOC_REVIEW_ROUND2=YES;NO_TRAINING=YES;SEED=42',flush=True)
    frozen=frozen_gate()
    old_snapshot=digest_snapshot()
    t07,t09,inputs=load_inputs(ROOT)
    totals={name:int(vals['total']) for name,vals in t07['sample']['per_psg'].items()}
    a=prepare(inputs['v'],totals)
    g1=verify_baseline(a,t07,t09)
    source=load_aligned({k:ROOT/rel for k,rel in T09_INPUTS.items()})
    if (source['n']!=a['n'] or
        not np.array_equal(source['v']['psg_id'].astype(str),a['ids']) or
        not np.array_equal(source['v']['epoch_idx'],a['epoch']) or
        not np.array_equal(source['majority'],a['majority'])):
        raise RuntimeError('T12_T09_T11_ALIGNMENT_FAIL')
    models=_models(a,source)
    a11=_read_json('cache/t11/t11_phaseA.json')
    b11=_read_json('cache/t11/t11_phaseB1.json')
    d11=_read_json('cache/t11/t11_phaseB2_dual.json')
    print('T12_PREFLIGHT_G1='+json.dumps(g1,separators=(',',':')),flush=True)
    print('T12_FROZEN_INPUT_SHA=PASS;T01_T11_SNAPSHOT_FILES='+str(len(old_snapshot)),flush=True)
    print('T12_T09_ALIGNMENT=PASS;M3_DUAL_ALIGNMENT=PASS',flush=True)
    if args.preflight_only:
        print('T12_PREFLIGHT_PASS=YES;OUTPUT_WRITTEN=NO;ANALYSES_EXECUTED=NO',flush=True)
        return 0
    for key,rel in OUTPUTS.items():
        if (ROOT/rel).exists():raise FileExistsError('T12_REFUSE_OVERWRITE='+key+':'+rel)
    print('T12_COMPUTE=X1_DL_FISHER_Z_ANALYTIC',flush=True)
    one=x1(source,t09,d11,models)
    print('T12_GATE1=PASS;E7_HB3_S4_POINTS_REPLAYED=YES',flush=True)
    print('T12_COMPUTE=X2_SCORER_STRUCTURE_NULL_R2000',flush=True)
    two,draws=scorer_resample_null(a)
    # Recompute replicate #1 deterministically (not a cross-check to absent T11 null draws).
    _small,dfirst=scorer_resample_null(a,n_rep=1)
    for key in ('S7','S10'):
        for f in ('delta_f','delta_g','n'):
            if not np.array_equal(draws[key][f][:1],dfirst[key][f],equal_nan=True):
                raise RuntimeError('T12_GATE2_FIRST_REPLICATE_NOT_REPRODUCED')
    print('T12_GATE2=PASS;R=2000;SEED42_FIRST_REPLICATE=PASS',flush=True)
    print('T12_COMPUTE=X3_ROBUST_SLEEP_METRICS_FROM_FROZEN_E6',flush=True)
    three,detail,summary=x3(b11['E6'])
    gate3_e6_csv(detail)
    print('T12_GATE3=PASS;E6_SD_REPLAY=YES',flush=True)
    print('T12_COMPUTE=X4_EXACT_SPEARMAN_12_FACTORIAL',flush=True)
    four,score_rows=x4(a,t07,a11['E2'])
    print('T12_COMPUTE=X5_THRESHOLD_SWEEP_BOOTSTRAP_B10000',flush=True)
    five,threshold_rows=x5(a,t07,n_boot=10000)
    t7=threshold_rows[0];t10=threshold_rows[3]
    if t7['n']!=494 or abs(t7['delta_f']-0.2090080971659919)>.0005 or t10['n']!=146 or abs(t10['delta_f']-0.22659817351598174)>.0005:
        raise RuntimeError('T12_GATE4_THRESHOLDS_FAIL')
    print('T12_GATE4=PASS;K7_494;K10_146',flush=True)
    print('T12_COMPUTE=X6_PAIRED_KAPPA',flush=True)
    six=x6(a,t07)
    if digest_snapshot()!=old_snapshot or frozen_gate()!=frozen:
        raise RuntimeError('T12_GATE5_FROZEN_CHANGED_DURING_COMPUTE')
    print('T12_GATE5=PASS;FROZEN_FILES_BEFORE_AFTER_IDENTICAL',flush=True)
    nullrows=[{'replicate':j+1,
               'S7_delta_f':float(draws['S7']['delta_f'][j]),
               'S7_delta_g':float(draws['S7']['delta_g'][j]),
               'S7_n':redact_count(draws['S7']['n'][j])}
              for j in range(2000)]
    registry={'task':'P10-T12','status':'POSTHOC_REVIEW2_ANALYSIS_COMPLETE',
              'date':'2026-11-17','seed':42,'R':2000,'bootstrap_B':10000,
              'G1':'PASS','G2':'PASS','G3':'PASS','G4':'PASS','G5':'PASS',
              'source_artifact_snapshot_sha256':hashlib.sha256(_write_json(old_snapshot)).hexdigest(),
              'source_artifact_snapshot_n_files':len(old_snapshot),
              'small_count_rule':'1–9 shown as <10 in public tables and aggregate report',
              'limitations':'Post hoc; five PSGs; E7 DL CI exploratory; X4 permutation conditional on 12 scorers; no raw epoch data published'}
    # Flat traceability keys. Detailed per-PSG and scorer outputs remain in X1--X6 files.
    for model,row in one['E7'].items():
        for variant,v in row['variants'].items():
            base=f'X1_{model}_{variant}'
            for key in ('rho_pooled','ci95','p_raw','I2_percent'):
                registry[f'{base}_{key}']=v['pooled'][key]
    for model,row in one['HB3_S4_analytic'].items():
        for metric,entry in row.items():
            registry[f'X1_{model}_{metric}_p_analytic']=entry['pooled']['p_raw']
    for subset in ('S7','S10'):
        for val in ('delta_f','delta_g'):
            for name,v in two[subset][val].items():
                registry[f'X2_{subset}_{val}_{name}']=v
    registry['X3_REM_latency_median_SD_manual']=three['REM_latency_median_SD_manual']
    registry['X3_REM_latency_median_SD_semi']=three['REM_latency_median_SD_semi']
    for label,v in four['spearman'].items():
        registry[f'X4_{label}_rho']=v['rho'];registry[f'X4_{label}_p_exact']=v['p_exact']
    for row in threshold_rows:
        for field in ('n','delta_f','delta_g','ci_delta_f','ci_delta_g'):
            registry[f"X5_k{row['threshold']}_{field}"]=row[field]
    for name,v in six['summary'].items():
        for metric,stat in v.items():registry[f'X6_{name}_{metric}']=stat
    for rel,digest in sorted(frozen.items()):
        registry['source_sha256_'+rel.replace('/','__').replace('.','_')]=digest
    for rel in SOURCE_FILES:
        registry['script_sha256_'+rel.replace('/','__').replace('.','_')]=sha256(ROOT/rel)
    payload={
      'X1':_write_json(one),'X2':_write_json(two),
      'X2_draws':_csv(nullrows),'X3':_write_json(three),
      'X3_psg':_csv(detail),'X3_summary':_csv(summary),
      'X4':_write_json(four),'X4_scorers':_csv(score_rows),
      'X5':_write_json(five),'X5_threshold':_csv(threshold_rows),
      'X6':_write_json(six),'registry':_write_json(registry),
    }
    manifest_lines=[]
    for rel in SOURCE_FILES:
        manifest_lines.append(f'{sha256(ROOT/rel)}  {rel}')
    for rel in sorted(frozen):
        manifest_lines.append(f'{frozen[rel]}  {rel}')
    for key,data in payload.items():
        manifest_lines.append(f'{hashlib.sha256(data).hexdigest()}  {OUTPUTS[key]}')
    payload['manifest']=('\n'.join(sorted(manifest_lines))+'\n').encode('utf-8')
    # Stage and validate bytes. Directory names are exclusive to T12.
    stage_dir=ROOT/'cache/t12';stage_dir.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.t12-stage-',dir=stage_dir))
    created=[]
    try:
        for key,data in payload.items():
            (stage/key).write_bytes(data)
        if digest_snapshot()!=old_snapshot or frozen_gate()!=frozen:
            raise RuntimeError('T12_GATE5_CHANGED_BEFORE_PUBLISH')
        for key,rel in OUTPUTS.items():
            dst=ROOT/rel;dst.parent.mkdir(parents=True,exist_ok=True)
            with (stage/key).open('rb') as f, dst.open('xb') as g:
                created.append(dst)
                shutil.copyfileobj(f,g,1024*1024);g.flush();os.fsync(g.fileno())
        # Verify output bytes, no need for a re-analysis.
        for key,data in payload.items():
            if sha256(ROOT/OUTPUTS[key])!=hashlib.sha256(data).hexdigest():
                raise RuntimeError('T12_OUTPUT_SHA_MISMATCH='+key)
        if digest_snapshot()!=old_snapshot or frozen_gate()!=frozen:
            raise RuntimeError('T12_GATE5_CHANGED_AFTER_PUBLISH')
    except BaseException:
        for f in created:f.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(stage,ignore_errors=True)
    for key,rel in OUTPUTS.items():
        print(f'T12_OUTPUT={rel};SHA256={sha256(ROOT/rel)}',flush=True)
    print('T12_GATES='+json.dumps(registry['five_gates'],separators=(',',':')),flush=True)
    print('T12_X1_SUMMARY='+json.dumps({k:{v:one['E7'][k]['variants'][v]['pooled'] for v in ('Hman_positive','deltaH_over_Hman')} for k in one['E7']},separators=(',',':')),flush=True)
    print('T12_X1_HB3_S4='+json.dumps({k:{v:p['pooled'] for v,p in one['HB3_S4_analytic'][k].items()} for k in one['HB3_S4_analytic']},separators=(',',':')),flush=True)
    print('T12_X2_SUMMARY='+json.dumps(two,separators=(',',':')),flush=True)
    print('T12_X3_SUMMARY='+json.dumps(summary,separators=(',',':')),flush=True)
    print('T12_X3_LATENCY_SD='+json.dumps(three['latency_SD_pairs'],separators=(',',':')),flush=True)
    print('T12_X3_REM_LATENCY_MEDIAN_SD='+json.dumps([three['REM_latency_median_SD_manual'],three['REM_latency_median_SD_semi']]),flush=True)
    print('T12_X4_SPEARMAN='+json.dumps(four['spearman'],separators=(',',':')),flush=True)
    print('T12_X5_THRESHOLDS='+json.dumps(threshold_rows,separators=(',',':')),flush=True)
    print('T12_X6_KAPPA='+json.dumps(six['summary'],separators=(',',':')),flush=True)
    print('T12_ANALYSIS_PASS=YES;T12_SCIENTIFIC_ACCEPTANCE=PENDING_DIRECTOR',flush=True)
    print(f'T12_WALL_S={time.perf_counter()-start:.2f}',flush=True)
    return 0

if __name__=='__main__':
    try:raise SystemExit(run())
    except Exception as exc:
        print('T12_ERROR='+type(exc).__name__+':'+str(exc),flush=True)
        raise SystemExit(1)
