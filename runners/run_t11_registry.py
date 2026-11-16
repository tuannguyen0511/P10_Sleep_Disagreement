"""P10-T11 final read-only technical audit or no-overwrite registry release.

Usage: --preflight-only or --run --preflight-reviewed.
Never repeats YASA inference, model fitting, or computational bootstrap.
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
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from registry_t11 import (EXPECTED, OTHER_FROZEN, verify_hashes,
                          validate_reports, verify_probabilities,
                          create_registry, summary_rows, summary_csv,
                          registry_markdown, sha256, require)
from analysis_t11_hf1 import simulate_sessions, load_inputs, prepare

INVENTORY=ROOT/'directives/t11_frozen_source_inventory.json'
SCRIPTS=(
    'src/registry_t11.py',
    'directives/run_t11_registry.py',
    'directives/test_t11_registry_synthetic.py',
    'directives/t11_frozen_source_inventory.json',
)
TARGETS={
    'registry':ROOT/'cache/t11/t11_registry.json',
    'director_report':ROOT/'cache/t11/T11_DIRECTOR_HANDOVER.md',
    'summary':ROOT/'paper/tables/t11/TableT11_ReviewSummary.csv',
    'manifest':ROOT/'directives/t11_manifest.sha256',
}


def first_null_replay(a:dict) -> dict:
    """Replay first seed-42 null replicate twice, without rebuilding all E1."""
    c=a['cm'].astype(np.float64)
    nv=a['nm'].astype(np.int64)
    p=c/nv[:,None]
    h={}
    for posterior in (False,True):
        pair=[]
        for _ in range(2):
            rng=np.random.default_rng(42)
            p_now=(lambda gamma: gamma/gamma.sum(1,keepdims=True))(
                rng.gamma(shape=c+0.5,scale=1.)) if posterior else p
            first,second=simulate_sessions(rng,nv,p_now)
            dig=hashlib.sha256()
            dig.update(np.asarray(first,dtype='<i8').tobytes())
            dig.update(np.asarray(second,dtype='<i8').tobytes())
            pair.append(dig.hexdigest())
        require(pair[0]==pair[1], 'G3_FIRST_REPLICATE_NOT_REPRODUCIBLE')
        h['dirichlet' if posterior else 'empirical']=pair[0]
    return {'status':'PASS_FIRST_REPLICATE_METHOD_REPLAY',
            'first_replicate_sha256':h,
            'limitation':'Original T11 E1 report does not store individual null draws; method-level replay verifies seed determinism but cannot compare to a recorded first-draw hash.'}


def audit() -> tuple[dict,dict,dict,dict,dict]:
    hashed=verify_hashes(ROOT, INVENTORY)
    a=json.loads((ROOT/'cache/t11/t11_phaseA.json').read_text(encoding='utf8'))
    b=json.loads((ROOT/'cache/t11/t11_phaseB1.json').read_text(encoding='utf8'))
    d=json.loads((ROOT/'cache/t11/t11_phaseB2_dual.json').read_text(encoding='utf8'))
    g1,gates=validate_reports(a,b,d)
    probs=verify_probabilities(ROOT)
    _,_,inputs=load_inputs(ROOT)
    t07=json.loads((ROOT/'cache/t07_partA.json').read_text(encoding='utf8'))
    totals={name:int(r['total']) for name,r in t07['sample']['per_psg'].items()}
    state=prepare(inputs['v'],totals)
    reproducibility=first_null_replay(state)
    gates['G3']='PASS_FIRST_REPLICATE_METHOD_REPLAY'
    gates['G6']='PASS_ALIGNMENT_AND_PROBABILITIES;PRETRAINING_OVERLAP_UNVERIFIED'
    gates['G7']='PASS_CHECKED_HASH_SCOPE;NOT_EXHAUSTIVE_T01_T10_RAW_INPUTS'
    gates['G3_evidence']=reproducibility
    # Read-only, independent PHASE A report consistency on the frozen epoch voting set.
    require(int(state['s7'].sum())==g1['S7'] and int(state['s10'].sum())==g1['S10'],
            'G1_DIRECT_VOTE_REPLAY_COUNT')
    require(abs(float(state['df'][state['s7']].mean())-g1['delta_f_S7']) < 1e-12,
            'G1_DIRECT_DF_REPLAY')
    require(abs(float(state['dg'][state['s7']].mean())-g1['delta_g_S7']) < 1e-12,
            'G1_DIRECT_DG_REPLAY')
    return a,b,d,hashed,{'baseline':g1,'gates':gates,'probabilities':probs}


def manifest_text(sources:dict[str,str], produced:dict[str,bytes],
                  script_hashes:dict[str,str]) -> bytes:
    all_items=dict(sources)
    all_items.update(script_hashes)
    for rel,payload in produced.items():
        all_items[rel]=hashlib.sha256(payload).hexdigest()
    # Intentionally omit the manifest itself to avoid recursive hashing.
    data=''.join(f'{digest} *{name}\n' for name,digest in sorted(all_items.items()))
    return data.encode('utf-8')


def main() -> int:
    ap=argparse.ArgumentParser()
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight-only',action='store_true')
    mode.add_argument('--run',action='store_true')
    ap.add_argument('--preflight-reviewed',action='store_true')
    args=ap.parse_args()
    require(args.run==args.preflight_reviewed, 'RUN_REQUIRES_PREFLIGHT_REVIEWED')
    started=time.perf_counter()
    print('T11_REGISTRY_START=YES;POSTHOC=YES;MODEL_INFERENCE=NO;BOOTSTRAP_RERUN=NO',flush=True)
    a,b,d,sources,audit_info=audit()
    print('T11_REGISTRY_SOURCE_SHA_CHECK=PASS;COUNT='+str(len(sources)),flush=True)
    print('T11_REGISTRY_GATES='+json.dumps(audit_info['gates'],separators=(',',':')),flush=True)
    for mode_name in ('main','F4'):
        e=d['E3b_'+mode_name]
        print('T11_REGISTRY_E3B_'+mode_name.upper()+'='+json.dumps({
             'kappa':e['kappa_vs_manual_majority'],
             'kappa_LOO':e['mean_kappa_LOO_12'],
             'competence_gate':e['competence_gate'],
             'PSG1_kappa':e['PSG_1_kappa']['kappa_vs_manual_majority'],
             'HB1_delta_AUROC':e['HB1']['delta_auroc'],
             'HB3_rho':e['HB3']['pooled']['rho_pooled'],
             'S4_rho':e['S4']['pooled']['rho_pooled']},separators=(',',':')),flush=True)
    print('T11_REGISTRY_S4_SIGN='+d['S4_montage_comparison']['status'],flush=True)
    print('T11_REGISTRY_HOLM_ADDONE='+json.dumps(dict(zip(a['Holm_sensitivity']['family'],
                                       a['Holm_sensitivity']['addone_Holm'])),separators=(',',':')),flush=True)
    print('T11_REGISTRY_E1_EMPIRICAL_PSIM='+str(a['E1']['empirical']['S7_delta_f']['p_one_sided_addone']),flush=True)
    print('T11_REGISTRY_ILLUSTRATIVE_LIMITATIONS=YASA_PRETRAINING_OVERLAP_UNVERIFIED;'
          'G7_NOT_EXHAUSTIVE;E6_WILCOXON_DESCRIPTIVE;E7_PSG_QUINTILE_CI_NOT_CLUSTER_VALID',flush=True)
    if args.preflight_only:
        print('T11_REGISTRY_PREFLIGHT_PASS=YES;OUTPUT_WRITTEN=NO',flush=True)
        return 0
    for label,path in TARGETS.items():
        if path.exists():
            raise FileExistsError('T11_REGISTRY_REFUSE_OVERWRITE='+label+':'+str(path))
    script_hashes={rel:sha256(ROOT/rel) for rel in SCRIPTS}
    reg=create_registry(a,b,d,audit_info['baseline'],audit_info['gates'],
                        sources,audit_info['probabilities'],script_hashes)
    rows=summary_rows(a,b,d)
    payload={
        'cache/t11/t11_registry.json':(json.dumps(reg,ensure_ascii=False,indent=2,
                                    allow_nan=False)+'\n').encode('utf-8'),
        'cache/t11/T11_DIRECTOR_HANDOVER.md':registry_markdown(reg,a,b,d),
        'paper/tables/t11/TableT11_ReviewSummary.csv':summary_csv(rows),
    }
    payload['directives/t11_manifest.sha256']=manifest_text(sources,payload,script_hashes)
    require(set(payload)=={str(p.relative_to(ROOT)).replace('\\','/') for p in TARGETS.values()},
            'TARGET_MISMATCH')
    staged=None; created=[]
    try:
        staged=Path(tempfile.mkdtemp(prefix='.t11-registry-',dir=ROOT/'cache/t11'))
        for rel,data in payload.items():
            (staged/Path(rel).name).write_bytes(data)
            require((staged/Path(rel).name).read_bytes()==data, 'STAGE_READBACK='+rel)
        check_before=verify_hashes(ROOT,INVENTORY)
        require(check_before==sources, 'SOURCE_CHANGED_BEFORE_PUBLICATION')
        for rel,data in payload.items():
            dest=ROOT/rel
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open('xb') as f:
                created.append(dest)
                f.write(data);f.flush();os.fsync(f.fileno())
        check_after=verify_hashes(ROOT,INVENTORY)
        require(check_after==sources, 'SOURCE_CHANGED_AFTER_PUBLICATION')
        for rel,data in payload.items():
            require(sha256(ROOT/rel)==hashlib.sha256(data).hexdigest(),
                    'PUBLISHED_OUTPUT_HASH='+rel)
    except BaseException:
        for p in created:p.unlink(missing_ok=True)
        raise
    finally:
        if staged is not None:shutil.rmtree(staged,ignore_errors=True)
    for rel in payload:
        print('T11_REGISTRY_OUTPUT='+rel+';SHA256='+sha256(ROOT/rel),flush=True)
    print('T11_REGISTRY_TECHNICAL_AUDIT_PASS=YES;DIRECTOR_SCIENTIFIC_ACCEPTANCE=PENDING',flush=True)
    print('T11_REGISTRY_WALL_S='+str(round(time.perf_counter()-started,2)),flush=True)
    return 0


if __name__=='__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'T11_REGISTRY_ERROR={type(exc).__name__}:{exc}',flush=True)
        raise SystemExit(1)
