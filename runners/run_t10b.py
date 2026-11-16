"""P10-T10b one-pass, noninteractive, no retraining or new inference."""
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
import json
from pathlib import Path
import sys
import time

ROOT=Path(str(_T11R_ROOT.parent))
PROJECT=ROOT/'P10_Sleep_Disagreement'
CACHE=PROJECT/'cache'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from recover_t10b import (_load_json, _full_vote_arrays, s1_components,per_psg_descriptives,
                          hb1_recovery, header_integrity, recovered_payload,publish_recovered)
from registry_t10 import sha


def main():
    begin=time.perf_counter()
    print('T10B_START=YES;NEW_INFERENCE=NO;NEURAL_TRAINING=NO;RECALIBRATION=NO;PROMPTS=NO',flush=True)
    # The original registry was frozen at the documented T10 hash.
    old_sha=sha(CACHE/'t10_registry.json') if (CACHE/'t10_registry.json').exists() else None
    expected='5a87dbaa8f5ba39a1b8dd70f7677ce4353b4a146a10b657e524eec9bad375747'
    if old_sha!=expected:raise RuntimeError('T10B_FROZEN_T10_REGISTRY_HASH_MISMATCH='+str(old_sha))
    import re
    visual_source=Path(__file__).resolve().parents[1]/'src'/'recover_t10b.py'
    decimal_re=re.compile(r'(?<![A-Za-z0-9_.])\d+\.\d{3,}(?!\d)')
    decimal_issues=[{'line':i,'text':line.strip()} for i,line in enumerate(
        visual_source.read_text(encoding='utf-8').splitlines(),1)
        if decimal_re.search(line) and "'doi':" not in line]
    if decimal_issues:raise RuntimeError('T10B_NEW_RENDERER_HARDCODED_NUMBER='+str(decimal_issues))
    print('T10B_FROZEN_REGISTRY_SHA256=PASS;T10B_NEW_RENDERER_DECIMAL_SCAN=PASS',flush=True)
    fixed=['t06_audit.json','t07_partA.json','t08_metrics.json','t09_partB.json',
           't07_votes.npz','t06_pred_psgipa.npz','t08_pred_psgipa.npz','t08_val_logits.npz',
           't10_registry.json','t10_registry.md']
    for name in fixed:
        if not (CACHE/name).is_file():raise FileNotFoundError('T10B_MISSING_LOCKED_FILE='+name)
    t07=_load_json(CACHE/'t07_partA.json');t09=_load_json(CACHE/'t09_partB.json')
    if t07['sample']['included_epochs']!=5111:raise RuntimeError('T10B_T07_NOT_5111')
    print('T10B_C_RECOVER_S1=START',flush=True)
    a=_full_vote_arrays(CACHE,t07)
    s1=s1_components(a,t07)
    print('T10B_C_S1_CONTRAST_REPLAY='+json.dumps(s1['contrast_checks']),flush=True)
    print('T10B_D_PER_PSG_DESCRIPTIVES=START',flush=True)
    descriptions=per_psg_descriptives(a,t07)
    print('T10B_D_POOLED_CHECK_MAX_ABS_DIFF='+str(descriptions['pooled_replay_max_abs_diff']),flush=True)
    print('T10B_R_LOPO_DETERMINISTIC_REPLAY=START',flush=True)
    hb, oof=hb1_recovery({
        't07_report':CACHE/'t07_partA.json','t08_report':CACHE/'t08_metrics.json',
        'votes':CACHE/'t07_votes.npz','t08_pred':CACHE/'t08_pred_psgipa.npz',
        't06_pred':CACHE/'t06_pred_psgipa.npz','val':CACHE/'t08_val_logits.npz',
    },t09)
    print('T10B_R_AUROC_REPLAY='+json.dumps(hb['check']),flush=True)
    print('T10B_I_HEADER_OVERLAP=START',flush=True)
    heads=header_integrity(ROOT/'data_raw'/'hmc-sleep-staging'/'1.1',
                           ROOT/'data_raw'/'psg-ipa'/'1.0.0'/'Sleep_stages')
    print('T10B_I_HEADER_SUMMARY='+json.dumps(heads),flush=True)
    payload=recovered_payload(s1,descriptions,hb,heads)
    result=publish_recovered(CACHE,PROJECT,payload,oof)
    print('T10B_PUBLICATION='+json.dumps(result),flush=True)
    # Supplement: print frozen evidence only; never recompute statistics.
    frozen={
       'S4_M2':t09['S4']['M2']['pooled'], 'S4_M1':t09['S4']['M1']['pooled'],
       'HB3_M2':t09['HB3']['M2'], 'HB3_M1':t09['HB3']['M1'],
       'HB1_M2_ENTROPY_AUROC':t09['HB1']['models']['M2']['entropy_only_auroc'],
       'HB1_M1_ENTROPY_AUROC':t09['HB1']['models']['M1']['entropy_only_auroc'],
       'HA_EFFECTS_PSG':{k:t07[k]['per_psg'] for k in ('HA1','HA2','HA3')},
       'T07_TERTILES':{'thresholds':t07['HA2']['thresholds'], 'sizes':t07['HA2']['tertile']},
       'HA4_D_VALUES':t07['HA4']['d_values'],
       'HA4_N_POSITIVE':sum(float(z)>0 for z in t07['HA4']['d_values']),
    }
    t08=_load_json(CACHE/'t08_metrics.json')
    for name in ('M1','M2'):
        frozen[name+'_HMC_TEST_PER_CLASS_F1']=t08.get('hmc_test',{}).get(name,{}).get('per_class_f1','NOT_REPORTED')
        frozen[name+'_PSGIPA_PER_CLASS_F1']=t08.get('psgipa',{}).get(name,{}).get('overall',{}).get('per_class_f1','NOT_REPORTED')
    print('T10B_FROZEN_REPORT_ADDENDUM='+json.dumps(frozen,ensure_ascii=False,default=str),flush=True)
    print('T10B_COMPLETE=YES;MISSING=0;TRAINING=NO;INFERENCE=NO;WALL_S='+str(round(time.perf_counter()-begin,2)),flush=True)
    return 0

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as exc:
        print('T10B_ERROR='+type(exc).__name__+':'+str(exc),flush=True)
        raise SystemExit(1)
