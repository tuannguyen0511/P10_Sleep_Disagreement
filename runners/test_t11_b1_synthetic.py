"""Synthetic-only tests for P10-T11 B1. No real PSG or frozen files."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import cohen_kappa_score

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from analysis_t11_hf1 import prepare, sample_indices
from analysis_t11_b1 import (sleep_metrics,e6_clinical,e10_jackknife,e11_forest,
                             e11_codes,block_tensors,sample_e11_counts,kappa_count,
                             _ha4_from_subset,correlation_rows)
from partA_t07 import _random_effects_fisher
from compute_calibration import compute_model_entropy


def build_mock():
    rng=np.random.default_rng(123)
    recs=[];raw={k:[] for k in ('V_man','V_semi','a','psg_id','epoch_idx')}
    for i in range(5):
        name='SYNTH_'+str(i); vm=[];vs=[];av=[]
        for t in range(200):
            stage=(t//8+i)%5
            manual=rng.choice(5,size=12,p=[.72 if k==stage else .28/4 for k in range(5)]).astype(np.int8)
            auto=(stage+1)%5 if t%3 else stage
            semi=manual.copy()
            replace=rng.random(12)<.35
            semi[replace]=auto
            vm.append(manual);vs.append(semi);av.append(auto)
        vm=np.asarray(vm,np.int8);vs=np.asarray(vs,np.int8);av=np.asarray(av,np.int8)
        recs.append({'name':name,'V_man':vm,'V_semi':vs,'a':av,'epoch_idx':np.arange(200,dtype=int)})
        for t in range(200):
            for k,v in [('V_man',vm[t]),('V_semi',vs[t]),('a',av[t]),('psg_id',name),('epoch_idx',t)]:
                raw[k].append(v)
    a=prepare({k:np.asarray(v) for k,v in raw.items()}, {r['name']:200 for r in recs})
    assert a['n']==1000 and int(a['s7'].sum())>10
    return a,recs,rng


def test_sleep_metrics():
    values=np.array([0,0,1,2,0,4,0,-1],dtype=np.int8)
    got=sleep_metrics(values)
    assert got['n_valid_epochs']==7 and got['n_invalid_epochs']==1
    assert got['TST_min']==1.5
    assert abs(got['SE_percent']-100*3/7)<1e-12
    assert got['sleep_latency_min']==1.0
    assert got['WASO_min']==1.0
    assert got['REM_latency_min']==1.5
    assert got['N1_min']==.5 and got['N2_min']==.5 and got['REM_min']==.5
    assert abs(got['N1_pct_TST']-100/3)<1e-12
    assert got['W_min']+got['TST_min']==got['valid_duration_min']
    # Preserve original clock even when wake or unknown epochs precede sleep.
    other=sleep_metrics(np.array([-1,0,-1,2,4],dtype=np.int8))
    assert other['sleep_latency_min']==1.5
    assert other['REM_latency_min']==.5
    no_rem=sleep_metrics(np.array([0,2,0,0,-1],dtype=np.int8))
    assert no_rem['REM_latency_min'] is None
    print('B1_TEST_E6_CLINICAL_KNOWN_HYPNOGRAM=PASS')


def test_e6(a,recs):
    result=e6_clinical(recs,a)
    assert result['status']=='G5_INTERNAL_CONSISTENCY_PASS'
    assert result['n_psg']==5 and result['n_analytic_epochs']==1000
    assert result['pooled']['TST_min']['n_pairs']==60
    assert result['epochs_vs_T07_verified']
    print('B1_TEST_E6_FULL_EDF_REPLAY=PASS')


def synthetic_frozen(a,p):
    from analysis_t11_b1 import METRICS
    from analysis_t11_b1 import dl_fisher
    from partA_t07 import _ha4
    hm=compute_model_entropy(p)
    frozen={key:_random_effects_fisher(correlation_rows(a,hm,partial))
            for key,partial in [('HB3',False),('S4',True)]}
    ha4=_ha4_from_subset(a,np.ones(a['n'],bool))
    t07={'HA1':{'estimate':float(np.mean(a['hsemi']-a['hman']))},
         'HA2':{'estimate':float(a['df'][a['tert']==2].mean()-a['df'][a['tert']==0].mean()),
                'thresholds':a['thresholds'].tolist()},
         'HA3':{'estimate':float(a['df'][a['s7']].mean())},
         'S2':{'mean_delta_g_S7':{'estimate':float(a['dg'][a['s7']].mean())}},
         'HA4':{'hodges_lehmann':ha4['hodges_lehmann'],'d_values':ha4['d_values']}}
    t09={'HB3':{'M2':{'pooled':frozen['HB3']}},
         'S4':{'M2':{'pooled':frozen['S4']}}}
    return t07,t09


def test_e10_e11(a,rng):
    p=rng.uniform(.01,1.0,size=(a['n'],5));p/=p.sum(axis=1,keepdims=True)
    t07,t09=synthetic_frozen(a,p)
    r10=e10_jackknife(a,t07,t09,p)
    assert r10['status']=='FROZEN_REPLAY_PASS'
    assert len(r10['per_omitted_psg'])==5
    for x in r10['summary'].values():assert x['n_leave_one_psg_out']==5
    print('B1_TEST_E10_FROZEN_REPLAY_JACKKNIFE=PASS')
    # Verify block sufficient-statistic calculation exactly equals direct resampling.
    codes=e11_codes(a)
    tensor=block_tensors(a,codes)
    for seed in (42,43,44):
        indices=sample_indices(a,np.random.default_rng(seed),block=10)
        direct=np.bincount(codes[indices].ravel()[codes[indices].ravel()>=0],minlength=1200).reshape(4,12,5,5)
        actual=sample_e11_counts(tensor,np.random.default_rng(seed),block=10)
        assert np.array_equal(actual,direct),f'SUFF_STATS_MISMATCH_{seed}'
    print('B1_TEST_E11_CIRCULAR_BLOCK_VS_DIRECT=PASS')
    # Exact pooled contingency conversion agrees with sklearn.
    s=0;valid=(a['vm'][:,s]>=0)&(a['vs'][:,s]>=0)
    count=np.bincount(5*a['auto'][valid]+a['vm'][valid,s],minlength=25).reshape(5,5)
    k=float(kappa_count(count))
    k_ref=float(cohen_kappa_score(a['auto'][valid],a['vm'][valid,s],labels=list(range(5))))
    assert abs(k-k_ref)<1e-12
    forest=e11_forest(a,t07,n_boot=50,seed=42)
    assert forest['status']=='FROZEN_HA4_REPLAY_PASS' and len(forest['scorers'])==12
    for r in forest['scorers']:
        assert abs(r['D']-(r['delta_kappa_auto']-r['delta_kappa_LOO']))<1e-12
    print('B1_TEST_E11_SCORER_BOOTSTRAP=PASS')


def main():
    test_sleep_metrics()
    a,recs,rng=build_mock()
    test_e6(a,recs)
    test_e10_e11(a,rng)
    print('T11_B1_SYNTHETIC_PASS=YES;REAL_DATA_USED=NO;TESTS=E6,E10,E11,LOPO,CIRCULAR_BLOCK,KAPPA,CONSERVATION')

if __name__=='__main__':main()
