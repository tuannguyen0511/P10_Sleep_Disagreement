"""Synthetic-only P10-T11 Phase A unit tests; no PSG or frozen artifacts."""
from __future__ import annotations
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from analysis_t11_hf1 import (prepare, e4, e1_null, e2, e13_descriptive,
                          e5, e9, e12, e8_m2, ci_for_mask, distance_to_auto_change,
                          sample_indices, holm, entropy, redact_count, simulate_sessions, unanimous_auto_mask)


def mock():
    rng=np.random.default_rng(41)
    data={k:[] for k in ('V_man','V_semi','a','psg_id','epoch_idx')}
    total={}
    for p in range(5):
        name='SYNTH_'+str(p)
        total[name]=200
        for t in range(200):
            if t in (44,45,80):
                continue  # missing epochs, not a compressed timeline
            stage=(t//10+p)%5
            auto=(stage+1)%5 if t%4 else stage
            man=np.full(12,stage,dtype=np.int8)
            n_top=(12,9,7)[t%3]
            for j in range(n_top,12):
                man[j]=(stage+1+(j-n_top)%2)%5
            semi=man.copy()
            if auto!=stage:
                semi[:5]=auto
            if t%31==0:
                semi[:]=auto  # unanimous auto on some epochs
            for key,val in [('V_man',man),('V_semi',semi),('a',auto),('psg_id',name),('epoch_idx',t)]:
                data[key].append(val)
    out={k:np.asarray(v) for k,v in data.items()}
    return prepare(out,total)


def main():
    a=mock()
    assert len(a['names'])==5 and a['n']==985
    assert len(a['timelines'])==5 and all(len(g)==200 for g in a['timelines'])
    assert all((g<0).sum()==3 for g in a['timelines'])
    assert int(a['s7'].sum())>0 and int(a['s10'].sum())>0
    assert len(sample_indices(a,np.random.default_rng(42)))>0
    x=sample_indices(a,np.random.default_rng(42))
    y=sample_indices(a,np.random.default_rng(42))
    assert np.array_equal(x,y)
    assert redact_count(0)==0 and redact_count(1)=='<10' and redact_count(10)==10
    assert entropy(np.array([[12,0,0,0,0]]))[0]==0
    p4=e4(a,n_boot=100)
    assert p4['max_conservation_abs_error']<1e-12
    assert len(p4['paired_manual_to_semi_5x5'])==5
    p1=e1_null(a,r=30,seed=42)
    p1repeat=e1_null(a,r=30,seed=42)
    assert p1==p1repeat
    assert p1['S7_delta_f']['n_valid']==30
    p1post=e1_null(a,r=30,seed=42,posterior=True)
    assert p1post['S7_delta_g']['n_valid']==30
    # E1: 10, 11 and 12 voters must remain 10, 11 and 12 in both simulated sessions.
    rnga=np.random.default_rng(42)
    nv=np.array([10,11,12], dtype=np.int64)
    pr=np.full((3,5),.2)
    one,two=simulate_sessions(rnga,nv,pr)
    assert np.array_equal(one.sum(axis=1),nv)
    assert np.array_equal(two.sum(axis=1),nv)
    # E2: a scorer who disagrees with unanimous other-11 MUST NOT be confident.
    vman=np.array([[1]*12,[3]+[1]*11],dtype=np.int8)
    vsem=np.array([[2]*12,[2]*12],dtype=np.int8)
    e2case={'vm':vman,'vs':vsem,'auto':np.array([2,2],dtype=np.int8),
            'n':2,'s7':np.array([False,False])}
    p2case=e2(e2case)
    assert p2case['unanimous_other11_same_as_manual']['scorers'][0]['n']=='<10'
    assert p2case['remaining_after_unanimous_other11']['scorers'][0]['n']=='<10'
    assert p2case['unanimous_other11_same_as_manual']['scorers'][0]['acceptance']==1.0
    assert p2case['remaining_after_unanimous_other11']['scorers'][0]['acceptance']==1.0
    assert p2case['all_epochs_semi_auto_match']['pooled']==1.0
    # E13: 10 valid votes equal auto qualifies as U; 2 invalid votes ignored.
    sem=np.array([[2]*10+[-1,-1],[2]*9+[1,-1,-1]],dtype=np.int8)
    assert unanimous_auto_mask({'vs':sem,'auto':np.array([2,2])}).tolist()==[True,False]
    p2=e2(a)
    for label in ('all_manual_disagree','S7','unanimous_other11_same_as_manual','remaining_after_unanimous_other11'):
        pooled=p2[label]['pooled']
        if pooled and pooled['acceptance'] is not None:
            assert abs(sum(pooled[key] for key in ('acceptance','retention','third_label'))-1)<1e-12
    p13=e13_descriptive(a)
    assert p13['non_U_n']>0 and p13['status']=='DIRECTOR_E13_IMPLEMENTED'
    p5=e5(a,r=30)
    assert p5['strata']['all']['n_valid_splits']==30
    p9=e9(a)
    assert len(p9['pairs'])==25
    dist=distance_to_auto_change(a)
    assert len(dist)==a['n']
    p12=e12(a,n_boot=100)
    assert p12['n_S7']==int(a['s7'].sum())
    p=np.full((a['n'],5),0.025)
    for i in range(a['n']):p[i,a['auto'][i] if i%2 else max(0,int(a['majority'][i]))]=.9
    p8=e8_m2(a,p,n_boot=100)
    assert p8['n_S7']==int(a['s7'].sum())
    assert np.max(np.abs(holm([.01,.05,.03,.2])-np.array([.04,.1,.09,.2])))<1e-10
    print('T11_HF1_SYNTHETIC_PASS=YES;TESTS=REPRODUCIBILITY,PSG_GAPS,E1,E2,E4,E5,E8,E9,E12,E13,HOLM;REAL_DATA_USED=NO')

if __name__=='__main__':
    main()
