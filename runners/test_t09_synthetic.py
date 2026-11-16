"""P10-T09: five preregistered synthetic tests + integration regressions."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.special import softmax

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'))
from partB_t09 import (
    partial_spearman, fisher_results, _random_effects_fisher, holm_adjust,
    fit_temperature, fit_lopo_calibration, apply_calibration, two_stage_indices,
    _fast_ece, baseline_features, lopo_auc, load_aligned, run_partB,
)
from compute_calibration import compute_soft_ece


def fake_a(n:int=80)->dict:
    rng=np.random.default_rng(4209)
    ids=np.repeat(np.array([f'SN{k}_SleepStages' for k in range(1,6)],dtype='U32'),n)
    t=np.tile(np.arange(n),5).astype('i4')
    k=len(ids)
    labels=rng.integers(0,5,size=k,dtype='i1')
    amb=np.tile(np.array([0,1,0,0,1,0,1,0],dtype='i1'),(k+7)//8)[:k]
    ent=amb.astype(float)+rng.normal(0,.3,size=k)
    hman=rng.uniform(.1,1.5,k)
    q=np.eye(5)[labels]*.7+.3/5
    logits=rng.normal(0,1,(k,5))
    prob=softmax(logits,axis=1)
    r={'v':{'psg_id':ids,'epoch_idx':t,'a':labels},'n':k,
       'psg_names':sorted(set(ids)),'majority':labels,
       'ambiguous':amb,'transition':rng.integers(0,2,k,dtype='i1'),
       'hman':hman,'hsemi':hman*.6,'deltaH':hman*.4,'q':q,
       's7':(np.arange(k)%8==0),
       'probs':{'M0':prob,'M1':prob,'M2':prob},
       'logits':{'M1':logits,'M2':logits},
       'timelines':[np.flatnonzero(ids==f'SN{i}_SleepStages') for i in range(1,6)]}
    return r, ent


def test_partial_spearman():
    rng=np.random.default_rng(702)
    n=10000
    z=rng.normal(size=n)
    x=z+rng.normal(scale=.5,size=n)
    y=z+rng.normal(scale=.5,size=n)
    original=float(__import__('scipy').stats.spearmanr(x,y).statistic)
    conditional=partial_spearman(x,y,z)
    assert original>.7 and abs(conditional)<.06,(original,conditional)
    print('SYNTHETIC_T09_1_PARTIAL_SPEARMAN_REMOVES_CONFOUNDING=PASS',flush=True)


def test_fisher():
    per=[{'rho':.3,'n':1000} for _ in range(5)]
    res=_random_effects_fisher(per)
    assert abs(res['rho_pooled']-.3)<1e-12 and res['tau2']==0,res
    print('SYNTHETIC_T09_2_FISHER_DL_COMMON_RHO=PASS',flush=True)


def test_lopo():
    a,entropy=fake_a()
    h=lopo_auc(a,{'M1':entropy,'M2':entropy},n_boot=12)
    assert len(h['folds'])==5
    for fold in h['folds']:
        assert fold['heldout'] not in fold['train_psg'] and not fold['leakage']
    assert all(np.isfinite(h['models'][m]['delta_auroc']) for m in ('M1','M2'))
    # Preserving 30-sec original timeline when exclusions create holes.
    rng=np.random.default_rng(4)
    groups=[np.array([0,-1,2,3,4]) for _ in range(5)]
    sampled=two_stage_indices(groups,rng,block=2)
    assert -1 not in sampled and np.all(np.isin(sampled,[0,2,3,4]))
    print('SYNTHETIC_T09_3_LOPO_NO_TRAIN_TEST_PSG_OVERLAP=PASS',flush=True)


def test_temperature():
    rng=np.random.default_rng(904)
    x=rng.normal(size=(100000,5))*1.8
    p=softmax(x/2,axis=1)
    y=(rng.random(len(x))[:,None]>np.cumsum(p,axis=1)).sum(axis=1)
    fit=fit_temperature(x,y)
    assert 1.9<=fit['T']<=2.1,fit
    # Analytic L-BFGS-B multi-class soft-label calibrator should improve soft NLL.
    q=softmax(x[:700]/1.6+np.array([0,.4,-.2,.1,-.1]),axis=1)
    cal=fit_lopo_calibration(x[:700],q)
    from audit_t06 import proper_scores
    before=proper_scores(softmax(x[:700],axis=1),q)['soft_nll']
    after=proper_scores(apply_calibration(x[:700],cal['T'],cal['b']),q)['soft_nll']
    assert cal['num_free_parameters']==5 and abs(cal['b'][0])<1e-12 and after<before
    print('SYNTHETIC_T09_4_TEMPERATURE_AND_LBFGS_CALIBRATION=PASS',flush=True)


def test_holm():
    h=holm_adjust([.01,.02,.03,.04])
    assert np.allclose(h,[.04,.06,.06,.06]),h
    print('SYNTHETIC_T09_5_HOLM_REFERENCE=PASS',flush=True)


def test_ece():
    a,entropy=fake_a()
    q=a['q'];p=a['probs']['M2']
    ix=np.arange(a['n']);ix=np.r_[ix,ix[::3],ix[::2]]
    assert abs(_fast_ece(p,q,ix)-compute_soft_ece(p[ix],q[ix]))<1e-12
    # Rank adjustment and forest-like 5 individual effect sizes.
    out=fisher_results(a,a['deltaH'],entropy)
    assert len(out['per_psg'])==5 and 'I2_percent' in out['pooled']
    print('SYNTHETIC_T09_EXTRA_FROZEN_SOFT_ECE_AND_FIVE_PSG=PASS',flush=True)


def main():
    test_partial_spearman()
    test_fisher()
    test_lopo()
    test_temperature()
    test_holm()
    test_ece()
    print('SYNTHETIC_T09_REQUIRED_5_OF_5=PASS;NO_REAL_EDF_READ=YES;NO_NETWORK_TRAINING=YES',flush=True)

if __name__=='__main__':
    main()
