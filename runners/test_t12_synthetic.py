#!/usr/bin/env python3
"""P10-T12 synthetic-only tests. Does not access real research arrays."""
from __future__ import annotations
import math
from pathlib import Path
import sys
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
from analysis_t12 import (robust_spread, exact_spearman_permutation,
                           scorer_resample_null,public_count)
from partA_t07 import _random_effects_fisher


def test_robust():
    a=robust_spread([0,1,2,3])
    assert abs(a['SD']-math.sqrt(5/3))<1e-14
    assert abs(a['IQR']-1.5)<1e-14
    assert abs(a['MAD']-1.)<1e-14
    assert public_count(9)=='<10' and public_count(10)==10
    print('T12_TEST_X3_IQR_MAD_SD_KNOWN=PASS')


def test_exact_p():
    x=list(range(12))
    r=exact_spearman_permutation(x,x[::-1])
    assert abs(r['rho']+1.)<1e-14
    assert r['permutations']==479001600
    assert r['tail_permutations']=='<10'
    assert abs(r['p_exact']-2/479001600)<1e-16
    tied=exact_spearman_permutation([0,0,1,1,2,2,3,3,4,4,5,5],x[::-1])
    assert 0<=tied['p_exact']<=1
    print('T12_TEST_X4_EXACT_SPEARMAN_TIES_AND_12_FACTORIAL=PASS')


def test_null_reproducibility():
    # Genuine no-assistance-effect synthetic experiment. Manual and semi are
    # independent samples from exactly the same five-class distribution.
    rng=np.random.default_rng(11)
    n=1200;p=[.18,.72,.10,0,0]
    vm=rng.choice(5,size=(n,12),p=p).astype('i1')
    vs=rng.choice(5,size=(n,12),p=p).astype('i1')
    au=np.zeros(n,dtype='i1')
    cm=np.stack([(vm==k).sum(1) for k in range(5)],axis=1)
    maj=cm.argmax(1);top=cm.max(1);tie=(cm==top[:,None]).sum(1)>1
    ar=np.arange(n)
    a={'vm':vm,'vs':vs,'auto':au,
       's7':(~tie)&(maj!=au)&(top>=7),
       's10':(~tie)&(maj!=au)&(top>=10),
       'df':(vs==au[:,None]).mean(1)-(vm==au[:,None]).mean(1),
       'dg':(vs==maj[:,None]).mean(1)-cm[ar,maj]/12}
    r1,d1=scorer_resample_null(a,n_rep=40,seed=42)
    r2,d2=scorer_resample_null(a,n_rep=40,seed=42)
    for k in ('S7','S10'):
        for f in ('delta_f','delta_g','n'):
            assert np.array_equal(d1[k][f],d2[k][f],equal_nan=True)
        # The observed attraction of an untreated test-retest session is
        # inside the support of the scorer-preserving null draws.
        vals=d1[k]['delta_f']
        observed=r1[k]['delta_f']['observed']
        assert np.nanmin(vals)<observed<np.nanmax(vals)
        assert r1[k]['delta_f']['p_sim_greater']>.05
        assert r1[k]['n_valid_replicates']>=38
    print('T12_TEST_X2_NO_TRUE_EFFECT_NULL_AND_SEED42=PASS')


def test_dl():
    psg=[{'rho':float(x),'n':int(n)} for x,n in zip([.05,.11,-.08,.16,.12],[898,726,1637,962,888])]
    r=_random_effects_fisher(psg)
    assert np.isfinite(r['rho_pooled']) and len(r['ci95'])==2
    assert r['ci95'][0]<r['rho_pooled']<r['ci95'][1]
    assert 0<=r['p_raw']<=1
    print('T12_TEST_X1_FROZEN_DL_FISHER_Z=PASS')


def main():
    test_robust();test_exact_p();test_null_reproducibility();test_dl()
    print('T12_SYNTHETIC_PASS=YES;REAL_DATA_USED=NO;TRAINING=NO;POSTHOC=YES')

if __name__=='__main__':main()
