#!/usr/bin/env python3
"""P10-T15 synthetic gate: two isolated statistical GLMM fits.

12 scorers x 5 recordings x 100 epochs. No PSG files, no writes to disk.
Separate processes prevent numerical state leaking between the two fits.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from analysis_t15 import simulate,fit_lmm,glm_fit


def child(effect):
    sample=simulate(seed=42,effect=effect,slope_sd=0.5,epochs_each=100)
    result=glm_fit(sample,'vb')
    print(json.dumps(result,sort_keys=True,allow_nan=False),flush=True)


def isolated_both():
    """Run independent known/null GLMM fits in parallel OS processes."""
    env=os.environ.copy()
    env.update({'PYTHONHASHSEED':'0','PYTHONDONTWRITEBYTECODE':'1',
                'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
    children={}
    try:
        for name,flag in (('known','--glmm-known'),('null','--glmm-null')):
            children[name]=subprocess.Popen(
                [sys.executable,'-B','-I',str(Path(__file__).resolve()),flag],
                stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env)
        result={}
        for name,p in children.items():
            stdout,stderr=p.communicate(timeout=180)
            if p.returncode!=0:
                raise RuntimeError('T15_SYNTHETIC_CHILD_FAILED='+name+':'+stderr[-300:])
            result[name]=json.loads(stdout.strip().splitlines()[-1])
        return result['known'],result['null']
    finally:
        for p in children.values():
            if p.poll() is None:
                p.kill();p.communicate()


def tests():
    # Launch both GLMM children before the parent initializes MixedLM BLAS.
    glmm,gn=isolated_both()
    s=simulate(seed=42,effect=1.0,slope_sd=0.5,epochs_each=100)
    null=simulate(seed=42,effect=0.0,slope_sd=0.5,epochs_each=100)
    assert s['n_epochs']==null['n_epochs']==500 and s['n_rows']==null['n_rows']==12000
    lmm=fit_lmm(s)
    ln=fit_lmm(null)
    assert glmm['status']=='PASS' and abs(glmm['estimate']-1.0)<=0.25,glmm
    assert lmm['status']=='PASS' and abs(lmm['estimate']-s['true_probability_effect'])<=.03,(lmm,s['true_probability_effect'])
    print(f'T15_SYNTHETIC_KNOWN_EFFECT=PASS;BETA={glmm["estimate"]:.6f};'
          f'LMM={lmm["estimate"]:.6f};TRUE_AME={s["true_probability_effect"]:.6f}',flush=True)
    assert gn['status']=='PASS' and gn['CI95'][0]<=0<=gn['CI95'][1],gn
    assert ln['status']=='PASS' and ln['CI95'][0]<=0<=ln['CI95'][1],ln
    print(f'T15_SYNTHETIC_NULL_COVERAGE=PASS;GLMM_CI={gn["CI95"]};LMM_CI={ln["CI95"]}',flush=True)
    print('T15_G3_SYNTHETIC=PASS;SCORERS=12;RECORDINGS=5;EPOCHS_PER_RECORDING=100;TRAINING=NO',flush=True)
    return True

if __name__=='__main__':
    if sys.argv[1:]==['--glmm-known']:
        child(1.0)
    elif sys.argv[1:]==['--glmm-null']:
        child(0.0)
    elif len(sys.argv)==1:
        tests()
    else:
        raise SystemExit('T15_SYNTHETIC_BAD_ARGS')
