"""Synthetic T11 B2 tests. Does not import YASA/MNE or read real PSG."""
from __future__ import annotations
from pathlib import Path
import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'directives'))
from test_t11_b1_synthetic import build_mock
from analysis_t11_b2 import (resolve_channels,map_yasa_probabilities,e3b_summary,
                             e7_sensitivity,e8_m3)
from partB_t09 import baseline_features,_logistic_unpenalized


def channels_and_api():
    labels=['EEG F4-M1','EEG C4-M1','EEG C3-M2','EOG E1-M2','EMG Chin1-Chin2']
    got=resolve_channels(labels)
    assert got['eeg']=='EEG C4-M1' and got['eeg_montage']=='C4-M1'
    assert resolve_channels(['C3-M2','E1-M2','Chin EMG'])['eeg_montage']=='C3-M2'
    try:resolve_channels(['F4-M1','E1-M2','EMG Chin'])
    except ValueError:pass
    else:raise AssertionError('B2_MISSING_EEG_NOT_REJECTED')
    class FakeHypno:
        def __init__(self, df):self.proba=df
    rng=np.random.default_rng(91)
    p=rng.dirichlet(np.ones(5),size=10)
    df=pd.DataFrame(p,columns=['WAKE','N1','N2','N3','REM'])
    ordered=df[['REM','N2','WAKE','N1','N3']]
    got=map_yasa_probabilities(FakeHypno(ordered),10)
    assert np.max(np.abs(got-p))<1e-14
    try:map_yasa_probabilities(FakeHypno(df.iloc[:9]),10)
    except ValueError:pass
    else:raise AssertionError('B2_MISSING_YASA_EPOCH_NOT_REJECTED')
    print('B2_TEST_CHANNEL_PRIORITIES_AND_0_8_HYPNOGRAM_API=PASS')


def full_statistics():
    a,_,rng=build_mock()
    n=a['n'];ids=a['ids']
    source={'n':n,'psg_names':a['names'],'v':{'psg_id':ids,'V_man':a['vm'],'a':a['auto']},
            'majority':a['majority'],'tie':a['tie'],'s7':a['s7'],
            'hman':a['hman'],'deltaH':a['hman']-a['hsemi'],
            'timelines':a['timelines'],'transition':np.zeros(n,np.int8),
            'ambiguous':(a['top']/a['nm']<.75).astype(np.int8)}
    srcprobs={}
    for model,sharpness in [('M1',1.5),('M2',2.0),('M3',2.5)]:
        logit=rng.standard_normal((n,5))/sharpness
        logit[np.arange(n),a['auto']]+=1.2
        exp=np.exp(logit-logit.max(1,keepdims=True));srcprobs[model]=exp/exp.sum(1,keepdims=True)
    base=baseline_features(source['majority'],source['transition'])
    y=source['ambiguous']
    base_out=np.empty(n,float)
    for name in source['psg_names']:
        hold=np.flatnonzero(ids==name);train=np.flatnonzero(ids!=name)
        model=_logistic_unpenalized();model.fit(base[train],y[train])
        base_out[hold]=model.predict_proba(base[hold])[:,1]
    frozen={'HB1':{'baseline_auroc':float(roc_auc_score(y,base_out))}}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=Warning)
        e3=e3b_summary(source,srcprobs['M3'],frozen,base_out,n_boot=8)
        e7=e7_sensitivity(source,srcprobs)
        e8=e8_m3(a,srcprobs['M3'],n_boot=8)
    assert e3['n_analytic_epochs']==1000
    assert e3['HB1']['folds'] and len(e3['HB1']['folds'])==5
    assert e3['HB4']['n_S7']==int(a['s7'].sum())
    assert len(e3['kappa_LOO_per_scorer'])==12
    assert set(e7)=={'M1','M2','M3'}
    assert all(len(e7[m]['quintiles']['cells'])==25 for m in e7)
    assert e8['n_S7']==int(a['s7'].sum())
    assert sum(x['n'] for x in e8['groups'].values())==e8['n_S7']
    print('B2_TEST_E3B_HB1_HB3_S4_HB4=PASS')
    print('B2_TEST_E7_THREE_MODELS_THREE_SENSITIVITIES=PASS')
    print('B2_TEST_E8_M3_PARTITION_AND_BOOTSTRAP=PASS')


if __name__=='__main__':
    channels_and_api()
    full_statistics()
    print('T11_B2_SYNTHETIC_PASS=YES;REAL_DATA_USED=NO;TRAINING=NO')
