"""Synthetic-only regression tests for Director-approved dual-channel P10-T11 B2.

No EDF data, actual YASA installation, network, or patient signals are required.
"""
from __future__ import annotations
import math
from pathlib import Path
import sys
import types
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'directives'))

from analysis_t11_b2_dual import (resolve_channels_director, validate_montages,
                                  infer_dual_montage, per_psg_kappas,
                                  summarize_s4_sign, dual_analysis)
from analysis_t11_b2 import map_yasa_probabilities
from test_t11_b1_synthetic import build_mock
from partB_t09 import baseline_features, _logistic_unpenalized


def sample_labels(psg_number):
    return (['EEG F4-M1', 'EEG Cz-M1', 'EEG O2-M1'] if psg_number == 1 else
            ['EEG F4-M1', 'EEG C4-M1', 'EEG O2-M1']) + [
            'EMG chin', 'EOG E1-M2', 'ECG']


def test_exact_director_montages():
    for i in range(1,6):
        lab=sample_labels(i)
        main=resolve_channels_director(lab,'main',i)
        f4=resolve_channels_director(lab,'F4',i)
        assert main['eeg_montage']==('Cz-M1' if i==1 else 'C4-M1')
        assert f4['eeg_montage']=='F4-M1'
        assert main['eog']==f4['eog']=='EOG E1-M2'
        assert main['emg']==f4['emg']=='EMG chin'
    for bad in ('C4-M1','C3-M2'):
        try:
            resolve_channels_director(['EEG F4-M1','EEG '+bad,'EOG E1-M2','EMG chin'],'main',1)
        except ValueError: pass
        else: raise AssertionError('PSG1_ALLOWED_UNAPPROVED_MONTAGE')
    for bad in (['EEG F4-M1','EOG E1-M2','EMG chin'],
                ['EEG Cz-M1','EEG Cz-M1','EOG E1-M2','EMG chin']):
        try:resolve_channels_director(bad,'main',1)
        except ValueError:pass
        else:raise AssertionError('MISSING_OR_DUPLICATE_CHANNEL_ACCEPTED')
    print('B2D_TEST_DIRECTOR_MONTAGE_MAIN_AND_F4=PASS')


def test_headers_only(a):
    names=list(a['names'])
    paths={name:Path(f'/fake/psg_{i+1}.edf') for i,name in enumerate(names)}
    totals={name:200 for name in names}
    def reader(path):
        i=int(path.stem.split('_')[-1]); labels=sample_labels(i)
        return {'labels':labels,'n_records':200,'record_sec':30.0,
                'samples_per_record':[7680]*len(labels),
                'units':['uV']*len(labels)}
    rows=validate_montages(paths,names,totals,reader)
    assert len(rows)==5
    assert rows[0]['main']['channels']['eeg_montage']=='Cz-M1'
    assert all(r['F4']['channels']['eeg_montage']=='F4-M1' for r in rows)
    print('B2D_TEST_HEADER_AUDIT_TWO_VARIANTS=PASS')
    return paths


def test_inference_metadata_none(a,paths):
    seen=[]
    name_to_num={name:i+1 for i,name in enumerate(a['names'])}

    class FakeRaw:
        def __init__(self,number,channels=None):
            self.number=number
            self.ch_names=list(channels) if channels else sample_labels(number)
            self.first_samp=0
            self.info={'sfreq':256.0}
            self.n_times=200*30*256
        def copy(self):return FakeRaw(self.number,self.ch_names)
        def pick(self,channels):
            if not all(c in self.ch_names for c in channels):
                raise AssertionError('FAKE_MNE_SELECTED_MISSING_CHANNEL')
            self.ch_names=list(channels)
            return self
        def load_data(self,verbose='ERROR'):return self
        def set_channel_types(self,kind,verbose='ERROR'):
            assert kind[self.ch_names[0]]=='eeg'
            assert kind[self.ch_names[1]]=='eog'
            assert kind[self.ch_names[2]]=='emg'
        def close(self):pass

    class FakeHyp:
        def __init__(self,p):
            self.proba=pd.DataFrame(p,columns=['WAKE','N1','N2','N3','REM'])[
                ['REM','N2','WAKE','N1','N3']]

    class FakeStage:
        def __init__(self,raw,eeg_name,*,eog_name,emg_name,metadata=None):
            assert metadata is None and eog_name=='EOG E1-M2' and emg_name=='EMG chin'
            assert raw.ch_names==[eeg_name,eog_name,emg_name]
            seen.append((raw.number,eeg_name,metadata))
            self.raw=raw
            self.eeg_name=eeg_name
        def predict(self):
            shift=(1 if 'F4' in self.eeg_name else 2)
            n=200
            high=0.64+0.24*(np.sin(np.arange(n)*0.31 + shift*self.raw.number)**2)
            p=np.repeat(((1-high)/4)[:,None],5,axis=1)
            p[np.arange(n),(np.arange(n)+shift+self.raw.number)%5]=high
            return FakeHyp(p)

    old_mne=sys.modules.get('mne');old_yasa=sys.modules.get('yasa')
    fake_mne=types.SimpleNamespace(io=types.SimpleNamespace(read_raw_edf=lambda path,**kw:
                   FakeRaw(int(Path(path).stem.rsplit('_',1)[1]))))
    fake_yasa=types.SimpleNamespace(__version__='0.8.1',SleepStaging=FakeStage)
    try:
        sys.modules['mne']=fake_mne;sys.modules['yasa']=fake_yasa
        probs,rows=infer_dual_montage(paths,a)
    finally:
        if old_mne is None:sys.modules.pop('mne',None)
        else:sys.modules['mne']=old_mne
        if old_yasa is None:sys.modules.pop('yasa',None)
        else:sys.modules['yasa']=old_yasa
    assert len(seen)==10 and len(rows)==5
    assert seen[0]==(1,'EEG Cz-M1',None)
    assert seen[1]==(1,'EEG F4-M1',None)
    assert seen[2]==(2,'EEG C4-M1',None)
    assert seen[3]==(2,'EEG F4-M1',None)
    assert all(v[2] is None for v in seen)
    assert probs['main'].shape==probs['F4'].shape==(1000,5)
    assert all(np.max(np.abs(p.sum(1)-1))<1e-9 for p in probs.values())
    assert not np.array_equal(probs['main'],probs['F4'])
    assert all(r['modes']['main']['age_passed'] is False for r in rows)
    print('B2D_TEST_TWO_YASA_RUNS_NO_METADATA_NO_REREFERENCE=PASS')
    return probs


def build_source(a,rng):
    source={'n':a['n'],'psg_names':a['names'],
            'v':{'psg_id':a['ids'],'V_man':a['vm'],'a':a['auto']},
            'majority':a['majority'],'tie':a['tie'],'s7':a['s7'],
            'hman':a['hman'],'deltaH':a['hman']-a['hsemi'],
            'timelines':a['timelines'],'transition':np.zeros(a['n'],np.int8),
            'ambiguous':(a['top']/a['nm']<.75).astype(np.int8)}
    ps={}
    for key in ('M1','M2'):
        z=rng.uniform(.01,1.0,size=(a['n'],5));ps[key]=z/z.sum(1,keepdims=True)
    source['probs']=ps
    y=source['ambiguous']
    base=baseline_features(source['majority'],source['transition'])
    baseline=np.empty(len(y),float)
    for name in a['names']:
        test=np.flatnonzero(a['ids']==name)
        train=np.flatnonzero(a['ids']!=name)
        model=_logistic_unpenalized();model.fit(base[train],y[train])
        baseline[test]=model.predict_proba(base[test])[:,1]
    return source,{'HB1':{'baseline_auroc':float(roc_auc_score(y,baseline))}},baseline


def test_frozen_statistical_functions(a,probs,rng):
    source,t09,baseline=build_source(a,rng)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',category=Warning)
        result=dual_analysis(source,a,probs,t09,baseline,n_boot=8)
    assert set(result['variants'])=={'main','F4'}
    for mode in ('main','F4'):
        this=result['variants'][mode]
        assert this['E3b']['mean_kappa_LOO_12'] is not None
        assert len(this['E3b']['per_psg_kappa'])==5
        assert this['E3b']['PSG_1_kappa']['psg']=='PSG_1'
        assert set(this['E7'])=={'M1','M2','M3'}
        assert len(this['E7']['M3']['quintiles']['cells'])==25
        assert this['E8_M3']['n_S7']==int(a['s7'].sum())
        assert this['E3b']['YASA_metadata'] is None
        assert this['E3b']['competence'] in ('inside','below','above')
    assert result['S4_montage_comparison']['primary_selected_in_advance']=='main'
    assert result['S4_montage_comparison']['status'] in ('SAME_SIGN','OPPOSITE_SIGN',
                 'ZERO_EFFECT_SIGN_UNDETERMINED','INDETERMINATE')
    assert summarize_s4_sign({'S4':{'pooled':{'rho_pooled':.1}}},
                             {'S4':{'pooled':{'rho_pooled':-.02}}})['status']=='OPPOSITE_SIGN'
    assert summarize_s4_sign({'S4':{'pooled':{'rho_pooled':-.1}}},
                             {'S4':{'pooled':{'rho_pooled':-.02}}})['status']=='SAME_SIGN'
    print('B2D_TEST_E3B_E7_E8_BOTH_MODES_AND_PSG1_KAPPA=PASS')
    print('B2D_TEST_S4_SIGN_RULE_NO_SELECTION_BY_RESULT=PASS')


def main():
    test_exact_director_montages()
    a,_,rng=build_mock()
    paths=test_headers_only(a)
    p=test_inference_metadata_none(a,paths)
    test_frozen_statistical_functions(a,p,rng)
    print('T11_B2_DUAL_SYNTHETIC_PASS=YES;REAL_DATA_USED=NO;NO_YASA_WEIGHTS_FITTED=YES')


if __name__=='__main__':main()
