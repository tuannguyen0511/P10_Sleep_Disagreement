"""Three Director-required synthetic tests for T10b, no real EDF or NPZ."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import tempfile
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from recover_t10b import (_one_s1_component,s1_components,hb1_recovery,
                          _load_npz,add_recovery_to_registry,header_integrity)
from partB_t09 import baseline_features,_logistic_unpenalized
from extract_hmc import _raw_patient_hash, _header_signature


def test_1():
    n=50
    tert=np.tile(np.arange(3),17)[:n]
    df=np.linspace(-0.4,0.4,n)
    agree=np.tile([True,False],25)
    a={'df':df,'tert':tert,'agree':agree,'disagree':~agree}
    for group in ('auto_agrees_manual_majority','auto_disagrees_manual_majority'):
        low=_one_s1_component(a,np.arange(n),group,0)
        high=_one_s1_component(a,np.arange(n),group,2)
        z=df[(agree if group.startswith('auto_agrees') else ~agree)]
        # Direct masked contrast equals high-component minus low-component.
        mask=(agree if group.startswith('auto_agrees') else ~agree)
        direct=df[mask&(tert==2)].mean()-df[mask&(tert==0)].mean()
        assert np.isclose(high-low,direct,atol=1e-14)
    print('SYNTHETIC_T10B_1_S1_COMPONENT_DIFFERENCE=PASS')


def test_2():
    rng=np.random.default_rng(42)
    y=np.tile([0,1,1,0,0,1],20).astype(int)
    group=np.repeat(np.arange(5),24)
    m=np.tile([0,1,2,3,4,0],20);trans=np.tile([0,0,1,0,1,1],20)
    base=baseline_features(m,trans)
    entropy=rng.uniform(size=len(y))
    def once():
        result=np.empty(len(y),float)
        for k in range(5):
            test=np.flatnonzero(group==k);train=np.flatnonzero(group!=k)
            assert not np.intersect1d(test,train).size
            model=_logistic_unpenalized()
            x=np.column_stack([base,entropy]);model.fit(x[train],y[train]);result[test]=model.predict_proba(x[test])[:,1]
        return result
    a,b=once(),once()
    assert np.array_equal(a,b)
    assert roc_auc_score(y,a)==roc_auc_score(y,b)
    print('SYNTHETIC_T10B_2_DETERMINISTIC_LOPO=PASS')


def test_3():
    # EDF patient field and (records, seconds, signals) signature hashes.
    with tempfile.TemporaryDirectory(prefix='t10b_hash_') as td:
        p=Path(td)/'SN001.edf'
        header=bytearray(b' '*256)
        header[8:8+len(b'patient_42')]=b'patient_42'
        p.write_bytes(header)
        q=Path(td)/'SN002.edf';q.write_bytes(header)
        assert _raw_patient_hash(p)==_raw_patient_hash(q)
        hdr={'n_records':25,'record_sec':30.0,'labels':['A','B','C']}
        assert _header_signature(hdr)==_header_signature(dict(hdr))
        other=dict(hdr,n_records=26)
        assert _header_signature(hdr)!=_header_signature(other)
    print('SYNTHETIC_T10B_3_HEADER_HASH_MATCH=PASS')


if __name__=='__main__':
    test_1();test_2();test_3()
    print('SYNTHETIC_T10B_ALL_3=PASS;REAL_EDF_READ=NO;OUTPUTS_WRITTEN=NO')
