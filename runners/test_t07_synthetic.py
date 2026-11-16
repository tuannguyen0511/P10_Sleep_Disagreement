"""P10-T07 synthetic-only tests; never read real PSG or models."""
from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import sys
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
sys.path.insert(0, str(PROJECT / 'directives'))
from test_t01_synthetic import _edf_header
import partA_t07 as t


def synthetic_recs(n_per_psg: int = 60, anchoring: bool = True) -> list[dict]:
    rows = []
    for p in range(1, 6):
        manual = np.zeros((n_per_psg, 12), dtype=np.int8)
        semi = np.zeros((n_per_psg, 12), dtype=np.int8)
        auto = np.zeros(n_per_psg, dtype=np.int8)
        for i in range(n_per_psg):
            base = int((i + p) % 5)
            other = (base + 1) % 5
            group = i % 3
            if group == 0:  # low entropy, auto equals all human votes
                man = [base] * 12
                aut = base
                sem = man
            elif group == 1:  # medium entropy, manual majority still agrees with auto
                man = [base] * 10 + [other] * 2
                aut = base
                sem = man
            else:  # high entropy, human majority differs from auto
                man = [base] * 7 + [other] * 5
                aut = other
                sem = [other] * 10 + [base] * 2 if anchoring else man
            manual[i] = np.asarray(man,dtype='i1')
            semi[i] = np.asarray(sem,dtype='i1')
            auto[i] = aut
        rows.append({'name':f'SN{p}_SleepStages','V_man':manual,'V_semi':semi,
                     'a':auto,'epoch_idx':np.arange(n_per_psg,dtype='i4')})
    return rows


def _check_entropy_and_ties():
    c = np.array([[12,0,0,0,0],[6,6,0,0,0]],dtype='i2')
    h = t.entropy_from_counts(c)
    assert np.allclose(h,[0.,1.],atol=1e-12)
    v = np.array([[0]*6+[1]*6,[2]*12],dtype='i1')
    maj,tied,_ = t._majority(v.T)
    assert maj[0]==-1 and bool(tied[0]) and maj[1]==2
    print('SYNTHETIC_T07_1_ENTROPY_0_1=PASS')
    print('SYNTHETIC_T07_2_TIED_MAJORITY_UNDEFINED=PASS')


def _check_anchoring_and_bootstrap():
    for anchor in (True,False):
        a=t._compute_arrays(synthetic_recs(60,anchor))
        idx=np.flatnonzero(a['included'])
        vals=t._stats_subset(a,idx)
        if anchor:
            assert vals['HA2']>0.1 and vals['HA3']>0.1,(vals['HA2'],vals['HA3'])
            assert vals['S2_delta_g_S7']<0
        else:
            assert vals['HA2']==0 and vals['HA3']==0
            boot=t._bootstrap(a,100,10,seed=42)
            assert boot['HA2']['ci']==[0.,0.] and boot['HA3']['ci']==[0.,0.]
            assert boot['HA2']['p_raw']==1.0
    print('SYNTHETIC_T07_3_ANCHORING_POSITIVE_AND_NULL_CI_ZERO=PASS')
    a=t._compute_arrays(synthetic_recs())
    a['dh'][:]=0.25
    r=t._bootstrap(a,100,10,42)
    assert r['HA1']['ci']==[.25,.25]
    print('SYNTHETIC_T07_5_TWO_STAGE_CONSTANT_CI_POINT=PASS')


def _check_exact_wilcoxon():
    d=np.arange(1,13,dtype=float)
    x=t._exact_signed_rank(d)
    assert abs(x['p_raw_two_sided']-2./4096.)<1e-12,x
    assert x['hodges_lehmann_ci95'][0]<=x['hodges_lehmann']<=x['hodges_lehmann_ci95'][1]
    print('SYNTHETIC_T07_4_EXACT_WILCOXON_P_2_OVER_4096=PASS')


def make_fake_edfs(root: Path, n: int = 30) -> Path:
    base=root/'Sleep_stages'
    for rel in ('PSG','Annotations/manual','Annotations/semiauto','Annotations/auto'):
        (base/rel).mkdir(parents=True)
    synthetic=synthetic_recs(n,True)
    stage=['Sleep stage W','Sleep stage N1','Sleep stage N2',
           'Sleep stage N3','Sleep stage R']
    for rec in synthetic:
        psg=base/'PSG'/f'{rec["name"]}.edf'
        with psg.open('wb') as f:
            f.write(_edf_header(['EEG F4-M1'],n,30,[7680]))
            f.write(b'\x00\x00'*(n*7680))
        def write_ann(file: Path, arr: np.ndarray):
            tal=b'+0\x14\x14\x00'
            for i,label in enumerate(arr):
                tal+=(f'+{i*30}\x1530\x14{stage[int(label)]}\x14\x00').encode('ascii')
            needed=max(1024,(len(tal)+1)//2)
            tal+=b'\x00'*(needed*2-len(tal))
            with file.open('wb') as f:
                f.write(_edf_header(['EDF Annotations'],1,n*30,[needed],annotation=True))
                f.write(tal)
        for k in range(1,13):
            for src,key in [('manual','V_man'),('semiauto','V_semi')]:
                write_ann(base/'Annotations'/src/f'{rec["name"]}_{src}_scorer{k}.edf',
                          rec[key][:,k-1])
        write_ann(base/'Annotations/auto'/f'{rec["name"]}_auto.edf',rec['a'])
    return base


def _check_end_to_end_fake_edf():
    with TemporaryDirectory(prefix='p10_t07_synthetic_') as temp:
        root=Path(temp)
        directory=make_fake_edfs(root)
        (root/'synthetic_t06.json').write_text(json.dumps({'D':{'human_loo_min':0.7,'human_loo_max':0.9}}),encoding='utf8')
        with patch.object(t,'_check_frozen',return_value={
            'g4':'PASS', 't06_audit_sha256':'synthetic-only',
            'file_counts':{'manual':60,'semiauto':60,'auto':5},'grid_errors':0}):
            pre=t.preflight_t07(directory,root/'synthetic_t06.json')
            assert pre['n_psg']==5 and pre['included_epochs']==150
            assert not pre['stage_agreement_computed']
            result=t.run_partA(directory,root/'synthetic_t06.json',root/'cache',n_boot=100)
            assert result['HA2']['estimate']>0 and result['HA3']['estimate']>0
            assert result['HA4']['mode']=='PAIRED' and len(result['HA4']['d_values'])==12
            with np.load(root/'cache'/'t07_votes.npz') as z:
                assert z['V_man'].shape==(150,12)
                assert z['V_semi'].shape==(150,12)
                assert z['a'].shape==(150,)
            try:
                t.run_partA(directory,root/'synthetic_t06.json',root/'cache',n_boot=100)
            except FileExistsError:
                pass
            else:
                raise AssertionError('T07_OUTPUT_OVERWRITE_NOT_BLOCKED')
    print('SYNTHETIC_T07_EDFPLUS_5PSG_125ANNOTATION_FULL_PIPELINE=PASS')
    print('SYNTHETIC_T07_NO_OVERWRITE=PASS')


def main():
    assert t.PREREG_LOCK is False and t.T06_PREREG_LOCK is True
    _check_entropy_and_ties()
    _check_anchoring_and_bootstrap()
    _check_exact_wilcoxon()
    _check_end_to_end_fake_edf()
    print('SYNTHETIC_T07_ALL_FIVE_REQUIRED=PASS')
    print('SYNTHETIC_T07_REAL_EDF_READ=NO;MODEL_READ=NO;ANALYSIS_REAL_DATA=NO')

if __name__=='__main__':
    try:main()
    except Exception as exc:
        print(f'SYNTHETIC_T07_FAILED={type(exc).__name__}:{exc}',flush=True)
        raise
