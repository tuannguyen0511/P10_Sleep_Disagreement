"""P10-T08 CPU synthetic-only tests. Never access real HMC, PSG-IPA or T07 votes."""
from __future__ import annotations
import ast
from pathlib import Path
import sys
import tempfile
import numpy as np
import h5py
import torch
from scipy.signal import resample_poly

PRJ=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PRJ/'src'))
sys.path.insert(0,str(PRJ/'directives'))
from test_t01_synthetic import _edf_header
from model_cnn import TinyCNN1D
from model_cnn_v2 import TinyCNN1DV2
from extract_psgipa import _discover,extract_psgipa_epochs
from extract_hmc import preflight,extract_all,_extract_record,hmc_pairs
from train_t08 import split_hmc,HMCData,_infer


def _write_psg(path:Path,n:int,seed:int):
    rng=np.random.default_rng(seed)
    channels=['EEG F4-M1','EOG E1-M2','EMG chin+-chin-']
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('wb') as f:
        f.write(_edf_header(channels,n,30,[7680]*3))
        for _ in range(n):
            for ch in range(3):
                x=(rng.normal(size=7680)*3000+(ch+1)*100).clip(-24000,24000).astype('<i2')
                f.write(x.tobytes())


def _write_annot(path:Path,n:int):
    stages=('Sleep stage W','Sleep stage N1','Sleep stage N2','Sleep stage N3','Sleep stage R')
    tal=b'+0\x14\x14\x00'
    for i in range(n):
        tal+=f'+{30*i}\x1530\x14{stages[i%5]}\x14\x00'.encode('ascii')
    slots=max(512, (len(tal)+1)//2)
    slots=slots+1 if 2*slots<len(tal) else slots
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('wb') as f:
        f.write(_edf_header(['EDF Annotations'],1,n*30,[slots],annotation=True))
        f.write(tal.ljust(2*slots,b'\x00'))


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    a=TinyCNN1D(5).eval();b=TinyCNN1DV2(1).eval();c=TinyCNN1DV2(3).eval()
    assert sum(p.numel() for p in a.parameters())==84837
    assert sum(p.numel() for p in b.parameters())==84837
    assert sum(p.numel() for p in c.parameters())==88037
    b.load_state_dict(a.state_dict(),strict=True)
    x=torch.randn(3,1,3000)
    with torch.no_grad():
        assert torch.equal(a(x),b(x)) and c(torch.randn(3,3,3000)).shape==(3,5)
    z=c(torch.randn(4,3,3000))
    torch.nn.CrossEntropyLoss()(z,torch.arange(4)).backward()
    assert all(torch.isfinite(p.grad).all() for p in c.parameters() if p.grad is not None)
    print('SYNTHETIC_T08_1_FROZEN_MODEL_PARAM_COUNT_AND_FORWARD_MATCH=PASS',flush=True)
    fs=256;n=30*fs;t=np.arange(n)/fs
    y=resample_poly(np.sin(2*np.pi*10*t),25,64)
    assert len(y)==3000 and abs(np.fft.rfftfreq(len(y),1/100)[np.argmax(abs(np.fft.rfft(y))) ]-10)<1e-6
    print('SYNTHETIC_T08_2_256_TO_100_HZ_3000_SAMPLES_10_HZ=PASS',flush=True)
    for name in ('extract_hmc.py','model_cnn_v2.py','train_t08.py'):
        text=(PRJ/'src'/name).read_text('utf-8')
        tree=ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):
                assert all('partA_t07' not in alias.name for alias in node.names)
            if isinstance(node,ast.ImportFrom):
                assert 'partA_t07' not in (node.module or '')
        assert "'t07_votes.npz'" not in text and 'np.load(' not in text
    print('SYNTHETIC_T08_4_NO_T07_VOTES_NO_MODEL_ENTROPY=PASS',flush=True)
    with tempfile.TemporaryDirectory(prefix='p10_t08_synthetic_') as temp:
        root=Path(temp)
        hmc=root/'hmc'/'recordings'
        ipa=root/'ipa'/'Sleep_stages'
        for k in range(1,152):
            name=f'SN{k:03d}'
            _write_psg(hmc/f'{name}.edf',5,42+k)
            _write_annot(hmc/f'{name}_sleepscoring.edf',5)
        assert len(hmc_pairs(hmc.parent))==151
        for k in range(1,6):
            name=f'SN{k}_SleepStages'
            _write_psg(ipa/'PSG'/f'{name}.edf',5,200+k)
            for scorer in range(1,13):
                _write_annot(ipa/'Annotations'/'manual'/f'{name}_manual_scorer{scorer}.edf',5)
        frozen=root/'psg_ipa_data.h5'
        extract_psgipa_epochs(str(ipa),str(frozen))
        report=preflight(hmc.parent,ipa,root)
        assert report['hmc_psg_count']==151 and not report['hmc_grid_anomalies']
        assert report['overlap_header_patient_hash_matches']==0
        hmc_out=root/'hmc_raw3.h5';psg_out=root/'ipa_raw3.h5'
        result=extract_all(hmc.parent,ipa,frozen,hmc_out,psg_out)
        assert result['hmc']['groups']==151 and result['psgipa']['groups']==5
        with h5py.File(psg_out,'r') as p,h5py.File(frozen,'r') as f:
            for name in p['data']:
                assert np.array_equal(p['data'][name]['epochs'][:,0,:],f['data'][name]['epochs'][:])
                assert p['data'][name]['epochs'].shape==(5,3,3000)
        split_file=root/'split.json'
        split=split_hmc(hmc_out,split_file)
        assert sum(map(len,[split['train'],split['val'],split['test']]))==151
        assert not(set(split['train'])&set(split['val'])) and not(set(split['train'])&set(split['test']))
        assert not(set(split['val'])&set(split['test']))
        print('SYNTHETIC_T08_3_HMC_151_PATIENT_SPLIT_NO_OVERLAP=PASS',flush=True)
        ds=HMCData(hmc_out,split['val'],3)
        xx,yy=ds[0]
        assert xx.shape==(3,3000) and torch.isfinite(xx).all() and 0<=int(yy)<=4
        hmc_bytes=hmc_out.stat().st_size;ipa_bytes=psg_out.stat().st_size
        reused=extract_all(hmc.parent,ipa,frozen,hmc_out,psg_out)
        assert reused['hmc']['reused'] and reused['psgipa']['reused']
        assert (hmc_out.stat().st_size,psg_out.stat().st_size)==(hmc_bytes,ipa_bytes)
        print('SYNTHETIC_T08_INTEGRATION_HMC151_PSG5_F4_INTEGRITY_IMMUTABLE_REUSE=PASS',flush=True)
    print('SYNTHETIC_T08_ALL_REQUIRED_FOUR_AND_INTEGRATION=PASS',flush=True)

if __name__=='__main__':
    main()
