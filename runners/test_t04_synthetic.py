"""P10-T04 synthetic-only regression tests; never read patient PSG or production caches.

Tests 5 fake 256-Hz PSG, 60 fake manual EDF+ annotation files,
100-Hz resampling, vote fractions, true class-average soft ECE,
model inference, H1/H2/H3 statistics and immutable output behavior.
"""
from __future__ import annotations
import json
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'))
sys.path.insert(0,str(PROJECT/'directives'))
from test_t01_synthetic import _edf_header
from model_cnn import TinyCNN1D
from train_soft_cnn import label_smooth_ce
from extract_psgipa import preflight_psgipa,extract_psgipa_epochs,_manual_stage_events
from compute_calibration import compute_hard_ece,compute_soft_ece,compute_model_entropy
from eval_hypotheses import get_model_probs,evaluate_h1_h2_h3


def fake_psgipa(root:Path)->Path:
    base=root/'Sleep_stages'
    (base/'PSG').mkdir(parents=True)
    manual=base/'Annotations'/'manual'
    manual.mkdir(parents=True)
    rng=np.random.default_rng(42)
    stages=['Sleep stage W','Sleep stage N1','Sleep stage N2','Sleep stage N3','Sleep stage R']
    for i in range(1,6):
        name=f'SN{i}_SleepStages'
        psg=base/'PSG'/f'{name}.edf'
        with psg.open('wb') as f:
            f.write(_edf_header(['EEG F4-M1'],10,30,[7680]))
            # 10 records * 30 s @256 Hz
            arr=(rng.normal(size=76800)*3500).clip(-25000,25000).astype('<i2')
            f.write(arr.tobytes())
        for r in range(1,13):
            # Eleven scorers use mostly same stages; 12th disagrees on N1
            text=b'+0\x14\x14\x00+0\x14Lights off\x14\x00'
            for j in range(10):
                stage=stages[(j+i)%5]
                if r==12 and j%3==1:
                    stage=stages[(j+i+1)%5]
                if r==11 and j==9:
                    stage='Sleep stage ?'
                text+=(f'+{j*30}\x1530\x14{stage}\x14\x00').encode('ascii')
            assert len(text)<2048
            text+=b'\x00'*(2048-len(text))
            path=manual/f'{name}_manual_scorer{r}.edf'
            with path.open('wb') as out:
                out.write(_edf_header(['EDF Annotations'],1,300,[1024],annotation=True))
                out.write(text)
    return base


def main():
    torch.set_num_threads(2)
    rng=np.random.default_rng(42)
    hard=rng.dirichlet(np.ones(5),size=200)
    soft=rng.dirichlet(np.ones(5),size=200)
    hard_labels=rng.integers(0,5,200)
    assert np.isfinite(compute_soft_ece(hard,soft))
    assert np.isfinite(compute_hard_ece(hard,hard_labels))
    ent=compute_model_entropy(hard)
    assert ent.shape==(200,) and np.all((ent>=0)&(ent<=np.log2(5)+1e-7))
    assert abs(compute_soft_ece(hard,hard))<1e-12
    assert abs(compute_hard_ece(np.eye(5)[hard_labels],hard_labels))<1e-12
    print('SYNTHETIC_200X5_ECE_ENTROPY=PASS',flush=True)

    torch.manual_seed(42)
    z=torch.randn(11,5,requires_grad=True)
    y=torch.tensor([0,1,2,3,4,0,1,2,3,4,2])
    w=torch.tensor([0.3,1.2,2.4,1.5,0.8])
    builtin=torch.nn.CrossEntropyLoss(weight=w,label_smoothing=0.1)(z,y)
    manual=label_smooth_ce(z,y,eps=0.1,weights=w)
    assert torch.allclose(builtin,manual,rtol=1e-5,atol=1e-6),(builtin,manual)
    builtin.backward()
    assert torch.isfinite(z.grad).all()
    print('SYNTHETIC_WEIGHTED_SMOOTHED_CE_TORCH_EQUIVALENT=PASS',flush=True)

    with tempfile.TemporaryDirectory(prefix='p10_t04_synthetic_') as tmp:
        root=Path(tmp)
        pdir=fake_psgipa(root)
        check=preflight_psgipa(str(pdir))
        assert check['n_psg']==5 and check['manual_edf']==60
        print('SYNTHETIC_PSGIPA_5_PSG_60_MANUAL_PREFLIGHT=PASS',flush=True)
        dst=root/'psg_ipa_data.h5'
        extract_psgipa_epochs(str(pdir),str(dst))
        with h5py.File(dst,'r') as f:
            assert len(f['data'])==5
            for name in f['data']:
                g=f['data'][name]
                assert g['epochs'].shape==(10,3000)
                assert np.all(g['n_scorers'][:][:-1]==12)
                assert g['n_scorers'][-1]==11
                q=g['labels_soft'][:]
                assert q.shape==(10,5) and np.allclose(q.sum(1),1)
                assert g['labels_hard'].shape==(10,)
                assert np.any(g['ann_entropy'][:]>0)
        print('SYNTHETIC_256_TO_100HZ_MANUAL_VOTES_H5=PASS',flush=True)
        try:extract_psgipa_epochs(str(pdir),str(dst))
        except FileExistsError:pass
        else:raise AssertionError('Existing PSG-IPA evaluation cache was overwritten')
        print('SYNTHETIC_PSGIPA_H5_NO_OVERWRITE=PASS',flush=True)

        model=TinyCNN1D(5)
        with torch.no_grad():
            batch=torch.from_numpy(rng.normal(size=(8,1,3000)).astype('f4'))
            logits=model(batch)
            assert logits.shape==(8,5) and torch.isfinite(logits).all()
        hard_ck=root/'hard.pt'
        soft_ck=root/'soft.pt'
        torch.save({'state_dict':model.state_dict(),'seed':42,'architecture':'TinyCNN1D'},hard_ck)
        torch.save({'state_dict':model.state_dict(),'seed':42,'architecture':'TinyCNN1D','epsilon':0.1},soft_ck)
        keys=[f'SN{i}_SleepStages' for i in range(1,6)]
        pr=get_model_probs(str(hard_ck),str(dst),keys)
        assert pr.shape==(50,5) and np.allclose(pr.sum(1),1,atol=1e-6)
        print('SYNTHETIC_CNN_INFERENCE_50_EPOCHS=PASS',flush=True)

        # Miniature frozen Sleep-EDFx test holdout for H3 evaluation path.
        rfile=root/'raw.h5';ffile=root/'feat.h5'
        with h5py.File(rfile,'x') as r, h5py.File(ffile,'x') as f:
            a=r.create_group('data').create_group('SC4001E0-PSG')
            a.create_dataset('epochs',data=rng.normal(size=(10,3000)).astype('f4'))
            a.create_dataset('labels',data=np.arange(10,dtype='i1')%5)
            b=f.create_group('data').create_group('SC4001E0-PSG')
            b.create_dataset('labels',data=np.arange(10,dtype='i1')%5)
            b.create_dataset('features',data=np.ones((10,10),dtype='f4'))
        sp=root/'split.json'
        sp.write_text(json.dumps({'seed':42,'test':['SC4001E0-PSG']}),encoding='utf8')
        results=evaluate_h1_h2_h3(str(hard_ck),str(soft_ck),str(dst),
                                   str(rfile),str(ffile),str(sp),n_boot=1000,seed=42)
        assert results['psgipa_summary']['n_psg']==5
        assert results['psgipa_summary']['n_epochs']==50
        assert abs(results['h2']['delta'])<1e-12
        assert results['h3']['status']=='DESCRIPTIVE_NONCOMPARABLE_ESTIMANDS'
        assert results['h2']['pass'] is False
        print('SYNTHETIC_H1_H2_H3_BOOTSTRAP_1000=PASS',flush=True)
    print('SYNTHETIC_TEST_EXIT_CODE=0',flush=True)


if __name__=='__main__':main()
