"""P10-T04: PSG-IPA held-out H1/H2/H3 evaluation, no parameter updates.

Primary bootstrap follows the T04 directive (epoch resampling, 1000 draws).
Patient/PSG-cluster bootstrap is provided only as an explicitly exploratory
sensitivity analysis: n=5 independent PSGs, no confirmatory patient-level
statistical claim based on pooled epoch p-values.
"""
from __future__ import annotations
from pathlib import Path
import json

import h5py
import numpy as np
import torch
from scipy.stats import spearmanr

from model_cnn import TinyCNN1D
from compute_calibration import (compute_hard_ece, compute_soft_ece,
                                 compute_model_entropy, reliability_data)


@torch.no_grad()
def _infer(model: TinyCNN1D, matrix: np.ndarray, batch_size: int=256) -> np.ndarray:
    out=[]
    model.eval()
    for start in range(0,len(matrix),batch_size):
        # Match frozen T03 SleepRawDataset.__getitem__ per-epoch float32 z-score.
        batch=np.asarray(matrix[start:start+batch_size],dtype=np.float32)
        if batch.ndim!=2 or batch.shape[1]!=3000 or not np.isfinite(batch).all():
            raise ValueError('MODEL_INFERENCE_RAW_EPOCHS_INVALID')
        mean=batch.mean(axis=1,keepdims=True)
        std=batch.std(axis=1,keepdims=True)
        norm=(batch-mean)/(std+np.float32(1e-8))
        logits=model(torch.from_numpy(norm[:,None,:]))
        out.append(torch.softmax(logits,dim=1).cpu().numpy().astype('f4'))
    return np.concatenate(out,axis=0)


def _load_model(path: str) -> TinyCNN1D:
    # Only trusted checkpoints produced by this project. weights_only prevents
    # arbitrary pickle class loading when supported (Torch CPU 2.x).
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    if not isinstance(checkpoint,dict) or checkpoint.get('architecture')!='TinyCNN1D':
        raise ValueError(f'NOT_FROZEN_TINYCNN_CHECKPOINT={Path(path).name}')
    model=TinyCNN1D(5).cpu()
    model.load_state_dict(checkpoint['state_dict'],strict=True)
    model.eval()
    return model


def get_model_probs(model_path: str,h5_path: str,group_keys: list,
                    features_h5_path: str | None=None) -> np.ndarray:
    """Inference-only probability matrix; optional T03-frozen -15 PSD filter.

    For Sleep-EDFx source holdout, pass features_h5_path to exactly reproduce
    the T03 test subset. For PSG-IPA, omit it (no Sleep-EDFx PSD leakage).
    """
    torch.set_num_threads(4)
    model=_load_model(model_path)
    probs=[]
    fd=h5py.File(features_h5_path,'r') if features_h5_path else None
    try:
        with h5py.File(h5_path,'r') as f:
            for key in group_keys:
                if key not in f['data']:
                    raise KeyError(f'INFERENCE_GROUP_MISSING={key}')
                grp=f['data'][key]
                n=grp['epochs'].shape[0]
                if grp['epochs'].shape!=(n,3000) or n<=0:
                    raise ValueError(f'INFERENCE_GROUP_SHAPE_INVALID={key}')
                keep=np.ones(n,dtype=bool)
                if fd is not None:
                    y=grp['labels'][:]
                    fg=fd['data'][key]
                    if not np.array_equal(y,fg['labels'][:]):
                        raise ValueError(f'EDFX_PSD_ALIGNMENT_INVALID={key}')
                    ftr=fg['features'][:]
                    if ftr.shape!=(n,10) or not np.isfinite(ftr).all():
                        raise ValueError('EDFX_FEATURE_SCHEMA_INVALID')
                    keep=np.sum(ftr[:,:4],axis=1)>=-15.
                # Chunk H5 reads to bound peak RAM.
                for start in range(0,n,512):
                    end=min(n,start+512)
                    local=np.flatnonzero(keep[start:end])
                    if len(local):
                        x=grp['epochs'][start:end][local]
                        probs.append(_infer(model,x))
    finally:
        if fd is not None: fd.close()
    if not probs:
        raise ValueError('INFERENCE_EMPTY')
    return np.concatenate(probs,axis=0)


def _collect_psgipa(h5_path: str) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(h5_path,'r') as h5:
        names=sorted(h5['data'].keys())
        if len(names)!=5:
            raise ValueError(f'EXPECTED_5_PSGIPA_GROUPS;GOT={len(names)}')
        votes=[]; hard=[]; ent=[]; ids=[]; scorers=[]
        for index,key in enumerate(names):
            g=h5['data'][key]
            q=g['labels_soft'][:]
            y=g['labels_hard'][:]
            a=g['ann_entropy'][:]
            ns=g['n_scorers'][:]
            n=len(y)
            if q.shape!=(n,5) or a.shape!=(n,) or ns.shape!=(n,) or n<=0:
                raise ValueError(f'PSGIPA_GROUP_SCHEMA_INVALID={key}')
            if not np.isfinite(q).all() or not np.isfinite(a).all():
                raise ValueError(f'PSGIPA_NAN_OR_INF={key}')
            if not np.allclose(q.sum(1),1.,rtol=0,atol=2e-5) or np.any((ns<1)|(ns>12)):
                raise ValueError(f'PSGIPA_INVALID_ANNOTATIONS={key}')
            votes.append(q);hard.append(y);ent.append(a);scorers.append(ns)
            ids.append(np.full(n,index,dtype=np.int8))
    return names,np.concatenate(hard),np.concatenate(votes),np.concatenate(ent),np.concatenate(scorers),np.concatenate(ids)


def _rho(x:np.ndarray,y:np.ndarray)->tuple[float|None,float|None]:
    if len(x)<3 or np.unique(x).size<2 or np.unique(y).size<2:
        return None,None
    stats=spearmanr(x,y)
    if not np.isfinite(stats.statistic) or not np.isfinite(stats.pvalue):
        return None,None
    return float(stats.statistic),float(stats.pvalue)


def _ci(values:list[float])->list[float]|None:
    if not values:return None
    return [float(v) for v in np.percentile(values,[2.5,97.5])]


def evaluate_h1_h2_h3(hard_model: str,soft_model: str,psgipa_h5: str,
                      edfx_raw_h5: str,edfx_feature_h5: str,split_json: str,
                      n_boot: int=1000,seed: int=42) -> dict:
    if n_boot!=1000 or seed!=42:
        raise ValueError('FROZEN_BOOTSTRAP_SETTINGS_REQUIRED')
    names,y,q,ann,ns,ids=_collect_psgipa(psgipa_h5)
    with h5py.File(psgipa_h5,'r') as h5:
        n_by=[len(h5['data'][k]['labels_hard']) for k in names]
    hard_probs=get_model_probs(hard_model,psgipa_h5,names)
    soft_probs=get_model_probs(soft_model,psgipa_h5,names)
    if hard_probs.shape!=q.shape or soft_probs.shape!=q.shape:
        raise ValueError('PSGIPA_INFERENCE_VOTE_LENGTH_MISMATCH')
    hard_ent=compute_model_entropy(hard_probs)
    soft_ent=compute_model_entropy(soft_probs)
    rho_h,p_h=_rho(hard_ent,ann)
    rho_s,p_s=_rho(soft_ent,ann)
    hard_soft_ece=compute_soft_ece(hard_probs,q)
    soft_soft_ece=compute_soft_ece(soft_probs,q)
    hard_hard_ece=compute_hard_ece(hard_probs,y)
    soft_hard_ece=compute_hard_ece(soft_probs,y)
    delta=hard_soft_ece-soft_soft_ece
    rng=np.random.default_rng(seed)
    N=len(y)
    h1_boot_h=[];h1_boot_s=[];h2_boot=[]
    for _ in range(n_boot):
        sel=rng.integers(0,N,N)
        rh,_=_rho(hard_ent[sel],ann[sel]);rs,_=_rho(soft_ent[sel],ann[sel])
        if rh is not None:h1_boot_h.append(rh)
        if rs is not None:h1_boot_s.append(rs)
        h2_boot.append(compute_soft_ece(hard_probs[sel],q[sel])-
                       compute_soft_ece(soft_probs[sel],q[sel]))
    ci_h=_ci(h1_boot_h);ci_s=_ci(h1_boot_s);ci_h2=_ci(h2_boot)
    cluster_h=[];cluster_s=[];cluster_h2=[]
    for _ in range(n_boot):
        sampled=rng.integers(0,len(names),len(names))
        sel=np.concatenate([np.flatnonzero(ids==i) for i in sampled])
        rh,_=_rho(hard_ent[sel],ann[sel]);rs,_=_rho(soft_ent[sel],ann[sel])
        if rh is not None: cluster_h.append(rh)
        if rs is not None: cluster_s.append(rs)
        cluster_h2.append(compute_soft_ece(hard_probs[sel],q[sel])-
                          compute_soft_ece(soft_probs[sel],q[sel]))
    per_psg=[]
    for i,name in enumerate(names):
        ii=ids==i
        r,pr=_rho(hard_ent[ii],ann[ii])
        per_psg.append({'recording':name,'n_epochs':int(ii.sum()),
                        'rho_hard':r,'p_epoch_asymptotic':pr,
                        'soft_ece_hard_model':compute_soft_ece(hard_probs[ii],q[ii]),
                        'soft_ece_soft_model':compute_soft_ece(soft_probs[ii],q[ii]),
                        'annotator_entropy_mean':float(ann[ii].mean()),
                        'mean_n_scorers':float(ns[ii].mean())})

    frozen=json.loads(Path(split_json).read_text(encoding='utf8'))
    if frozen.get('seed')!=42:
        raise ValueError('FROZEN_TEST_SPLIT_SEED_WRONG')
    test_keys=frozen['test']
    # Test labels must use identical PSD filtering and order as both models.
    edfx_y=[]
    with h5py.File(edfx_raw_h5,'r') as f,h5py.File(edfx_feature_h5,'r') as ff:
        for key in test_keys:
            if not np.array_equal(f['data'][key]['labels'][:],ff['data'][key]['labels'][:]):
                raise ValueError('FROZEN_EDFX_TEST_LABEL_ALIGNMENT_INVALID')
            features=ff['data'][key]['features'][:]
            keep=np.sum(features[:,:4],axis=1)>=-15.
            edfx_y.append(f['data'][key]['labels'][:][keep])
    edfx_y=np.concatenate(edfx_y)
    edfx_h=get_model_probs(hard_model,edfx_raw_h5,test_keys,edfx_feature_h5)
    edfx_s=get_model_probs(soft_model,edfx_raw_h5,test_keys,edfx_feature_h5)
    if len(edfx_y)!=len(edfx_h) or len(edfx_y)!=len(edfx_s):
        raise ValueError('EDFX_TEST_PRED_LENGTH_MISMATCH')
    ece_edfx_h=compute_hard_ece(edfx_h,edfx_y)
    ece_edfx_s=compute_hard_ece(edfx_s,edfx_y)
    shift_h=hard_soft_ece-ece_edfx_h
    shift_s=soft_soft_ece-ece_edfx_s
    # Same-definition hard ECE is supplied as the comparable domain-shift
    # sensitivity analysis. The preregistered H3 mix-target delta is descriptive.
    same_hard_shift_h=hard_hard_ece-ece_edfx_h
    same_hard_shift_s=soft_hard_ece-ece_edfx_s
    result={
        'methodology':{'seed':42,'bootstrap_draws':1000,'bootstrap_primary_unit':'epoch',
                       'cluster_sensitivity_unit':'PSG recording, n=5',
                       'soft_ece_definition':'mean of five one-vs-rest class-binned ECE values, 10 bins',
                       'hard_ece_definition':'top-confidence / majority-vote accuracy, 10 bins',
                       'evaluation_only_psgipa':True,
                       'warning_inference':'Epoch bootstrap/asymptotic Spearman p-values ignore within-PSG dependence; n=5 cluster sensitivity exploratory.',
                       'warning_h3':'H3 subtracts source Hard-ECE from target class-averaged Soft-ECE: different estimands. Descriptive only, not valid calibration-transfer hypothesis test.',
                       'cross_dataset_montage':'Sleep-EDFx Fpz-Cz versus PSG-IPA F4-M1/C4-M1; not montage-equivalent.'},
        'h1':{'rho_hard':rho_h,'ci_hard':ci_h,'p_hard':p_h,
              'rho_soft':rho_s,'ci_soft':ci_s,'p_soft':p_s,
              'pass_epoch_definition':bool(rho_h is not None and rho_h>0 and ci_h and ci_h[0]>0 and p_h is not None and p_h<0.05),
              'cluster_ci_hard_exploratory':_ci(cluster_h),
              'cluster_ci_soft_exploratory':_ci(cluster_s),
              'per_psg':per_psg},
        'h2':{'ece_hard':hard_soft_ece,'ece_soft':soft_soft_ece,
              'delta':delta,'ci':ci_h2,
              'pass_epoch_definition':bool(delta>0 and ci_h2 and ci_h2[0]>0),
              'pass':bool(delta>0 and ci_h2 and ci_h2[0]>0),
              'cluster_ci_exploratory':_ci(cluster_h2)},
        'h3':{'hard_ece_edfx':ece_edfx_h,'soft_ece_edfx':ece_edfx_s,
              'soft_ece_psgipa_hard':hard_soft_ece,'soft_ece_psgipa_soft':soft_soft_ece,
              'delta_hard':shift_h,'delta_soft':shift_s,
              'pass':bool(shift_s<shift_h),
              'status':'DESCRIPTIVE_NONCOMPARABLE_ESTIMANDS',
              'same_definition_hard_ece_shift_hard':same_hard_shift_h,
              'same_definition_hard_ece_shift_soft':same_hard_shift_s,
              'same_definition_hard_ece_better_soft':bool(same_hard_shift_s<same_hard_shift_h)},
        'psgipa_summary':{'n_epochs':N,'n_psg':5,'avg_ann_entropy':float(ann.mean()),
                          'mean_n_scorers':float(ns.mean()),'epochs_all_12_scorers':int((ns==12).sum()),
                          'per_psg_epoch_counts':dict(zip(names,n_by)),
                          'hard_ece_hard_model':hard_hard_ece,'hard_ece_soft_model':soft_hard_ece},
        'edfx_test_summary':{'n_epochs':len(edfx_y),'hard_ece_hard_model':ece_edfx_h,
                             'hard_ece_soft_model':ece_edfx_s},
        'reliability_soft_hard_model':reliability_data(hard_probs,q),
        'reliability_soft_soft_model':reliability_data(soft_probs,q),
    }
    print(f'H1_RHO_HARD={rho_h};H1_EPOCH_CI={ci_h};H1_EPOCH_P={p_h};'
          f'H1_CLUSTER_CI_EXPLORATORY={_ci(cluster_h)}',flush=True)
    print(f'H2_SOFT_ECE_HARD={hard_soft_ece:.6f};H2_SOFT_ECE_SOFT={soft_soft_ece:.6f};'
          f'H2_DELTA={delta:.6f};H2_EPOCH_CI={ci_h2};'
          f'H2_CLUSTER_CI_EXPLORATORY={_ci(cluster_h2)}',flush=True)
    print(f'H3_MIXED_DEFINITION_DELTA_HARD={shift_h:.6f};H3_MIXED_DEFINITION_DELTA_SOFT={shift_s:.6f};'
          'H3_STATISTICAL_STATUS=DESCRIPTIVE_NONCOMPARABLE',flush=True)
    print(f'PSGIPA_EVAL_PSG={len(names)};PSGIPA_EVAL_EPOCHS={N};PSGIPA_TRAINED_ON=NO',flush=True)
    return result
