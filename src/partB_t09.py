"""P10-T09: preregistered Part B, no neural-network training.

Frozen upstream modules are imported, not edited.  All PSG-IPA calibration
is leave-one-PSG-out and contains five parameters (log temperature and four
class offsets with b_W fixed to zero).  Bootstrap blocks use the original
30-second epoch timeline; prediction alignment is exact by (PSG, epoch_idx).
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import hashlib
import json
import math
import os
import time
import tempfile

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logsumexp, softmax
from scipy.stats import rankdata, spearmanr, norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from audit_t06 import STAGES, file_sha256, proper_scores, _majority
from compute_calibration import compute_model_entropy, compute_soft_ece
from partA_t07 import _random_effects_fisher, entropy_from_counts

SEED = 42
N_BOOT = 10_000
BLOCKS = (10, 20, 40)
PSG_COUNT = 5
CLASS_COUNT = 5
TOL = 1e-5
MIN_TEMP = 0.05
MAX_TEMP = 20.0


def _npz(path: Path, required: tuple[str, ...]) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        if any(k not in z.files for k in required):
            raise ValueError(f'T09_NPZ_REQUIRED_KEYS_MISSING={path.name}:{sorted(set(required)-set(z.files))}')
        return {k: z[k].copy() for k in required}


def _keys(ids: np.ndarray, indices: np.ndarray, label: str) -> list[tuple[str, int]]:
    if ids.ndim != 1 or indices.shape != ids.shape:
        raise ValueError(f'T09_KEY_SHAPE={label}')
    keys = [(str(s), int(i)) for s, i in zip(ids, indices)]
    if len(keys) != len(set(keys)) or any(i < 0 for _, i in keys):
        raise ValueError(f'T09_DUPLICATE_OR_INVALID_EPOCH_KEY={label}')
    return keys


def _align(source: dict, src_id: str, src_idx: str, wanted: list[tuple[str,int]], name: str) -> np.ndarray:
    original = _keys(source[src_id], source[src_idx], name)
    lookup = {key: ix for ix, key in enumerate(original)}
    absent = [k for k in wanted if k not in lookup]
    if absent:
        raise RuntimeError(f'T09_MISSING_PREDICTIONS={name};N={len(absent)};EXAMPLE={absent[0]}')
    if len(original) < len(wanted):
        raise RuntimeError(f'T09_PREDICTION_KEY_COUNT_TOO_SMALL={name}')
    return np.asarray([lookup[k] for k in wanted], np.int64)


def _check_probs(p: np.ndarray, label: str) -> np.ndarray:
    p = np.asarray(p, np.float64)
    if p.ndim != 2 or p.shape[1] != 5 or not len(p) or not np.isfinite(p).all():
        raise ValueError(f'T09_PROBABILITY_SHAPE_OR_NONFINITE={label}')
    if np.any(p < -1e-7) or np.any(p > 1+1e-7) or np.max(np.abs(p.sum(axis=1)-1)) > TOL:
        raise ValueError(f'T09_PROBABILITIES_NOT_NORMALIZED={label}')
    return p


def load_aligned(paths: dict[str,Path]) -> dict:
    t07 = json.loads(paths['t07_report'].read_text(encoding='utf8'))
    t08 = json.loads(paths['t08_report'].read_text(encoding='utf8'))
    if t07.get('task') != 'P10-T07' or t07['sample']['included_epochs'] != 5111:
        raise RuntimeError('T09_T07_FROZEN_SAMPLE_NOT_5111')
    if t07['preregistration']['locked'] is not True or t07['preregistration']['main_family'] != ['HA2','HA3','HA4','HB3']:
        raise RuntimeError('T09_FROZEN_MAIN_FAMILY_MISMATCH')
    if t08['G6'].get('G6a_M2_kappa_ge_065') != 'PASS':
        raise RuntimeError('T09_REQUIRES_G6A_PASS')
    expected = tuple(STAGES)
    if expected != ('W', 'N1', 'N2', 'N3', 'REM'):
        raise RuntimeError(f'T09_FROZEN_CLASS_ORDER_CHANGED={expected}')
    # Frozen T08 source maps labels directly to the same stage integer indices.
    v = _npz(paths['votes'], ('V_man','V_semi','a','psg_id','epoch_idx'))
    n = len(v['a'])
    if n != 5111 or v['V_man'].shape != (n,12) or v['V_semi'].shape != (n,12):
        raise RuntimeError('T09_T07_VOTE_SHAPE_OR_COUNT_CHANGED')
    for x in (v['V_man'], v['V_semi'], v['a']):
        if not np.isin(x,[-1,0,1,2,3,4]).all():
            raise ValueError('T09_INVALID_VOTE_LABEL')
    counts_m = np.stack([(v['V_man']==k).sum(axis=1) for k in range(5)],axis=1)
    counts_s = np.stack([(v['V_semi']==k).sum(axis=1) for k in range(5)],axis=1)
    nm, ns = counts_m.sum(axis=1), counts_s.sum(axis=1)
    if np.any(nm < 10) or np.any(ns < 10) or np.any(v['a'] < 0):
        raise RuntimeError('T09_T07_ELIGIBILITY_DRIFT')
    keys = _keys(v['psg_id'], v['epoch_idx'], 'T07')
    group_ids = sorted(set(str(z) for z in v['psg_id']))
    if len(group_ids) != PSG_COUNT:
        raise RuntimeError('T09_NOT_EXACTLY_FIVE_PSG')
    for name in group_ids:
        indices = v['epoch_idx'][v['psg_id'] == name]
        if len(indices) != len(set(indices.tolist())) or not np.all(np.diff(indices) > 0):
            raise RuntimeError(f'T09_PSG_EPOCH_ORDER_NOT_INCREASING={name}')
    target = _npz(paths['t08_pred'],('M1_logits','M2_logits','M1_probs','M2_probs','psg_id','epoch_idx'))
    baseline = _npz(paths['t06_pred'],('probs_hard','recording_id','original_epoch_index'))
    pos08 = _align(target,'psg_id','epoch_idx',keys,'T08')
    pos06 = _align(baseline,'recording_id','original_epoch_index',keys,'T06')
    prob = {'M0': _check_probs(baseline['probs_hard'][pos06], 'M0'),
            'M1': _check_probs(target['M1_probs'][pos08], 'M1'),
            'M2': _check_probs(target['M2_probs'][pos08], 'M2')}
    logits = {'M1':np.asarray(target['M1_logits'][pos08],np.float64),
              'M2':np.asarray(target['M2_logits'][pos08],np.float64)}
    for key in ('M1','M2'):
        if logits[key].shape != (n,5) or not np.isfinite(logits[key]).all():
            raise RuntimeError(f'T09_INVALID_LOGITS={key}')
        # T08 stored float32 softmax; tolerance accommodates float32 roundoff.
        if np.max(np.abs(softmax(logits[key],axis=1)-prob[key])) > TOL:
            raise RuntimeError(f'T09_FROZEN_PROB_LOGIT_MISMATCH={key}')
    val = _npz(paths['val'],('M1_logits','M2_logits','labels','psg_id','epoch_idx'))
    if val['labels'].ndim != 1 or not np.isin(val['labels'],np.arange(5)).all():
        raise RuntimeError('T09_HMC_VAL_LABELS_INVALID')
    for key in ('M1','M2'):
        if val[key+'_logits'].shape != (len(val['labels']),5) or not np.isfinite(val[key+'_logits']).all():
            raise RuntimeError('T09_HMC_VAL_LOGITS_INVALID')
    if len(val['labels']) != len(_keys(val['psg_id'],val['epoch_idx'],'HMC_VAL')):
        raise RuntimeError('T09_VAL_MISALIGNED')
    majority, tied, majority_counts = _majority(v['V_man'].T)
    top=majority_counts.max(axis=1)
    if len(majority) != n:
        raise RuntimeError('T09_MAJORITIES_INVALID')
    q = counts_m / nm[:,None]
    hm = entropy_from_counts(counts_m)
    hs = entropy_from_counts(counts_s)
    auto = v['a'].astype('i1')
    s7 = (majority>=0)&(auto!=majority)&(top>=7)
    if int(s7.sum()) != int(t07['HA3']['s7_n']):
        raise RuntimeError('T09_FROZEN_S7_COUNT_MISMATCH')
    if int(tied.sum()) != int(t07['D']['manual_majority_ties_excluded']):
        raise RuntimeError('T09_FROZEN_MAJORITY_TIE_COUNT_MISMATCH')
    # Staging transition flag: only directly neighboring original 30-second
    # epochs can be compared; excluded T07 epochs never become fake neighbors.
    trans = np.zeros(n, np.int8)
    for name in group_ids:
        loc = np.flatnonzero(v['psg_id']==name)
        adjacent = np.diff(v['epoch_idx'][loc]) == 1
        diff = ((majority[loc[:-1]] != majority[loc[1:]]) |
                (majority[loc[:-1]] < 0) | (majority[loc[1:]] < 0))
        flagged = adjacent & diff
        trans[loc[:-1][flagged]] = 1
        trans[loc[1:][flagged]] = 1
    ambiguity = (top/nm) < 0.75
    return {'v':v,'keys':keys,'psg_names':group_ids, 'n':n, 'q':q,'hman':hm,'hsemi':hs,
            'deltaH':hm-hs,'majority':majority,'tie':tied,'s7':s7,
            'transition':trans,'ambiguous':ambiguity,'probs':prob,'logits':logits,
            'val':val,'t07':t07,'t08':t08, 'timelines':_make_timelines(v,t07,group_ids),
            'matching':{'epochs':n,'psg':PSG_COUNT,'t08_matched':len(pos08),'t06_matched':len(pos06),
                        'T07_S7':int(s7.sum()),'T07_majority_ties':int(tied.sum()),
                        'class_order':list(STAGES),
                        'max_probability_sum_error':float(max(np.max(np.abs(p.sum(1)-1)) for p in prob.values())),
                        'transition_excluded_gap_pairs':int(sum(np.count_nonzero(np.diff(v['epoch_idx'][v['psg_id']==name]) > 1)
                                                             for name in group_ids)),
                        'g6a':t08['G6']['G6a_M2_kappa_ge_065'],
                        'g6b':t08['G6']['G6b_M2_within_human_LOO_range']}}


def _make_timelines(v:dict, t07:dict, names:list[str])->list[np.ndarray]:
    grids=[]
    for name in names:
        total=int(t07['sample']['per_psg'][name]['total'])
        loc=np.flatnonzero(v['psg_id']==name)
        t=np.full(total,-1,dtype=np.int64)
        if np.any(v['epoch_idx'][loc]>=total):
            raise RuntimeError(f'T09_EPOCH_OUTSIDE_ORIGINAL_GRID={name}')
        t[v['epoch_idx'][loc]]=loc
        if (t>=0).sum() != len(loc):
            raise RuntimeError(f'T09_ORIGINAL_GRID_DUPLICATE={name}')
        grids.append(t)
    return grids


def _per_psg_indices(a: dict) -> list[np.ndarray]:
    return [np.flatnonzero(a['v']['psg_id']==name) for name in a['psg_names']]


def two_stage_indices(groups: list[np.ndarray], rng: np.random.Generator, block:int) -> np.ndarray:
    """Circular moving-block resampling within resampled PSG units."""
    chosen=rng.integers(0,len(groups),size=len(groups))
    res=[]
    offsets=np.arange(block)
    for j in chosen:
        indices=groups[int(j)]
        n=len(indices)
        starts=rng.integers(0,n,size=math.ceil(n/block))
        local=((starts[:,None]+offsets[None,:])%n).ravel()[:n]
        res.append(indices[local])
    selected=np.concatenate(res)
    return selected[selected>=0]  # original T07 timeline before vote exclusion


def _bootstrap_ci_stat(a:dict, statistic, *, n_boot:int=N_BOOT, block:int=10, seed:int=SEED,
                       min_valid_frac:float=0.95) -> dict:
    rng=np.random.default_rng(seed)
    groups=a['timelines']
    values=np.full(n_boot,np.nan,dtype=float)
    for i in range(n_boot):
        indices=two_stage_indices(groups,rng,block)
        try:
            value=statistic(indices)
            if value is not None and np.isfinite(value):values[i]=float(value)
        except (ValueError, ZeroDivisionError):
            pass
    finite=values[np.isfinite(values)]
    if len(finite) < max(1,int(min_valid_frac*n_boot)):
        raise RuntimeError(f'T09_BOOTSTRAP_VALID_REPLICATES_LOW={len(finite)}/{n_boot};BLOCK={block}')
    return {'ci95':[float(x) for x in np.quantile(finite,[0.025,0.975])],
            'valid_replicates':int(len(finite)), 'requested_replicates':n_boot,'block':block}


def partial_spearman(x:np.ndarray,y:np.ndarray,z:np.ndarray) -> float:
    """Pearson correlation of residualized within-PSG ranks."""
    if len(x)!=len(y) or len(y)!=len(z) or len(x)<5:
        return float('nan')
    rx,ry,rz=(rankdata(np.asarray(v,float)) for v in (x,y,z))
    design=np.column_stack([np.ones(len(z)),rz])
    ex=rx-design@np.linalg.lstsq(design,rx,rcond=None)[0]
    ey=ry-design@np.linalg.lstsq(design,ry,rcond=None)[0]
    den=np.linalg.norm(ex)*np.linalg.norm(ey)
    return float(np.dot(ex,ey)/den) if den>1e-14 else float('nan')


def fisher_results(a:dict, x:np.ndarray, y:np.ndarray, *, partial_control:np.ndarray|None=None) -> dict:
    rows=[]
    for name, idx in zip(a['psg_names'],_per_psg_indices(a)):
        value=(partial_spearman(x[idx],y[idx],partial_control[idx]) if partial_control is not None
               else float(spearmanr(x[idx],y[idx]).statistic))
        if not np.isfinite(value):
            raise RuntimeError(f'T09_RHO_UNDEFINED={name}')
        rows.append({'psg':name,'rho':float(value),'n':len(idx)})
    pooled=_random_effects_fisher(rows)
    pooled['I2_percent']=float(max(0.,(pooled['Q']-4)/pooled['Q'])*100) if pooled['Q']>0 else 0.
    if partial_control is not None:
        pooled['method_detail']='Pearson residualized ranks adjusting for H_man rank within each PSG'
    return {'per_psg':rows,'pooled':pooled}


def _fisher_resampled(a:dict,x:np.ndarray,y:np.ndarray, samples:list[np.ndarray],control:np.ndarray|None=None)->float:
    rows=[]
    for indices in samples:
        r=(partial_spearman(x[indices],y[indices],control[indices]) if control is not None
           else float(spearmanr(x[indices],y[indices]).statistic))
        if not np.isfinite(r):return float('nan')
        rows.append({'rho':float(r),'n':len(indices)})
    return _random_effects_fisher(rows)['rho_pooled']


def bootstrap_fisher_sensitivity(a:dict, x:np.ndarray, y:np.ndarray, control:np.ndarray|None,
                                  *, n_boot:int=N_BOOT, blocks:tuple[int,...]=BLOCKS) -> dict:
    """2-stage PSG and circular block resampling, recomputes PSG-level rank stats."""
    groups=a['timelines']; out={}
    for block in blocks:
        rng=np.random.default_rng(SEED)
        offsets=np.arange(block)
        values=np.full(n_boot,np.nan)
        for b in range(n_boot):
            chosen=rng.integers(0,5,size=5)
            samples=[]
            for j in chosen:
                group=groups[int(j)]; n=len(group)
                starts=rng.integers(0,n,size=math.ceil(n/block))
                take=group[((starts[:,None]+offsets[None,:])%n).ravel()[:n]]
                take=take[take>=0]
                samples.append(take)
            value=_fisher_resampled(a,x,y,samples,control)
            if np.isfinite(value):values[b]=value
        good=values[np.isfinite(values)]
        if len(good) < max(1,int(.95*n_boot)):
            raise RuntimeError(f'T09_FISHER_BOOTSTRAP_TOO_MANY_INVALID={len(good)}')
        out['block'+str(block)]={'ci95':[float(t) for t in np.quantile(good,[.025,.975])],
                               'valid_replicates':len(good)}
    return out


def holm_adjust(p_values: list[float]) -> list[float]:
    p=np.asarray(p_values,dtype=float)
    if p.ndim!=1 or np.any(~np.isfinite(p)) or np.any((p<0)|(p>1)):
        raise ValueError('T09_HOLM_P_VALUE_INVALID')
    order=np.argsort(p,kind='stable')
    q=np.empty_like(p)
    running=0.
    n=len(p)
    for rank,idx in enumerate(order):
        running=max(running,(n-rank)*p[idx])
        q[idx]=min(1.,running)
    return q.tolist()


def holm_primary(t07:dict,hb3_m2:dict)->dict:
    raw=[float(t07['HA2']['p_raw_block10']),float(t07['HA3']['p_raw_block10']),
         float(t07['HA4']['p_raw_two_sided']),float(hb3_m2['pooled']['p_raw'])]
    p=[1./10000. if v==0 else v for v in raw]
    adjusted=holm_adjust(p)
    return {'family':['HA2','HA3','HA4','HB3'],
            'p_raw_from_frozen':[float(v) for v in raw],
            'p_used_for_holm':p,
            'p_adjusted_holm':adjusted,
            'decisions_alpha_005':dict(zip(['HA2','HA3','HA4','HB3'],[bool(x<.05) for x in adjusted])),
            'zero_bootstrap_p_rule':'0 -> 1/10000',
            'HB3_p_method':'DL_Fisher_z_normal_approximation_only_5_PSG',
            'T07_frozen_p_values_not_recomputed':True}


def _logistic_unpenalized():
    try:return LogisticRegression(penalty=None,max_iter=1000,solver='lbfgs')
    except (TypeError,ValueError):return LogisticRegression(C=1e6,max_iter=1000,solver='lbfgs')


def baseline_features(majority:np.ndarray, transition:np.ndarray)->np.ndarray:
    if not np.isin(majority,[-1,0,1,2,3,4]).all():raise ValueError('T09_INVALID_MAJORITY')
    one_hot=np.eye(6,dtype=np.float64)[np.where(majority<0,5,majority)]
    return np.column_stack([one_hot,np.asarray(transition,dtype=float)])


def lopo_auc(a:dict, entropies:dict[str,np.ndarray], *,n_boot:int=N_BOOT)->dict:
    y=a['ambiguous'].astype('i1')
    base=baseline_features(a['majority'],a['transition'])
    holdouts=_per_psg_indices(a)
    out_baseline=np.empty(a['n'],dtype=float)
    out_ext={m:np.empty(a['n'],dtype=float) for m in ('M2','M1')}
    folds=[]
    for g, idx in enumerate(holdouts):
        train=np.concatenate([c for j,c in enumerate(holdouts) if g!=j])
        if np.intersect1d(idx,train).size or len(np.unique(y[train]))<2:
            raise RuntimeError('T09_LOPO_LEAKAGE_OR_SINGLE_CLASS_TRAIN')
        mdl=_logistic_unpenalized();mdl.fit(base[train],y[train]);out_baseline[idx]=mdl.predict_proba(base[idx])[:,1]
        this={'heldout':a['psg_names'][g], 'train_psg':[nm for j,nm in enumerate(a['psg_names']) if j!=g],
              'test_epochs':len(idx),'train_epochs':len(train),'leakage':False}
        for name in ('M2','M1'):
            feature=np.column_stack([base,entropies[name]])
            m=_logistic_unpenalized();m.fit(feature[train],y[train]);out_ext[name][idx]=m.predict_proba(feature[idx])[:,1]
        folds.append(this)
    if len(np.unique(y))<2:raise RuntimeError('T09_HB1_SINGLE_CLASS_OVERALL')
    aucbase=float(roc_auc_score(y,out_baseline))
    results={'baseline_auroc':aucbase,'ambiguous_fraction':float(y.mean()),
             'ambiguous_n':int(y.sum()),'n_epochs':len(y),'folds':folds,'models':{},
             'transition_definition':'adjacent original 30-second epoch only; excluded gaps not joined',
             'CI_method':'two_stage bootstrap on FIXED out-of-fold predictions, no refitting'}
    for name in ('M2','M1'):
        aucext=float(roc_auc_score(y,out_ext[name]))
        standalone=float(roc_auc_score(y,entropies[name]))
        info={'extended_auroc':aucext,'delta_auroc':aucext-aucbase,'entropy_only_auroc':standalone}
        def stat(ix,name=name):
            if len(np.unique(y[ix]))<2:return float('nan')
            return float(roc_auc_score(y[ix],out_ext[name][ix])-roc_auc_score(y[ix],out_baseline[ix]))
        for block in BLOCKS:
            info['bootstrap_block'+str(block)]=_bootstrap_ci_stat(a,stat,n_boot=n_boot,block=block)
        results['models'][name]=info
    return results


def fit_temperature(logits:np.ndarray, labels:np.ndarray)->dict:
    x=np.asarray(logits,float); y=np.asarray(labels,int)
    if x.ndim!=2 or x.shape[1]!=5 or y.shape!=(len(x),):raise ValueError('T09_TEMP_SHAPES_BAD')
    def objective(t):
        scaled=x/float(t)
        return float(np.mean(logsumexp(scaled,axis=1)-scaled[np.arange(len(y)),y]))
    res=minimize_scalar(objective,bounds=(MIN_TEMP,MAX_TEMP),method='bounded',options={'xatol':1e-9})
    if not res.success or not np.isfinite(res.x):raise RuntimeError('T09_TEMPERATURE_SCALING_OPTIMIZER_FAILED')
    return {'T':float(res.x),'val_nll':float(res.fun),'n_val':len(y),'train_source':'HMC_validation_only'}


def fit_lopo_calibration(logits:np.ndarray,q:np.ndarray)->dict:
    x=np.asarray(logits,dtype=float); y=np.asarray(q,dtype=float)
    if x.ndim!=2 or x.shape[1]!=5 or x.shape!=y.shape or not np.allclose(y.sum(1),1,atol=1e-5):
        raise ValueError('T09_LOPO_CALIBRATION_SHAPE')
    n=len(y)
    def loss_grad(theta):
        inv_t=float(np.exp(-theta[0])); z=x*inv_t
        z[:,1:]+=theta[1:][None,:]
        p=softmax(z,axis=1)
        loss=float(np.mean(logsumexp(z,axis=1)-np.sum(y*z,axis=1)))
        err=p-y
        dtemp=float(np.mean(np.sum(err*(-x*inv_t),axis=1)))
        grad=np.r_[dtemp,np.mean(err[:,1:],axis=0)]
        return loss,grad
    opt=minimize(loss_grad,np.zeros(5,dtype=float),method='L-BFGS-B',jac=True,
                 bounds=[(np.log(MIN_TEMP),np.log(MAX_TEMP))]+[(None,None)]*4,
                 options={'maxiter':2000,'ftol':1e-12,'gtol':1e-8})
    if not opt.success and np.linalg.norm(opt.jac)>1e-4:
        raise RuntimeError(f'T09_LOPO_CALIBRATION_NO_CONVERGENCE={opt.message}')
    return {'T':float(np.exp(opt.x[0])),'b':[0.]+[float(z) for z in opt.x[1:]],
            'fit_soft_nll':float(opt.fun), 'n_fit':n,
            'num_free_parameters':5,'optimizer_success':bool(opt.success)}


def apply_calibration(logits:np.ndarray,T:float,b:list[float]|None=None)->np.ndarray:
    bias=np.zeros(5,dtype=float) if b is None else np.asarray(b,float)
    if bias.shape!=(5,) or abs(float(bias[0]))>1e-12:raise ValueError('T09_B_W_NOT_ZERO')
    return softmax(np.asarray(logits,float)/float(T)+bias[None,:],axis=1)


def metric_summary(probs:np.ndarray,q:np.ndarray)->dict:
    p=_check_probs(probs,'CALIBRATION')
    return {**proper_scores(p,q),'soft_ece':compute_soft_ece(p,q)}


def _score_deltas_cached(p1:np.ndarray,p2:np.ndarray,q:np.ndarray)->dict:
    # NLL / Brier are mean per-epoch loss differences.
    log1=-np.sum(q*np.log(np.maximum(p1,1e-7)),axis=1)
    log2=-np.sum(q*np.log(np.maximum(p2,1e-7)),axis=1)
    b1=np.sum((p1-q)**2,axis=1)
    b2=np.sum((p2-q)**2,axis=1)
    return {'nll':log1-log2,'brier':b1-b2}


def _fast_ece(p:np.ndarray,q:np.ndarray,ix:np.ndarray)->float:
    """Exact frozen T04 ECE definition, implemented with binned sums for speed."""
    # Classes are binned separately by predicted probability.
    n=len(ix)
    out=0.
    for k in range(5):
        v=p[ix,k]; z=q[ix,k]
        bins=np.minimum((v*10).astype(np.int64),9)
        counts=np.bincount(bins,minlength=10)
        delta=np.bincount(bins,weights=v-z,minlength=10)
        out+=float(np.sum(np.abs(delta[counts>0]))/n)/5.
    return out


def bootstrap_calibration_delta(a:dict,pa:np.ndarray,pb:np.ndarray,q:np.ndarray,
                                *,n_boot:int=N_BOOT,blocks:tuple[int,...]=BLOCKS)->dict:
    cached=_score_deltas_cached(pa,pb,q)
    actual={'soft_nll':float(cached['nll'].mean()),'soft_brier':float(cached['brier'].mean()),
            'soft_ece':float(compute_soft_ece(pa,q)-compute_soft_ece(pb,q))}
    result={'estimate_a_minus_b':actual,'CI':{},'n_boot':n_boot,
            'bootstrap_recalibration':False}
    groups=a['timelines']
    for block in blocks:
        rng=np.random.default_rng(SEED)
        saved=np.empty((n_boot,3),float)
        for i in range(n_boot):
            ix=two_stage_indices(groups,rng,block)
            saved[i,0]=cached['nll'][ix].mean()
            saved[i,1]=cached['brier'][ix].mean()
            saved[i,2]=_fast_ece(pa,q,ix)-_fast_ece(pb,q,ix)
        result['CI']['block'+str(block)]={
            name:[float(z) for z in np.quantile(saved[:,j],[.025,.975])]
            for j,name in enumerate(('soft_nll','soft_brier','soft_ece'))}
    return result


def hb2_calibration(a:dict,*,n_boot:int=N_BOOT)->dict:
    groups=_per_psg_indices(a)
    q=a['q']
    out={'models':{},'protocol':{'source_temp_bounds':[MIN_TEMP,MAX_TEMP],
         'HMC_temp_fit':'hard_NLL_HMC_validation','PSGIPA_LOPO_params':5,
         'PSGIPA_LOPO_fit':'4 PSG soft_NLL; heldout PSG never used',
         'network_weights_frozen':True,'bootstrap_does_not_refit_calibration':True}}
    for model in ('M2','M1'):
        raw=a['probs'][model]
        logit=a['logits'][model]
        val=a['val']
        fitted=fit_temperature(val[model+'_logits'],val['labels'])
        source=apply_calibration(logit,fitted['T'])
        calibrated=np.empty_like(raw)
        folds=[]
        for j,hold in enumerate(groups):
            train=np.concatenate([arr for k,arr in enumerate(groups) if j!=k])
            if np.intersect1d(train,hold).size:raise RuntimeError('T09_HB2_LOPO_LEAKAGE')
            opt=fit_lopo_calibration(logit[train],q[train])
            calibrated[hold]=apply_calibration(logit[hold],opt['T'],opt['b'])
            folds.append({'heldout':a['psg_names'][j],**opt,'n_heldout':len(hold),
                          'fit_psg':[name for k,name in enumerate(a['psg_names']) if k!=j]})
        methods={'a_raw':raw,'b_source_temperature':source,'c_target_lopo':calibrated}
        overall={name:metric_summary(p,q) for name,p in methods.items()}
        by_psg={name:{m:metric_summary(p[idx],q[idx]) for m,p in methods.items()}
                for name,idx in zip(a['psg_names'],groups)}
        improve={'c_better_than_a':int(sum(by_psg[name]['c_target_lopo']['soft_nll']<by_psg[name]['a_raw']['soft_nll']
                                        for name in a['psg_names'])),
                 'c_better_than_b':int(sum(by_psg[name]['c_target_lopo']['soft_nll']<by_psg[name]['b_source_temperature']['soft_nll']
                                        for name in a['psg_names']))}
        comparisons={}
        for key,ref in [('c_minus_a','a_raw'),('c_minus_b','b_source_temperature')]:
            comparisons[key]=bootstrap_calibration_delta(a,calibrated,methods[ref],q,n_boot=n_boot)
        out['models'][model]={'source_temperature':fitted,'target_lopo_folds':folds,
                              'overall':overall,'per_psg':by_psg,'improvement_counts':improve,
                              'comparisons':comparisons}
    return out


def hb4(a:dict, *,n_boot:int=N_BOOT)->dict:
    s7=a['s7']; m=a['majority']; auto=a['v']['a']
    out={'n_S7':int(s7.sum()),'models':{},'def':'P(predicted_manual_majority)-P(predicted_auto) on S7'}
    for model in ('M2','M1'):
        yp=a['probs'][model].argmax(axis=1)
        dm=(yp==m).astype(float)-(yp==auto).astype(float)
        valid=s7
        entry={'estimate':float(dm[valid].mean()),
               'p_argmax_manual':float((yp[valid]==m[valid]).mean()),
               'p_argmax_auto':float((yp[valid]==auto[valid]).mean()),
               'p_neither':float(((yp[valid]!=m[valid])&(yp[valid]!=auto[valid])).mean()),
               'per_psg':{name:{'n_S7':int(np.sum(s7[ix])),
                                'estimate':float(dm[ix][s7[ix]].mean()) if np.any(s7[ix]) else None}
                          for name,ix in zip(a['psg_names'],_per_psg_indices(a))}}
        def stat(ix):
            ok=s7[ix]
            return float(dm[ix][ok].mean()) if ok.any() else float('nan')
        for block in BLOCKS:
            entry['bootstrap_block'+str(block)]=_bootstrap_ci_stat(a,stat,n_boot=n_boot,block=block)
        out['models'][model]=entry
    return out


def run_partB(a:dict, *, n_boot:int=N_BOOT, blocks:tuple[int,...]=BLOCKS)->dict:
    if set(blocks)!=set(BLOCKS):raise ValueError('T09_WRONG_BOOTSTRAP_BLOCK_SENSITIVITIES')
    t0=time.perf_counter()
    entropy={name:compute_model_entropy(p) for name,p in a['probs'].items()}
    results={'task':'P10-T09', 'source':'frozen T06/T07/T08 epoch prediction artifacts',
             'seed':SEED,'bootstrap':{'B':n_boot,'block_lengths':list(blocks),
              'method':'2-stage PSG resampling + circular moving blocks; source epoch order'},
             'G6_director_amendment':{'G6a':a['matching']['g6a'],'G6b':a['matching']['g6b'],
              'Part_B_allowed':True,'model_below_human_range':True,'M3_not_activated':True},
             'sample':a['matching'], 'network_training':False,
             'checkpoints_unchanged':True,'psgipa_network_training_examples':0,
             'models_order':['M2','M1','M0']}
    results['HB3']={}
    results['S4']={}
    results['descriptive_H_model_vs_H_man']={}
    for name in ('M2','M1','M0'):
        results['HB3'][name]=fisher_results(a,a['deltaH'],entropy[name])
        results['S4'][name]=fisher_results(a,a['deltaH'],entropy[name],partial_control=a['hman'])
        results['descriptive_H_model_vs_H_man'][name]=fisher_results(a,a['hman'],entropy[name])
    results['Holm']=holm_primary(a['t07'],results['HB3']['M2'])
    # HB1/HB2/HB4 use full preregistered 10,000 two-stage bootstrap replicates.
    print('T09_COMPUTE=HB1_LOPO_AND_BOOTSTRAP',flush=True)
    results['HB1']=lopo_auc(a,entropy,n_boot=n_boot)
    print('T09_COMPUTE=HB2_CALIBRATION_AND_BOOTSTRAP',flush=True)
    results['HB2']=hb2_calibration(a,n_boot=n_boot)
    print('T09_COMPUTE=HB4_S7_AND_BOOTSTRAP',flush=True)
    results['HB4']=hb4(a,n_boot=n_boot)
    # Correlation CI using two-stage bootstrap. The DL normal CI remains primary.
    for name in ('M2','M1','M0'):
        print(f'T09_COMPUTE=FISHER_BOOTSTRAP_HB3_{name}',flush=True)
        results['HB3'][name]['two_stage_bootstrap_CI']=bootstrap_fisher_sensitivity(a,a['deltaH'],entropy[name],None,n_boot=n_boot,blocks=blocks)
        print(f'T09_COMPUTE=FISHER_BOOTSTRAP_S4_{name}',flush=True)
        results['S4'][name]['two_stage_bootstrap_CI']=bootstrap_fisher_sensitivity(a,a['deltaH'],entropy[name],a['hman'],n_boot=n_boot,blocks=blocks)
    t08=a['t08']
    results['model_descriptive_from_T08']={
        'HMC_test':{name:t08['hmc_test'][name] for name in ('M1','M2')},
        'PSGIPA':{name:t08['psgipa'][name] for name in ('M1','M2')},
        'training':{name:{k:t08['freeze_train'][name].get(k) for k in
                   ('n_params','in_channels','best_epoch','best_val_kappa','epochs_run','train_wall_s')}
                   for name in ('M1','M2')},
        'HMC_split':t08['hmc_split_summary'],
        'check_f4_integrity':'T08_FROZEN_EXTRACT_CHECKED_MAX_ABS_DIFF_LE_1E_6',
        'extended_patient_header_overlap': 'CHECK_T08_REAL_PREFLIGHT_LOG_NOT_AVAILABLE_IN_METRICS_JSON'}
    results['frozen_artifact_sha256']={key:file_sha256(p) for key,p in a['file_paths'].items()}
    results['wall_s']=float(time.perf_counter()-t0)
    results['limitations']=[
        'Five PSG only; DL random-effects normal CI and p rely on asymptotic approximation.',
        'G6a PASS, G6b FAIL: M2 model kappa below human LOO range, report for all Part B claims.',
        'Model entropy is not a ground-truth measure of intrinsic physiological ambiguity.',
        'Partial rank adjustment for manual entropy reduces mathematical coupling but does not establish causality.',
        'LOPO calibration uses manual PSG-IPA soft labels on other PSGs only, never the held-out PSG.',
        'Block bootstrap CIs resample fixed out-of-fold predictions, NOT model re-fitting.',
        'Temporal neighbors missing from T07 eligible set are not imputed.',
        'Unweighted CNN and one seed limit model variability assessment.'
    ]
    return results


def save_report_no_overwrite(path:Path,result:dict)->str:
    if path.exists():raise FileExistsError('T09_REPORT_EXISTS_REFUSE_RERUN')
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,prefix='.t09-',suffix='.json',
                                     encoding='utf8',delete=False) as tmp:
        tmp_path=Path(tmp.name)
        json.dump(result,tmp,ensure_ascii=False,indent=2,allow_nan=False)
        tmp.flush();os.fsync(tmp.fileno())
    try:
        # Atomic no-replace hardlink, fallback exclusive-copy on FAT/exotic FS.
        try:os.link(tmp_path,path)
        except OSError:
            with tmp_path.open('rb') as src,path.open('xb') as dst:
                for part in iter(lambda:src.read(1024*1024),b''):
                    dst.write(part)
                dst.flush();os.fsync(dst.fileno())
    finally:
        tmp_path.unlink(missing_ok=True)
    return file_sha256(path)
