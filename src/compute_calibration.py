"""P10-T04: confidence-binned hard-ECE and class-average soft-ECE (10 bins)."""
from __future__ import annotations
import numpy as np


def _probs(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p,dtype=np.float64)
    if p.ndim!=2 or p.shape[1]!=5 or not len(p) or not np.isfinite(p).all():
        raise ValueError('INVALID_PROBABILITY_MATRIX')
    if np.any(p < -1e-7) or np.any(p > 1+1e-7) or not np.allclose(p.sum(1),1,rtol=0,atol=2e-5):
        raise ValueError('PROBABILITY_ROWS_INVALID')
    return np.clip(p,0,1)


def _binned_ece(conf: np.ndarray, observed: np.ndarray, n_bins: int) -> float:
    if not (isinstance(n_bins,int) and n_bins>1):
        raise ValueError('INVALID_BIN_COUNT')
    if conf.shape != observed.shape or not len(conf) or not np.isfinite(observed).all():
        raise ValueError('CALIBRATION_LENGTH_OR_NAN_INVALID')
    bins = np.minimum((conf*n_bins).astype(np.int64), n_bins-1)
    out = 0.
    for b in range(n_bins):
        mask = bins==b
        if mask.any():
            out += float(mask.mean())*abs(float(conf[mask].mean())-float(observed[mask].mean()))
    return float(out)


def compute_hard_ece(probs: np.ndarray, labels_hard: np.ndarray, n_bins: int=10) -> float:
    p = _probs(probs)
    y = np.asarray(labels_hard)
    if y.shape!=(len(p),) or np.any((y<0)|(y>4)):
        raise ValueError('HARD_ECE_LABEL_SHAPE_OR_RANGE_INVALID')
    c = p.max(1)
    acc = (p.argmax(1)==y).astype(np.float64)
    return _binned_ece(c,acc,n_bins)


def compute_soft_ece(probs: np.ndarray, labels_soft: np.ndarray, n_bins: int=10) -> float:
    p = _probs(probs)
    q = np.asarray(labels_soft,dtype=np.float64)
    if q.shape!=p.shape or not np.isfinite(q).all() or np.any(q<0) or np.any(q>1):
        raise ValueError('SOFT_ECE_TARGET_INVALID')
    if not np.allclose(q.sum(1),1.,rtol=0,atol=2e-5):
        raise ValueError('SOFT_ECE_TARGET_ROW_SUM_INVALID')
    return float(np.mean([_binned_ece(p[:,k],q[:,k],n_bins) for k in range(5)]))


def compute_model_entropy(probs: np.ndarray) -> np.ndarray:
    p = _probs(probs)
    return (-np.sum(p*np.log2(np.maximum(p,1e-15)),axis=1)).astype(np.float64)


def reliability_data(probs: np.ndarray, labels_soft: np.ndarray, n_bins: int=10) -> dict:
    p = _probs(probs); q = np.asarray(labels_soft,dtype=np.float64)
    if q.shape != p.shape or not np.allclose(q.sum(1),1,atol=2e-5):
        raise ValueError('RELIABILITY_TARGET_SHAPE_INVALID')
    rows = []
    for k in range(5):
        ids = np.minimum((p[:,k]*n_bins).astype(np.int64), n_bins-1)
        bins = []
        for b in range(n_bins):
            mask = ids==b
            bins.append({'bin':b,'count':int(mask.sum()),
                         'mean_prediction':float(p[mask,k].mean()) if mask.any() else None,
                         'mean_expert_fraction':float(q[mask,k].mean()) if mask.any() else None})
        rows.append(bins)
    return {'classes':['W','N1','N2','N3','REM'],'bins_by_class':rows}
