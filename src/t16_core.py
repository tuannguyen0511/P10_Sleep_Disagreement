"""Data loading, epoch sets and the two-stage bootstrap shared by analysis_t16.py and analysis_t17.py.

Reads the PSG-IPA .txt annotation exports; replays the T07 value of Delta f in S7 as a check.
"""
import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon

STAGE = {'Sleep stage W': 0, 'Sleep stage N1': 1, 'Sleep stage N2': 2, 'Sleep stage N3': 3, 'Sleep stage R': 4}
NAME = ['W', 'N1', 'N2', 'N3', 'REM']
RECS = ['SN1', 'SN2', 'SN3', 'SN4', 'SN5']
PAIR = [(2, 3), (0, 1), (1, 2), (1, 4), (2, 4), (0, 4)]
B, NULL_B, SEED = 10000, 2000, 42
WORKERS, DRAWS = 4, {}


def read(path):
    ev = []
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines()[1:]:
        p = [x.strip() for x in line.split(',')]
        if len(p) > 4 and p[4].startswith('Sleep stage'):
            ev.append((int(round(float(p[2]) / 30)), STAGE.get(p[4], -1)))
    out = np.full(max(e for e, _ in ev) + 1, -1)
    for e, s in ev:
        out[e] = s
    return out


def red(k):
    return '<10' if 0 < k < 10 else int(k)              # counts of 1 to 9 are not published


def counts(v):
    return np.stack([(v == k).sum(1) for k in range(5)], 1)


def majority(c):
    top = c.max(1)
    return np.where((c == top[:, None]).sum(1) > 1, -1, c.argmax(1)), top


def kappa(a, b):
    q = (a >= 0) & (b >= 0)
    cm = np.zeros((5, 5)); np.add.at(cm, (a[q], b[q]), 1); t = cm.sum()
    po, pe = np.trace(cm) / t, (cm.sum(0) * cm.sum(1)).sum() / t ** 2
    return (po - pe) / (1 - pe)


def signed_rank(x):
    """Hodges-Lehmann estimate, exact 95% CI and exact two-sided p."""
    x = np.asarray(x, float)
    w = np.sort([(a + b) / 2 for a, b in combinations_with_replacement(x, 2)])
    f = np.ones(1)
    for i in range(1, len(x) + 1):
        f = np.convolve(f, np.r_[1, np.zeros(i - 1), 1])
    q = np.searchsorted(np.cumsum(f / f.sum()), 0.025, side='right')
    return {'values': x.tolist(), 'n_positive': int((x > 0).sum()), 'HL': float(np.median(w)),
            'CI': [float(w[q - 1]), float(w[len(w) - q])], 'p': float(wilcoxon(x, method='exact').pvalue)}


ap = argparse.ArgumentParser()
for a in ('raw', 'root', 'out'):
    ap.add_argument('--' + a, required=True, type=Path)
arg = ap.parse_args()
arg.out.mkdir(parents=True, exist_ok=False)

rec, ep, A, M, S = [], [], [], [], []
for i, r in enumerate(RECS):
    d = arg.raw / 'Annotations'
    a = read(d / 'auto' / f'{r}_SleepStages_auto.txt')
    rec += [i] * len(a); ep += list(range(len(a))); A.append(a)
    for out, s in ((M, 'manual'), (S, 'semiauto')):
        out.append(np.stack([read(d / s / f'{r}_SleepStages_{s}_scorer{k}.txt') for k in range(1, 13)], 1))
rec, ep, A, M, S = np.array(rec), np.array(ep), np.concatenate(A), np.vstack(M), np.vstack(S)
keep = ((M >= 0).sum(1) >= 10) & ((S >= 0).sum(1) >= 10) & (A >= 0)
rec, ep, A, M, S = rec[keep], ep[keep], A[keep], M[keep], S[keep]
n, I, AA = len(A), np.arange(keep.sum()), A[:, None]
ok = (M >= 0) & (S >= 0)
CM, CS = counts(M), counts(S)
fm, fs = CM / CM.sum(1, keepdims=True), CS / CS.sum(1, keepdims=True)
m, mv = majority(CM)
S7 = (m >= 0) & (m != A) & (mv >= 7)
unan = (mv == 12) & (m != A)
assert n == 5111 and S7.sum() == 494 and abs((fs - fm)[I, A][S7].mean() - 0.2090080971659919) < 1e-9, 'T07_REPLAY_FAIL'
peer, pv = np.zeros_like(M), np.zeros_like(M)          # majority of the other 11 manual labels
for k in range(12):
    peer[:, k], pv[:, k] = majority(counts(np.delete(M, k, 1)))
same_file = np.zeros((n, 12), bool); same_file[rec == 0, 3] = True


def boot(cols, fun, block=10):
    """Two-stage bootstrap (recordings, then circular blocks) of a statistic of column sums."""
    X = np.column_stack(cols).astype(float); parts = []
    for r in range(5):
        x = X[rec == r]; c = np.vstack([np.zeros(X.shape[1]), np.cumsum(np.vstack([x, x[:block]]), 0)]); s = np.arange(len(x))
        parts.append((c[s + block] - c[s], int(np.ceil(len(x) / block))))
    if block not in DRAWS:                               # the same resamples for every statistic
        rng = np.random.default_rng(SEED)
        DRAWS[block] = [[(r, rng.integers(0, len(parts[r][0]), parts[r][1])) for r in rng.integers(0, 5, 5)] for _ in range(B)]
    draws = DRAWS[block]

    def run(chunk):
        return [fun(sum(parts[r][0][k].sum(0) for r, k in d)) for d in chunk]
    k = WORKERS if X.shape[1] > 100 else 1               # threads only help with wide arrays
    with ThreadPoolExecutor(k) as ex:
        out = [v for c in ex.map(run, [draws[i::k] for i in range(k)]) for v in c]
    return np.nanpercentile(np.array(out), [2.5, 97.5], axis=0)


def ratio(z):
    return z[0] / z[1] if z[1] else np.nan


def shift(sel, target=AA, blocks=(10,), scorers=False):
    a, b = (M == target) & sel, (S == target) & sel; den = sel.sum(1); num = b.sum(1) - a.sum(1).astype(int)
    out = {'epochs': red((den > 0).sum()), 'pairs': red(den.sum()), 'manual': a.sum() / den.sum(), 'assisted': b.sum() / den.sum(),
           'change': num.sum() / den.sum(), 'CI': boot([num, den], ratio).tolist(),
           'per_recording': [float(num[rec == r].sum() / den[rec == r].sum()) if den[rec == r].sum() else None for r in range(5)]}
    for bl in blocks[1:]:
        out[f'CI_block{bl}'] = boot([num, den], ratio, bl).tolist()
    if scorers:
        out['per_scorer'] = signed_rank([(b[:, k].sum() - int(a[:, k].sum())) / sel[:, k].sum() for k in range(12)])
    return out


def plain(o):
    if isinstance(o, dict):
        return {str(k): plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [plain(v) for v in o]
    return o.item() if isinstance(o, np.generic) else o
