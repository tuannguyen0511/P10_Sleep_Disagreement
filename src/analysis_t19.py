"""P10-T19 (post hoc): how much each assisted scoring was edited, and slow-wave matching for N2/N3.

Specified on 2026-12-25 after an independent review of manuscript v2.1, with all earlier results known.
The 3% limit comes from that review; the 5% limit was fixed before this script was first run.
No model is trained or run.

  python -B src/analysis_t19.py --raw <PSG-IPA/Sleep_stages> --root <workspace> --out <new folder>

Y1  share of labels that differ from the automatic hypnogram, by scorer and recording, manual and assisted session
Y2  shift with the own vote left out, matched contrast (T17) and kappa changes (T18) without the files that
    changed at most 3% (and 5%) of the displayed labels; the pair is dropped from both sessions
Y3  matched contrast for N2/N3 with epochs also matched on the share of the epoch covered by slow waves
    (F4-M1; 0.5 to 2 Hz, more than 75 uV peak to peak), measured from the signal
"""
from scipy.signal import butter, sosfiltfilt
from t16_core import *

R = {'task': 'P10-T19', 'post_hoc': True, 'bootstrap': B, 'seed': SEED}
part = rec * 1  # recording index per epoch

# ---------------------------------------------------------------- Y1
ed, dm, nn = (np.full((12, 5), np.nan) for _ in range(3))
for r in range(5):
    for k in range(12):
        q = (rec == r) & ok[:, k]; nn[k, r] = q.sum()
        ed[k, r], dm[k, r] = (S[q, k] != A[q]).mean(), (M[q, k] != A[q]).mean()
pub = lambda v, c: [[('<' + format(10 / c[k, r], '.3f')) if 0 < v[k, r] * c[k, r] < 9.5 else float(v[k, r]) for r in range(5)] for k in range(12)]
tot = lambda X: [float(((X != AA) & ok)[:, k].sum() / ok[:, k].sum()) for k in range(12)]
R['Y1'] = {'edited_share': pub(ed, nn), 'manual_difference': pub(dm, nn), 'edited_share_all': tot(S), 'manual_difference_all': tot(M),
           'files_at_most_3pct': [f'{RECS[r]}/scorer {k + 1}' for k in range(12) for r in range(5) if ed[k, r] <= .03],
           'files_at_most_5pct': [f'{RECS[r]}/scorer {k + 1}' for k in range(12) for r in range(5) if ed[k, r] <= .05]}
low = {t: np.stack([(ed[k] <= v)[rec] for k in range(12)], 1) for t, v in (('at_most_3pct', .03), ('at_most_5pct', .05))}

# ---------------------------------------------------------------- matched contrast, as in T17
EPO, OWN, STG, PB, PO, HIT, SHOWN, WHO = range(8)


def table(first, second, others, drop=None):
    c = counts(others); mj, top = majority(c); out = []
    v = (first >= 0) & (second >= 0) & (True if drop is None else ~drop)
    for b in range(5):
        e = np.where(v & (first != b) & (mj >= 0) & (mj != b) & (top >= 7))[0]
        out.append(np.stack([e, first[e], np.full(len(e), b), c[e, b], c[e, first[e]], second[e] == b, A[e] == b], 1))
    return np.concatenate(out).astype(int)


def contrast(T, extra=(), raw=False):
    x = T[:, SHOWN]; st = np.unique(np.stack([T[:, OWN], T[:, STG], T[:, PB], *extra], 1), axis=0, return_inverse=True)[1].ravel()
    n1, n0 = (np.bincount(st, x == v, st.max() + 1) for v in (1, 0)); g = (n1 > 0) & (n0 > 0); u = np.cumsum(g) - 1; q = g[st]
    st, x, y, e = u[st[q]], x[q], T[q, HIT], T[q, EPO]; cols = np.zeros((n, 4 * int(g.sum())))
    for m_, val in enumerate((x, x * y, 1 - x, (1 - x) * y)):
        np.add.at(cols, (e, 4 * st + m_), val)

    def fun(z, full=False):
        a, ay, b, by = z[0::4], z[1::4], z[2::4], z[3::4]; h = (a > 0) & (b > 0); s_ = a[h].sum()
        if not s_:
            return (np.nan, np.nan) if full else np.nan
        p1, p0 = ay[h].sum() / s_, (by[h] / b[h] * a[h]).sum() / s_
        return (p1, p0) if full else p1 - p0
    if raw:
        return cols, fun
    p1, p0 = fun(cols.sum(0), True)
    return {'exposed_pairs': red(T[:, SHOWN].sum()), 'matched': red(x.sum()), 'rate_shown': p1, 'rate_not_shown': p0, 'difference': p1 - p0, 'CI': boot([cols], fun).tolist()}


def excess(a, b):
    (x, f), (y, g) = (contrast(*v, raw=True) for v in (a, b)); k = x.shape[1]
    return {'difference': f(x.sum(0)) - g(y.sum(0)), 'CI': boot([x, y], lambda z: f(z[:k]) - g(z[k:])).tolist()}


who = lambda t_, k: np.c_[t_, np.full(len(t_), k)]
T = np.concatenate([who(table(M[:, k], S[:, k], np.delete(M, k, 1), same_file[:, k]), k) for k in range(12)])
N_ = np.concatenate([who(table(M[:, k], M[:, j], np.delete(M, [k, j], 1)), k) for k in range(12) for j in range(12) if j != k])

# ---------------------------------------------------------------- Y2
dep = (peer >= 0) & (peer != AA) & ok & (pv >= 7)


def kap_cells(ref, H, use):
    c = np.zeros((n, 300)); e, k = np.where(use); c[e, 25 * k + 5 * ref[e] + H[e, k]] = 1; return c


def kap(z):
    t = z.reshape(12, 5, 5); N = t.sum((1, 2)); g = N > 0; t, N = t[g], N[g]
    po, pe = np.trace(t, axis1=1, axis2=2) / N, (t.sum(1) * t.sum(2)).sum(1) / N ** 2; return ((po - pe) / (1 - pe)).mean()


z = np.load(arg.root / 'cache' / 't11/t11_yasa_m3_dual.npz'); d = {(str(p)[:3], int(e)): i for i, (p, e) in enumerate(zip(z['psg_id'], z['epoch_idx']))}
M3 = z['probs_main'][[d[(RECS[r], int(e))] for r, e in zip(rec, ep)]].argmax(1)
R['Y2'] = {}
for t, q in {'reported': same_file, **low}.items():
    keep_T, keep_N = ~q[T[:, EPO], T[:, WHO]], ~q[N_[:, EPO], N_[:, WHO]]
    use = ok & ~q; w = [kap_cells(ref, H, use) for ref in (A, M3) for H in (M, S)]
    f = lambda v: (kap(v[300:600]) - kap(v[:300])) - (kap(v[900:]) - kap(v[600:900]))
    s_ = [v.sum(0) for v in w]
    R['Y2'][t] = {'own_vote_left_out': shift(dep & ~q, scorers=True), 'excess': excess((T[keep_T],), (N_[keep_N],)),
                  'kappa_displayed': [kap(s_[0]), kap(s_[1])], 'kappa_M3': [kap(s_[2]), kap(s_[3])],
                  'displayed_minus_M3': f(np.concatenate(s_)), 'displayed_minus_M3_CI': boot(w, f).tolist()}

# ---------------------------------------------------------------- Y3
def slow_wave_share(path, n_ep):
    """Share of each 30-s epoch covered by waves of 0.5 to 2 Hz with more than 75 uV peak to peak (F4-M1)."""
    raw = path.read_bytes(); ns = int(raw[252:256]); nr = int(raw[236:244]); h = raw[256:256 * (ns + 1)]
    col = lambda o, w: [h[ns * o + i * w:ns * o + (i + 1) * w].decode('latin1').strip() for i in range(ns)]
    lab, pmin, pmax, dmin, dmax, spr = col(0, 16), col(104, 8), col(112, 8), col(120, 8), col(128, 8), col(216, 8)
    i = lab.index('EEG F4-M1'); spr = [int(v) for v in spr]; fs = spr[i]; off = sum(spr[:i])
    x = np.frombuffer(raw, '<i2', offset=256 * (ns + 1)).reshape(nr, sum(spr))[:, off:off + fs].ravel().astype(float)
    x = (x - float(dmin[i])) * (float(pmax[i]) - float(pmin[i])) / (float(dmax[i]) - float(dmin[i])) + float(pmin[i])
    y = sosfiltfilt(butter(2, (.3, 4), 'band', fs=fs, output='sos'), x)
    up = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]; cover = np.zeros(len(y))
    for a, b in zip(up[:-1], up[1:]):                   # one wave: between two upward zero crossings
        if .5 * fs <= b - a <= 2 * fs and np.ptp(y[a:b]) > 75:
            cover[a:b] = 1
    m_ = min(n_ep, len(y) // (30 * fs)); out = np.full(n_ep, np.nan); out[:m_] = cover[:m_ * 30 * fs].reshape(m_, -1).mean(1); return out


sw = np.full(n, np.nan)
for r in range(5):
    q = rec == r; sw[q] = slow_wave_share(arg.raw / 'PSG' / f'{RECS[r]}_SleepStages.edf', ep[q].max() + 1)[ep[q]]
assert np.isfinite(sw).all()
edges = [.05, .1, .15, .2, .25, .3, .4, .5]; b_ = np.digitize(sw, edges)
nrem = np.isin(m, (2, 3)); from scipy.stats import spearmanr
Y3 = R['Y3'] = {'definition': 'F4-M1, band-pass 0.3-4 Hz, waves of 0.5-2 s between upward zero crossings, >75 uV peak to peak', 'bin_edges': edges,
                'median_by_manual_majority': {NAME[s]: float(np.median(sw[m == s])) for s in range(5)},
                'spearman_with_manual_N3_share_in_N2_N3': float(spearmanr(sw[nrem], fm[nrem, 3]).statistic),
                'N2_majority_median_displayed_N3_vs_not': [float(np.median(sw[(m == 2) & (A == 3)])), float(np.median(sw[(m == 2) & (A != 3)]))]}
for a, b in ((2, 3), (3, 2)):
    tq, nq = (t_[(t_[:, OWN] == a) & (t_[:, STG] == b)] for t_ in (T, N_)); o = Y3[f'{NAME[a]}->{NAME[b]}'] = {}
    for t, ex in (('base', lambda t_: ()), ('slow_wave_matched', lambda t_: (b_[t_[:, EPO]],))):
        o[t] = {'assisted': contrast(tq, ex(tq)), 'manual': contrast(nq, ex(nq)), 'excess': excess((tq, ex(tq)), (nq, ex(nq)))}
R = plain(R)
(arg.out / 't19_results.json').write_text(json.dumps(R, indent=1), encoding='utf-8')
print('T19_DONE')
