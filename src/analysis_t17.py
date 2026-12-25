"""P10-T17 (post hoc): matched contrast between displayed and undisplayed stages.

Specified on 2026-12-24 after a second (simulated) review of manuscript v1.8. No model is trained or run.

  python -B src/analysis_t17.py --raw <PSG-IPA/Sleep_stages> --root <workspace> --out <new folder>

Assisted session: how often does a scorer adopt stage b when b is displayed and when it is not, for the
same own manual label and the same number of peer votes for b? Manual session: the same contrast with
another scorer's manual label as the outcome, before anybody had seen the display. The second value
measures what the automatic label tells about scorers without being shown; the excess of the first over
the second is attributed to the assisted session.
"""
from t16_core import *

R = {'task': 'P10-T17', 'post_hoc': True, 'n_epochs': n, 'bootstrap': B, 'seed': SEED}
# One row per scorer, epoch and stage b other than the scorer's own manual label.
BIN = [.02, .1, .25, .5, .75]
prob = {}
for t, f, key in (('M3', 't11/t11_yasa_m3_dual.npz', 'probs_main'), ('M2', 't08_pred_psgipa.npz', 'M2_probs'), ('M1', 't08_pred_psgipa.npz', 'M1_probs')):
    z = np.load(arg.root / 'cache' / f); d = {(str(p)[:3], int(e)): i for i, (p, e) in enumerate(zip(z['psg_id'], z['epoch_idx']))}
    prob[t] = z[key][[d[(RECS[r], int(e))] for r, e in zip(rec, ep)]]


def table(first, second, others, drop=None):
    """Rows for own label `first`, outcome `second`, reference votes `others`."""
    c = counts(others); mj, top = majority(c); out = []
    v = (first >= 0) & (second >= 0) & (True if drop is None else ~drop)
    for b in range(5):
        e = np.where(v & (first != b) & (mj >= 0) & (mj != b) & (top >= 7))[0]
        out.append(np.stack([e, first[e], np.full(len(e), b), c[e, b], c[e, first[e]], second[e] == b, A[e] == b, A[e] == first[e], mj[e]], 1))
    return np.concatenate(out).astype(int)


EPO, OWN, STG, PB, PO, HIT, SHOWN, CONF, PMAJ, WHO = range(10)


def contrast(T, exposure, strata, ci=True, raw=False):
    """Exposed minus stratum-matched unexposed rate, weighted to the exposed rows."""
    st = np.unique(np.stack(strata, 1), axis=0, return_inverse=True)[1].ravel()
    n1, n0 = (np.bincount(st, exposure == v, st.max() + 1) for v in (1, 0))
    g = (n1 > 0) & (n0 > 0); u = np.cumsum(g) - 1; q = g[st]; st, x, y, e = u[st[q]], exposure[q], T[q, HIT], T[q, EPO]; k = int(g.sum())
    cols = np.zeros((n, 4 * k))
    for m_, val in enumerate((x, x * y, 1 - x, (1 - x) * y)):
        np.add.at(cols, (e, 4 * st + m_), val)

    def fun(z, full=False):
        a, ay, b, by = z[0::4], z[1::4], z[2::4], z[3::4]; h = (a > 0) & (b > 0); s_ = a[h].sum()
        if not s_:
            return np.nan
        p1, p0 = ay[h].sum() / s_, (by[h] / b[h] * a[h]).sum() / s_
        return (p1, p0) if full else p1 - p0
    if raw:
        return cols, fun
    p1, p0 = fun(cols.sum(0), True)
    o = {'exposed_pairs': int(exposure.sum()), 'matched': int(x.sum()), 'rate_exposed': p1, 'rate_unexposed': p0, 'difference': p1 - p0}
    if ci:
        o['CI'] = boot([cols], fun).tolist()
    return o


def excess(a, b, ci=True):
    """Contrast a minus contrast b, resampled together."""
    (x, f), (y, g) = (contrast(*v, raw=True) for v in (a, b)); k = x.shape[1]
    o = {'difference': f(x.sum(0)) - g(y.sum(0))}
    if ci:
        o['CI'] = boot([x, y], lambda z: f(z[:k]) - g(z[k:])).tolist()
    return o


T = np.concatenate([np.c_[t_, np.full(len(t_), k)] for k in range(12) for t_ in [table(M[:, k], S[:, k], np.delete(M, k, 1), same_file[:, k])]])
base = lambda t_: [t_[:, OWN], t_[:, STG], t_[:, PB]]
bins = lambda t_, m_: np.digitize(prob[m_][t_[:, EPO], t_[:, STG]], BIN)
hid = lambda t_, m_: (prob[m_].argmax(1)[t_[:, EPO]] == t_[:, STG]).astype(int)
D = R['contrast'] = {'displayed': contrast(T, T[:, SHOWN], base(T))}
D['displayed']['per_recording'] = [contrast(T[q], T[q, SHOWN], base(T[q]), False)['difference'] for r in range(5) for q in [rec[T[:, EPO]] == r]]
D['displayed']['per_scorer'] = signed_rank([contrast(T[q], T[q, SHOWN], base(T[q]), False)['difference'] for k in range(12) for q in [T[:, WHO] == k]])
q = ~np.isin(T[:, WHO], [1, 6, 9]); D['displayed_without_scorers_2_7_10'] = contrast(T[q], T[q, SHOWN], base(T[q]))
D['displayed_extra_strata'] = {'votes_for_own_label': contrast(T, T[:, SHOWN], base(T) + [T[:, PO]]), 'recording': contrast(T, T[:, SHOWN], base(T) + [rec[T[:, EPO]]]),
    'scorer': contrast(T, T[:, SHOWN], base(T) + [T[:, WHO]]), 'M3_probability': contrast(T, T[:, SHOWN], base(T) + [bins(T, 'M3')]),
    'M3_and_M2_probability': contrast(T, T[:, SHOWN], base(T) + [bins(T, 'M3'), bins(T, 'M2')])}
q = (T[:, SHOWN] == 1) | (T[:, CONF] == 1); D['displayed_against_own_label_displayed'] = contrast(T[q], T[q, SHOWN], base(T[q]))
for a, b in ((2, 3), (3, 2), (0, 1), (1, 2)):
    q = (T[:, OWN] == a) & (T[:, STG] == b); D[f'displayed_{NAME[a]}_to_{NAME[b]}'] = contrast(T[q], T[q, SHOWN], base(T[q]))
U = T[T[:, SHOWN] == 0]
for m_ in prob:
    D[f'undisplayed_{m_}'] = contrast(U, hid(U, m_), base(U))
# Manual session: another scorer's manual label stands in for the second labelling; nobody had seen the display.
N_ = np.concatenate([np.c_[t_, np.full(len(t_), k)] for k in range(12) for j in range(12) if j != k for t_ in [table(M[:, k], M[:, j], np.delete(M, [k, j], 1))]])
arm = lambda t_, extra=(): (t_, t_[:, SHOWN], base(t_) + list(extra))
D['manual_session'] = contrast(*arm(N_))
D['manual_session_M3_probability'] = contrast(*arm(N_, [bins(N_, 'M3')]))
E9 = D['assisted_minus_manual_session'] = excess(arm(T), arm(N_))
E9['per_recording'] = [excess(arm(T[rec[T[:, EPO]] == r]), arm(N_[rec[N_[:, EPO]] == r]), False)['difference'] for r in range(5)]
E9['per_scorer'] = signed_rank([excess(arm(T[T[:, WHO] == k]), arm(N_[N_[:, WHO] == k]), False)['difference'] for k in range(12)])
E9['M3_probability'] = excess(arm(T, [bins(T, 'M3')]), arm(N_, [bins(N_, 'M3')]))
keep_ = [~np.isin(t_[:, WHO], [1, 6, 9]) for t_ in (T, N_)]
E9['without_scorers_2_7_10'] = excess(arm(T[keep_[0]]), arm(N_[keep_[1]]))
for a, b in ((2, 3), (3, 2), (0, 1), (1, 2)):
    qa, qb = ((t_[:, OWN] == a) & (t_[:, STG] == b) for t_ in (T, N_))
    D[f'manual_session_{NAME[a]}_to_{NAME[b]}'] = contrast(*arm(N_[qb]), ci=False)
    E9[f'{NAME[a]}_to_{NAME[b]}'] = excess(arm(T[qa]), arm(N_[qb]))
V_ = N_[N_[:, SHOWN] == 0]
for m_ in prob:
    D[f'manual_session_{m_}'] = contrast(V_, hid(V_, m_), base(V_), ci=False)

R = plain(R)
(arg.out / 't17_results.json').write_text(json.dumps(R, indent=1), encoding='utf-8')
print('T17_DONE')
