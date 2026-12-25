"""P10-T18 (post hoc, descriptive): validation measures of Rault et al. 2023 on PSG-IPA.

Specified on 2026-12-25, after all earlier results were known. No model is trained or run.

  python -B src/analysis_t18.py --raw <PSG-IPA/Sleep_stages> --root <workspace> --out <new folder>

X1  Automatic label against each scorer, manual and assisted session, between lights off and lights on:
    total sleep time, sensitivity and specificity for sleep, detection of sleep episodes longer than 10 min
    (onset and end within 1.5 min; Rault et al., Neurophysiol Clin 2023;53:102856).
X2  Agreement (kappa and proportion) of each scorer with the displayed algorithm and with three models that
    were never displayed, manual and assisted session. The same scorers and epochs enter every column.
The assisted SN1 file of scorer 4 (identical to the automatic file) is left out of both sessions.
"""
from t16_core import *

LIGHTS = ((83.21, 26980.5), (90.81, 21850.3), (78.32, 49144.2), (66.58, 28899.5), (79.25, 26671.9))   # as in T14
LONG, TOL = 20, 3                                      # epochs: more than 10 min; 1.5 min
R = {'task': 'P10-T18', 'post_hoc': True, 'bootstrap': B, 'seed': SEED}


def runs(s):
    d = np.diff(np.r_[0, s.astype(int), 0]); return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def iqr(x):
    return [float(v) for v in np.percentile(x, [50, 25, 75])]


row, per = {'manual': [], 'semiauto': []}, {}
for i, r in enumerate(RECS):
    d = arg.raw / 'Annotations'; a = read(d / 'auto' / f'{r}_SleepStages_auto.txt')
    mid = (np.arange(len(a)) + .5) * 30; bed = (mid >= LIGHTS[i][0]) & (mid <= LIGHTS[i][1])
    for s in row:
        for k in range(1, 13):
            if i == 0 and k == 4:
                continue
            h = read(d / s / f'{r}_SleepStages_{s}_scorer{k}.txt'); assert len(h) == len(a)
            sa, sh = (a > 0) & bed, (h > 0) & bed; v = bed & (a >= 0) & (h >= 0)
            ea = np.array(runs(sa)); long_ = [e for e in runs(sh) if e[1] - e[0] > LONG]
            hit = [bool((np.abs(ea - e).max(1) <= TOL).any()) for e in long_]
            inside = np.zeros(len(a), bool)
            for e in long_:
                inside[e[0]:e[1]] = True
            row[s].append({'rec': i, 'scorer': k, 'tst_auto': sa.sum() / 2, 'tst': sh.sum() / 2, 'ratio': sa.sum() / sh.sum(),
                           'sens': (sa & sh & v).sum() / (sh & v).sum(), 'spec': (~sa & ~sh & v).sum() / (~sh & v).sum(),
                           'tp': (sa & sh & v).sum(), 'p': (sh & v).sum(), 'tn': (~sa & ~sh & v).sum(), 'q': (~sh & v).sum(),
                           'long': len(long_), 'hit': sum(hit), 'share': np.mean(hit), 'cover': sa[inside].mean()})
X1 = R['X1_rault_measures'] = {}
for s, z in row.items():
    g = lambda c: np.array([x[c] for x in z], float)
    X1[s] = {'pairs': len(z), 'tst_auto_over_scorer': iqr(g('ratio')), 'tst_difference_min': iqr(g('tst_auto') - g('tst')),
             'sensitivity': iqr(g('sens')), 'specificity': iqr(g('spec')), 'pooled_sensitivity': g('tp').sum() / g('p').sum(),
             'pooled_specificity': g('tn').sum() / g('q').sum(), 'long_episodes': int(g('long').sum()), 'long_detected': int(g('hit').sum()),
             'long_detected_share': iqr(g('share')), 'epochs_in_long_detected': iqr(g('cover'))}
D1 = X1['assisted_minus_manual'] = {}
for c in ('ratio', 'sens', 'spec', 'share', 'cover'):
    dlt = np.array([y[c] - x[c] for x, y in zip(row['manual'], row['semiauto'])])
    D1[c] = {'median': float(np.median(dlt)), 'mean': float(dlt.mean()), 'positive_pairs': int((dlt > 0).sum()),
             'per_scorer_mean': signed_rank([dlt[[x['scorer'] == k for x in row['manual']]].mean() for k in range(1, 13)]),
             'per_recording_mean': [float(dlt[[x['rec'] == i for x in row['manual']]].mean()) for i in range(5)]}
abs_ = lambda z: np.array([abs(x['tst_auto'] - x['tst']) for x in z])
D1['abs_tst_difference_min'] = {s: iqr(abs_(z)) for s, z in row.items()}

# X2: the displayed algorithm against models that were never displayed
labels = {'displayed': A}
for t, f, key in (('M3', 't11/t11_yasa_m3_dual.npz', 'probs_main'), ('M2', 't08_pred_psgipa.npz', 'M2_probs'), ('M1', 't08_pred_psgipa.npz', 'M1_probs')):
    z = np.load(arg.root / 'cache' / f); d = {(str(p)[:3], int(e)): i for i, (p, e) in enumerate(zip(z['psg_id'], z['epoch_idx']))}
    labels[t] = z[key][[d[(RECS[r], int(e))] for r, e in zip(rec, ep)]].argmax(1)
use = ok & ~same_file


def cells(ref, H):                                     # one 5 x 5 table per scorer, as epoch-level columns
    c = np.zeros((n, 12, 25)); e, k = np.where(use); c[e, k, 5 * ref[e] + H[e, k]] = 1; return c.reshape(n, 300)


def kap(z):
    t = z.reshape(12, 5, 5); N = t.sum((1, 2)); po = np.trace(t, axis1=1, axis2=2) / N; pe = (t.sum(1) * t.sum(2)).sum(1) / N ** 2
    return np.r_[((po - pe) / (1 - pe)), po]


X2 = R['X2_displayed_and_undisplayed'] = {'pairs': int(use.sum())}
W, gain = {}, {}
for t, ref in labels.items():
    W[t] = (cells(ref, M), cells(ref, S)); a_, b_ = (kap(w.sum(0)) for w in W[t]); gain[t] = b_ - a_
    ci = boot(list(W[t]), lambda z: [v for q in [kap(z[300:]) - kap(z[:300])] for v in (q[:12].mean(), q[12:].mean())])
    X2[t] = {'kappa_manual': a_[:12].mean(), 'kappa_assisted': b_[:12].mean(), 'kappa_change': gain[t][:12].mean(), 'kappa_change_CI': ci[:, 0].tolist(),
             'agreement_manual': a_[12:].mean(), 'agreement_assisted': b_[12:].mean(), 'agreement_change': gain[t][12:].mean(), 'agreement_change_CI': ci[:, 1].tolist(),
             'per_scorer': signed_rank(gain[t][:12]),
             'per_recording': [float((kap(W[t][1][rec == r].sum(0)) - kap(W[t][0][rec == r].sum(0)))[[k for k in range(12) if not (r == 0 and k == 3)]].mean()) for r in range(5)]}
for t in ('M3', 'M2', 'M1'):
    f = lambda z: [v for q in [(kap(z[300:600]) - kap(z[:300])) - (kap(z[900:]) - kap(z[600:900]))] for v in (q[:12].mean(), q[12:].mean())]
    ci = boot([*W['displayed'], *W[t]], f)
    X2[f'displayed_minus_{t}'] = {'kappa_change': (gain['displayed'] - gain[t])[:12].mean(), 'CI': ci[:, 0].tolist(), 'agreement_change': (gain['displayed'] - gain[t])[12:].mean(),
                                  'agreement_CI': ci[:, 1].tolist(), 'per_scorer': signed_rank((gain['displayed'] - gain[t])[:12])}
R = plain(R)
(arg.out / 't18_results.json').write_text(json.dumps(R, indent=1), encoding='utf-8')
print('T18_DONE')
