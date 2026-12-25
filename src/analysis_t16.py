"""P10-T16 (post hoc): selection-free shift toward the automatic label, session drift, baselines.

Specified on 2026-12-24 after the internal review of manuscript v1.7. All analyses are post hoc.
Reads the PSG-IPA .txt annotation exports and the cached class probabilities of M1, M2 and M3.
No model is trained or run. Writes aggregate results only.

  python -B src/analysis_t16.py --raw <PSG-IPA/Sleep_stages> --root <workspace> --out <new folder>

X1  shift toward the automatic label with the measured scorer's own vote left out of epoch selection
X2  the same shift by stage pair in both directions, and its direction-balanced form
X3  edit rates against the scorer-resampling null
X4  unanimous epochs and the SN1/scorer 4 file (corrects T14b Y2, see README)
X5  placebo labels: epochs where the automatic label departs from the majority; same-epoch comparators
X6  scorer identity across sessions; HA4 relative to the distance from 1
X7  N3 minutes per session
X8  direction-balanced estimate under other assumptions; N3 votes where display and peers agree
X8 was added later on 2026-12-24, after a second (simulated) review of manuscript v1.8.
"""
from t16_core import *

R = {'task': 'P10-T16', 'post_hoc': True, 'n_epochs': n, 'bootstrap': B, 'null_replicates': NULL_B, 'seed': SEED}
dep = (peer >= 0) & (peer != AA) & ok
sel = dep & (pv >= 7)
sets = {'all_files': sel, 'without_SN1_scorer4': sel & ~same_file}

R['X1'] = {t: shift(q, blocks=(10, 20, 40), scorers=True) for t, q in sets.items()}
R['X1']['toward_peer_majority'] = {t: shift(q, peer) for t, q in sets.items()}
R['X1']['thresholds'] = {str(t): shift(dep & (pv >= t) & ~same_file) for t in range(6, 12)}
x = sets['without_SN1_scorer4'].copy(); x[:, [1, 6, 9]] = False
R['X1']['without_scorers_2_7_10'] = shift(x)
x = sel.copy(); x[:, [1, 3, 6, 9]] = False
R['X1']['without_scorers_2_4_7_10'] = shift(x)
# Check: labels of both sessions drawn independently from each epoch's manual votes; expected change is zero.
rng, cum, sim, sim_S7 = np.random.default_rng(SEED), np.cumsum(fm, 1), [], []
for _ in range(NULL_B):
    V, W = ((rng.random((n, 12))[:, :, None] > cum[:, None, :4]).sum(2) for _ in range(2))
    c = counts(V); h = W == AA; d = h.astype(int) - (V == AA)
    q = np.zeros_like(h)
    for j in range(5):                                  # stage j holds at least 7 of the other 11 votes
        q |= ((c[:, [j]] - (V == j)) >= 7) & (AA != j)
    sim.append(d[q].mean()); q = ((c >= 7) & (np.arange(5) != AA)).any(1); sim_S7.append(d[q].mean())
R['X1']['vote_resampling_check'] = {'own_vote_excluded_mean': np.mean(sim), 'own_vote_excluded_95': np.percentile(sim, [2.5, 97.5]).tolist(), 'S7_mean': np.mean(sim_S7)}


def balance_vector(z, w):
    with np.errstate(divide='ignore', invalid='ignore'):
        f, g = z[0::4] / z[1::4], z[2::4] / z[3::4]
    p, d = (f + g) / 2, (f - g) / 2; q = np.isfinite(p)
    return np.r_[p, d, (p[q] * w[q]).sum() / w[q].sum()]


def balance(q, ci=True, block=10):
    c = []
    for x_, y_ in PAIR:
        for i, j in ((x_, y_), (y_, x_)):
            w = q & (peer == i) & (AA == j); c += [((S == j) & w).sum(1) - ((M == j) & w).sum(1).astype(int), w.sum(1)]
    tot = np.array([v.sum() for v in c], float); w = tot[1::4] + tot[3::4]
    return balance_vector(tot, w), boot(c, lambda z: balance_vector(z, w), block) if ci else None, w


R['X2'] = {}
for t, q in sets.items():
    est, ci, w = balance(q)
    one = np.array([balance(q & (np.arange(12) == k), ci=False)[0] for k in range(12)])
    R['X2'][t] = {
        'directed': {f'{NAME[i]}->{NAME[j]}': shift(q & (peer == i) & (AA == j)) for p in PAIR for i, j in (p, p[::-1]) if (q & (peer == i) & (AA == j)).any()},
        'pairs': {f'{NAME[a]}/{NAME[b]}': {'toward_auto': est[i], 'toward_auto_CI': ci[:, i].tolist(), f'drift_to_{NAME[b]}': est[6 + i], 'drift_CI': ci[:, 6 + i].tolist(), 'pairs': red(w[i])} for i, (a, b) in enumerate(PAIR)},
        'balanced': {'estimate': est[12], 'CI': ci[:, 12].tolist(), 'pairs': int(w.sum()), 'per_scorer': signed_rank(one[:, 12]),
                     'CI_block20': balance(q, block=20)[1][:, 12].tolist(), 'CI_block40': balance(q, block=40)[1][:, 12].tolist()},
        'drift_to_N3_per_scorer': signed_rank(one[:, 6])}
against = {}
for i, j in ((3, 2), (2, 3)):
    w = sel & (peer == i) & (AA == j) & (M == j); h = (S == i) & w
    against[f'auto {NAME[j]}, peers {NAME[i]}, own manual {NAME[j]}: changed to {NAME[i]}'] = [int(h.sum()), int(w.sum()), h.sum() / w.sum()]
R['X2']['moved_against_displayed_label'] = against
R['X2']['S7_by_pair'] = {f'{NAME[i]}->{NAME[j]}': [red(c), float((fs - fm)[I, A][S7 & (m == i) & (A == j)].mean())] for (i, j), c in Counter(zip(m[S7].tolist(), A[S7].tolist())).most_common()}

rng = np.random.default_rng(SEED); null = []


def rates(V, W, sus=None):
    c = counts(V); mm, top = majority(c); nv = c.sum(1); s = (mm >= 0) & (mm != A) & (top >= 7); u = (mm != A) & (top == 12)
    val = (V >= 0) & (W >= 0) if sus is None else (V >= 0) & (W >= 0) & ~sus
    dif, eq, hit = val & (V != AA), val & (V == AA), W == AA
    f = lambda q: (hit & q).sum() / max(q.sum(), 1)
    return [f(dif), f(dif & s[:, None]), f(dif & u[:, None]), 1 - f(eq), f(val)]


for _ in range(NULL_B):
    null.append(rates(M[:, rng.integers(0, 12, 12)], M[:, rng.integers(0, 12, 12)]))
null = np.array(null); keys = ['accept_all', 'accept_S7', 'accept_unanimous', 'leave_auto', 'equal_auto']
obs, obs2 = rates(M, S), rates(M, S, same_file)
R['X3'] = {k: {'observed': obs[j], 'without_SN1_scorer4': obs2[j], 'null_mean': null[:, j].mean(), 'null_95': np.percentile(null[:, j], [2.5, 97.5]).tolist(),
               'p_ge': (1 + (null[:, j] >= obs[j]).sum()) / (NULL_B + 1), 'p_le': (1 + (null[:, j] <= obs[j]).sum()) / (NULL_B + 1),
               'p_ge_without_SN1_scorer4': (1 + (null[:, j] >= obs2[j]).sum()) / (NULL_B + 1)} for j, k in enumerate(keys)}
R['X3']['manual_equal_auto'] = float((M == AA)[ok].mean())

R['X4'] = {'unanimous_epochs_per_recording': [red((unan & (rec == r)).sum()) for r in range(5)]}
for t, q in (('all_files', ok & unan[:, None]), ('without_SN1_scorer4', ok & unan[:, None] & ~same_file), ('SN2_to_SN5_only', ok & (unan & (rec > 0))[:, None])):
    h = (S == AA) & q; R['X4'][t] = {'accepted': int(h.sum()), 'pairs': int(q.sum()), 'rate': h.sum() / q.sum(), 'CI': boot([h.sum(1), q.sum(1)], ratio).tolist()}
ed = np.array([[int((S[rec == r, k] != A[rec == r]).sum()) for k in range(12)] for r in range(5)])
d4 = lambda q: float((S == AA)[q, 3].mean() - (M == AA)[q, 3].mean())
R['X4']['scorer4'] = {'edited_epochs': [red(k) for k in ed[:, 3]], 'rank_of_12': [int((ed[r] > ed[r, 3]).sum()) + 1 for r in range(5)],
                      'edited_epochs_all_scorers': [[red(k) for k in e] for e in ed], 'S7_change_SN1': d4(S7 & (rec == 0)), 'S7_change_SN2_SN5': d4(S7 & (rec > 0))}

pred = {}
for t, f, key in (('M3', 't11/t11_yasa_m3_dual.npz', 'probs_main'), ('M3_F4', 't11/t11_yasa_m3_dual.npz', 'probs_F4'), ('M2', 't08_pred_psgipa.npz', 'M2_probs'), ('M1', 't08_pred_psgipa.npz', 'M1_probs')):
    z = np.load(arg.root / 'cache' / f); d = {(str(p)[:3], int(e)): int(v) for p, e, v in zip(z['psg_id'], z['epoch_idx'], z[key].argmax(1))}
    pred[t] = np.array([d[(RECS[r], int(e))] for r, e in zip(rec, ep)])
R['X5'] = {}
for t, l in pred.items():
    P = (m >= 0) & (mv >= 7) & (l != A) & (l != m); d = (fs - fm)[I, l]; q = P & (m != A)
    oth = np.ones((n, 5), bool); oth[I, A] = oth[I, np.maximum(m, 0)] = oth[I, l] = False
    R['X5'][t] = {'epochs': int(P.sum()), 'epochs_auto_equals_majority': int((P & (m == A)).sum()), 'change': d[P].mean(),
                  'auto_departs': {'epochs': int(q.sum()), 'manual_share': fm[I, l][q].mean(), 'change': d[q].mean(), 'CI': boot([np.where(q, d, 0), q], ratio).tolist(), 'auto_label_change': (fs - fm)[I, A][q].mean()},
                  'relative_loss': 1 - fs[I, l][P].sum() / fm[I, l][P].sum(), 'relative_loss_other_minority_same_epochs': 1 - (fs * oth)[P].sum() / (fm * oth)[P].sum()}
for t, q in sets.items():
    R['X5'][f'M3_split_{t}'] = {'M3_equals_peers': shift(q & (pred['M3'][:, None] == peer)), 'M3_equals_auto': shift(q & (pred['M3'] == A)[:, None])}

T = np.array([[(M[w, i] == S[w, k]).mean() for k in range(12) for w in [(S[:, k] != A) & (M[:, i] >= 0) & (S[:, k] >= 0)]] for i in range(12)])
r_, c_ = linear_sum_assignment(-T)
ka = np.array([[kappa(M[:, k], A), kappa(S[:, k], A), kappa(M[:, k], peer[:, k]), kappa(S[:, k], peer[:, k])] for k in range(12)])
R['X6'] = {'optimal_matching_correct': int((r_ == c_).sum()), 'same_index_best': int((T.argmax(0) == np.arange(12)).sum()), 'same_index_mean': np.diag(T).mean(),
           'other_index_mean': (T.sum() - np.trace(T)) / 132,
           'HA4_relative': signed_rank((ka[:, 1] - ka[:, 0]) / (1 - ka[:, 0]) - (ka[:, 3] - ka[:, 2]) / (1 - ka[:, 2]))}
mn = lambda V: [[float((V[rec == r, k] == 3).sum() / 2) for k in range(12)] for r in range(5)]
R['X7'] = {'manual_mean': np.mean(mn(M), 1).tolist(), 'assisted_mean': np.mean(mn(S), 1).tolist(), 'auto': [float((A[rec == r] == 3).sum() / 2) for r in range(5)],
           'scorers_with_more_N3': int((np.sum(mn(S), 0) > np.sum(mn(M), 0)).sum())}


# X8. For peers a, display b: f = pull + drift(a to b); for peers b, display a: g = pull - drift(a to b).
R['X8'] = {'note': 'equal_drift is X2 balanced; drift_per_available_vote: equal pull, drift proportional to votes not yet on the target'}
for t in sets:
    d, est = R['X2'][t]['directed'], {}
    for i, j in PAIR:
        f, g = d[f'{NAME[i]}->{NAME[j]}'], d[f'{NAME[j]}->{NAME[i]}']
        room = 1 - f['manual']; delta = (f['change'] - g['change']) / (room + g['manual'])
        w_ = [int((sets[t] & (peer == a) & (AA == b)).sum()) for a, b in ((i, j), (j, i))]
        est[f'{NAME[i]}/{NAME[j]}'] = (f['change'] - delta * room, (f['change'] * w_[0] + g['change'] * w_[1]) / sum(w_), sum(w_))
    tot = sum(v[2] for v in est.values())
    R['X8'][t] = {'drift_per_available_vote': sum(v[0] * v[2] for v in est.values()) / tot, 'no_drift': sum(v[1] * v[2] for v in est.values()) / tot,
                  'N2/N3_drift_per_available_vote': est['N2/N3'][0]}
for j in (2, 3):
    q = (peer == j) & (pv >= 7) & (AA == j) & ok & ~same_file
    a, b = ((M == 3) & q).sum(1), ((S == 3) & q).sum(1)
    R['X8'][f'N3_votes_where_display_and_peers_are_{NAME[j]}'] = {'pairs': int(q.sum()), 'manual': a.sum() / q.sum(), 'assisted': b.sum() / q.sum(),
        'change': (b - a.astype(int)).sum() / q.sum(), 'CI': boot([b - a.astype(int), q.sum(1)], ratio).tolist()}

R = plain(R)
(arg.out / 't16_results.json').write_text(json.dumps(R, indent=1), encoding='utf-8')
with open(arg.out / 'T16_stage_pairs.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['post_hoc', 'set', 'peer_majority_to_auto', 'epochs', 'pairs', 'manual', 'assisted', 'change', 'lo', 'hi'])
    for t in sets:
        for k, v in R['X2'][t]['directed'].items():
            w.writerow([True, t, k, v['epochs'], v['pairs']] + [round(v[c], 4) for c in ('manual', 'assisted', 'change')] + [round(c, 4) for c in v['CI']])
print('T16_DONE')
