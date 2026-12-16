"""P10-T13 post hoc HA4 common-mask sensitivity, using frozen T07 functions.

No model training, external data retrieval, or epoch-level output.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from partA_t07 import _compute_arrays, _ha4, _majority, _kappa, _exact_signed_rank

N_SCORERS = 12
FROZEN_HL = 0.04424431274548826
FROZEN_P = 0.00244140625


def display_count(n: int):
    """Disclosure policy: suppress counts 1..9; keep zero and >=10."""
    n = int(n)
    return '<10' if 1 <= n <= 9 else n


def reconstruct(votes_path):
    """Reconstruct T07's arrays from its saved eligible-epoch vote archive."""
    with np.load(votes_path, allow_pickle=False) as z:
        needed = {'V_man', 'V_semi', 'a', 'psg_id', 'epoch_idx'}
        if not needed.issubset(z.files):
            raise RuntimeError('T13_VOTES_MISSING_KEYS=' + repr(sorted(needed-set(z.files))))
        vm = z['V_man'].copy()
        vs = z['V_semi'].copy()
        auto = z['a'].copy()
        names = z['psg_id'].astype(str).copy()
        indices = z['epoch_idx'].copy()
    if (vm.ndim != 2 or vm.shape[1] != N_SCORERS or
            vs.shape != vm.shape or auto.shape != (len(vm),) or
            names.shape != auto.shape or indices.shape != auto.shape):
        raise RuntimeError('T13_VOTES_SHAPE')
    if len(vm) != 5111 or len(np.unique(names)) != 5:
        raise RuntimeError('T13_FROZEN_COHORT_MISMATCH')
    if (np.any((vm < -1) | (vm > 4)) or
            np.any((vs < -1) | (vs > 4)) or
            np.any((auto < 0) | (auto > 4))):
        raise RuntimeError('T13_VOTE_CODES_INVALID')
    recs = []
    for name in sorted(np.unique(names)):
        chosen = names == name
        if len(np.unique(indices[chosen])) != int(chosen.sum()):
            raise RuntimeError('T13_DUPLICATE_ORIGINAL_EPOCH_INDEX')
        recs.append({'name': name, 'V_man': vm[chosen],
                     'V_semi': vs[chosen], 'a': auto[chosen],
                     'epoch_idx': indices[chosen]})
    arrays = _compute_arrays(recs)
    if not np.all(arrays['included']) or len(arrays['a']) != 5111:
        raise RuntimeError('T13_SAVED_VOTES_NOT_ALL_T07_INCLUDED')
    return arrays


def replay_h1(arrays, frozen):
    """Call T07's original HA4; never replace its formula or test."""
    result = _ha4(arrays, unpaired=False)
    old = frozen['HA4']
    for key in ('hodges_lehmann', 'p_raw_two_sided'):
        if abs(result[key]-old[key]) > 1e-9:
            raise RuntimeError('T13_H1_REPLAY_DIFFERENCE=' + key)
    if not np.allclose(result['hodges_lehmann_ci95'], old['hodges_lehmann_ci95'],
                       atol=1e-9, rtol=0):
        raise RuntimeError('T13_H1_CI_REPLAY_DIFFERENCE')
    if not np.allclose(result['d_values'], old['d_values'], atol=1e-9, rtol=0):
        raise RuntimeError('T13_H1_D_REPLAY_DIFFERENCE')
    for current, previous in zip(result['scorers'], old['scorers']):
        for field in ('scorer', 'epochs_for_auto_kappa', 'epochs_for_loo_kappa'):
            if current[field] != previous[field]:
                raise RuntimeError('T13_H1_MASK_REPLAY_DIFFERENCE=' + field)
    if (abs(result['hodges_lehmann']-FROZEN_HL) > 1e-6 or
            result['p_raw_two_sided'] != FROZEN_P or
            sum(x > 0 for x in result['d_values']) != 11):
        raise RuntimeError('T13_H1_DIRECTIVE_BASELINE_FAIL')
    return result


def _contrast(man, semi, auto, loo, mask, *, raw=False):
    if int(np.sum(mask)) < 20:
        raise RuntimeError('T13_TOO_FEW_EPOCHS_FOR_KAPPA')
    score = (lambda x, y: float(np.mean(x == y))) if raw else _kappa
    values = (score(semi[mask], auto[mask]),
              score(man[mask], auto[mask]),
              score(semi[mask], loo[mask]),
              score(man[mask], loo[mask]))
    if any(v is None or not np.isfinite(v) for v in values):
        raise RuntimeError('T13_UNDEFINED_AGREEMENT_STATISTIC')
    return float((values[0] - values[1]) - (values[2] - values[3]))


def variants(arrays, original):
    """H2/H3/H4. Four agreement statistics always share identical epochs."""
    inc = arrays['included']
    vm, vs, auto = arrays['V_man'], arrays['V_semi'], arrays['a']
    masks, references = [], []
    for k in range(N_SCORERS):
        loo, tied, _ = _majority(np.delete(vm, k, axis=1).T)
        mask_k = inc & (vm[:, k] >= 0) & (vs[:, k] >= 0) & ~tied
        if int(np.sum(mask_k)) != original['scorers'][k]['epochs_for_loo_kappa']:
            raise RuntimeError('T13_G2_T07_LOO_EPOCH_MISMATCH_SCORER=' + str(k+1))
        masks.append(mask_k)
        references.append(loo)
    global_mask = np.logical_and.reduce(masks)
    n_global = int(np.sum(global_mask))
    if n_global < 20 or n_global > min(int(np.sum(x)) for x in masks):
        raise RuntimeError('T13_H3_GLOBAL_MASK_INVALID')
    rows = []
    for k in range(N_SCORERS):
        man, semi, loo = vm[:, k], vs[:, k], references[k]
        rows.append({
            'scorer': k+1,
            'n_mask_scorer': int(masks[k].sum()),
            'D_original': float(original['d_values'][k]),
            'D_mask_scorer': _contrast(man, semi, auto, loo, masks[k]),
            'D_mask_global': _contrast(man, semi, auto, loo, global_mask),
            'D_raw_agreement': _contrast(man, semi, auto, loo, masks[k], raw=True),
        })
    return rows, n_global


def infer_variant(rows, field):
    x = np.asarray([r[field] for r in rows], float)
    original = np.asarray([r['D_original'] for r in rows], float)
    stats = _exact_signed_rank(x)
    sign_changes = [int(r['scorer']) for r, u, v in zip(rows, original, x)
                    if np.sign(u) != np.sign(v)]
    return {
        'positive_count': display_count(np.sum(x > 0)),
        'HL': stats['hodges_lehmann'],
        'CI95': stats['hodges_lehmann_ci95'],
        'p_exact_two_sided': stats['p_raw_two_sided'],
        'max_abs_delta_from_original': float(np.max(np.abs(x-original))),
        'sign_flip_count': display_count(len(sign_changes)),
        'sign_flip_scorer_ids': sign_changes,
        'ci_method': stats['ci_method'],
        'p_method': stats['p_method'],
        'ci_warning': stats['ci_warning'],
    }


def describe_h5(original):
    d = np.asarray(original['d_values'], float)
    b_loo = np.asarray([x['kappa_loo_man'] for x in original['scorers']], float)
    b_auto = np.asarray([x['kappa_auto_man'] for x in original['scorers']], float)
    results = {}
    for label, baseline in [('manual_vs_LOO', b_loo), ('manual_vs_auto', b_auto)]:
        t = spearmanr(d, baseline)
        if not np.isfinite(t.statistic) or not np.isfinite(t.pvalue):
            raise RuntimeError('T13_H5_NONFINITE_SPEARMAN')
        results[label] = {'rho': float(t.statistic),
                          'p_descriptive_approximate': float(t.pvalue),
                          'n_scorers': N_SCORERS}
    return results


def analyze(arrays, frozen):
    original = replay_h1(arrays, frozen)
    rows, n_global = variants(arrays, original)
    H1 = {'positive_count': display_count(sum(x > 0 for x in original['d_values'])),
          'HL': original['hodges_lehmann'],
          'CI95': original['hodges_lehmann_ci95'],
          'p_exact_two_sided': original['p_raw_two_sided']}
    return {'H1_original': H1, 'H2_mask_scorer': infer_variant(rows, 'D_mask_scorer'),
            'H3_mask_global': {**infer_variant(rows, 'D_mask_global'), 'n_global_epochs': n_global},
            'H4_raw_agreement': infer_variant(rows, 'D_raw_agreement'),
            'H5_ceiling_descriptive': describe_h5(original),
            'rows': rows, 'n_global': n_global}
