"""P10-T07 preregistered Part A, human labels only, no model inference.

All definitions fixed in Director P10-T07 (15 Nov 2026). The only module
where PREREG_LOCK is False is THIS NEW MODULE. T06 stays unchanged/locked.
Do not tune any statistic, filtering or bootstrap after observing results.
"""
from __future__ import annotations

from collections import Counter
from itertools import product
from pathlib import Path
from typing import Any
import hashlib
import json
import math
import os
import tempfile

import h5py
import numpy as np
from scipy.stats import mannwhitneyu, rankdata, spearmanr
from sklearn.metrics import cohen_kappa_score

from audit_t06 import (PREREG_LOCK as T06_PREREG_LOCK, STAGES, _majority,
                       _kappa, file_sha256, inspect_annotation_structure,
                       redact_count)
from extract_psgipa import (_discover, _eeg_channel_header, _header_offset,
                            _manual_stage_events)
from extract_features import _epoch_stage_labels

PREREG_LOCK = False  # explicit authorization only inside T07; T06 remains True
SCORER_PAIRING = 'PAIRED'
SEED = 42
N_BOOT = 10000
BLOCK_LENGTHS = (10, 20, 40)
SOURCE_DOI = '10.1371/journal.pone.0275530'
PSGIPA_DOI = '10.13026/esx0-nw71'
STAGE_SEC = 30
SCORERS = 12
PREDEFINED_FAMILY = ('HA2', 'HA3', 'HA4', 'HB3')  # Holm only in T09


def _check_frozen(audit_json: Path, source: Path) -> dict:
    if not T06_PREREG_LOCK or PREREG_LOCK:
        raise RuntimeError('T07_PREREG_LOCK_SCOPE_VIOLATION')
    if not audit_json.is_file():
        raise FileNotFoundError(f'T06_AUDIT_MISSING={audit_json}')
    a = json.loads(audit_json.read_text(encoding='utf-8'))
    if a.get('G4', {}).get('overall') != 'PASS' or a.get('A', {}).get('max_abs_diff', float('inf')) > 1e-6:
        raise RuntimeError('T07_REQUIRES_FROZEN_T06_G4_PASS')
    structure = inspect_annotation_structure(source)
    if (structure['file_counts'] != {'manual': 60, 'semiauto': 60, 'auto': 5}
            or structure['structural_issues'] or structure['unknown_stage_terms']
            or structure['misaligned_grid_files']):
        raise RuntimeError('T07_T06_STRUCTURE_CHANGED_OR_FAILED')
    if structure['file_counts'] != a['E_F']['file_counts'] or len(structure['per_psg']) != 5:
        raise RuntimeError('T07_T06_STRUCTURE_COUNT_MISMATCH')
    for psg, fresh in structure['per_psg'].items():
        old = a['E_F']['per_psg'].get(psg)
        if old is None or fresh['psg_epochs'] != old['psg_epochs']:
            raise RuntimeError(f'T07_T06_PSG_EPOCH_COUNT_CHANGED={psg}')
    return {'g4': 'PASS', 't06_audit_sha256': file_sha256(audit_json),
            'file_counts': structure['file_counts'], 'grid_errors': 0}


def _file_inventory(root: Path) -> list[tuple[Path, list[Path], list[Path], Path]]:
    found = _discover(root)  # frozen T04 enforces 5 PSG + exactly 60 manual EDFs
    semi_dir = root / 'Annotations' / 'semiauto'
    auto_dir = root / 'Annotations' / 'auto'
    if len(list(semi_dir.glob('*.edf'))) != 60 or len(list(auto_dir.glob('*.edf'))) != 5:
        raise RuntimeError('T07_PSGIPA_SEMIAUTO_AUTO_FILE_COUNT_CHANGED')
    out = []
    seen_semi, seen_auto = set(), set()
    for psg, manual in found:
        semi = []
        for k in range(1, SCORERS + 1):
            f = semi_dir / f'{psg.stem}_semiauto_scorer{k}.edf'
            if not f.is_file():
                raise FileNotFoundError(f'SCORER_ID_NOT_PAIRED={psg.stem}:{k}')
            semi.append(f)
            seen_semi.add(f.resolve())
        automatic = auto_dir / f'{psg.stem}_auto.edf'
        if not automatic.is_file():
            raise FileNotFoundError(f'AUTO_ANNOTATION_MISSING={psg.stem}')
        seen_auto.add(automatic.resolve())
        out.append((psg, manual, semi, automatic))
    if seen_semi != {p.resolve() for p in semi_dir.glob('*.edf')} or seen_auto != {p.resolve() for p in auto_dir.glob('*.edf')}:
        raise RuntimeError('T07_EXTRA_OR_MISNAMED_ANNOTATION_FILES')
    return out


def _votes_for_one(psg: Path, manual: list[Path], semi: list[Path], auto: Path) -> dict:
    hdr, _, _, _ = _eeg_channel_header(psg)
    n = int(math.floor(float(hdr['record_sec']) * int(hdr['n_records']) / STAGE_SEC))
    if n < 1:
        raise ValueError('T07_PSG_ZERO_EPOCHS')
    def decode(path: Path) -> np.ndarray:
        events, ann_hdr = _manual_stage_events(path)  # FROZEN mapping and TAL parser
        offset = _header_offset(ann_hdr, hdr)
        y = _epoch_stage_labels(n, STAGE_SEC, events, offset)
        if y.shape != (n,) or np.any((y < -1) | (y > 4)):
            raise ValueError(f'T07_ANNOTATION_GRID_OR_LABEL_INVALID={path.name}')
        return y.astype(np.int8, copy=False)
    vman = np.column_stack([decode(p) for p in manual]).astype('i1')
    vsemi = np.column_stack([decode(p) for p in semi]).astype('i1')
    a = decode(auto)
    return {'name': psg.stem, 'V_man': vman, 'V_semi': vsemi, 'a': a,
            'epoch_idx': np.arange(n, dtype=np.int32)}


def _load_all(root: Path) -> list[dict]:
    return [_votes_for_one(*row) for row in _file_inventory(root)]


def _vote_hist(x: np.ndarray) -> dict[str, int]:
    return {str(j): int(np.count_nonzero(x == j)) for j in range(13)}


def preflight_t07(root: Path, t06_audit: Path) -> dict:
    """Only validity counts; never entropy, agreement, auto-vote fractions or κ."""
    frozen = _check_frozen(t06_audit, root)
    data = _load_all(root)
    entries = []
    for rec in data:
        cm = (rec['V_man'] >= 0).sum(axis=1)
        cs = (rec['V_semi'] >= 0).sum(axis=1)
        valid_auto = rec['a'] >= 0
        inclusion = (cm >= 10) & (cs >= 10) & valid_auto
        entries.append({'psg': rec['name'], 'total_epochs': len(cm),
                        'manual_valid_vote_hist': _vote_hist(cm),
                        'semiauto_valid_vote_hist': _vote_hist(cs),
                        'invalid_auto_epochs': redact_count((~valid_auto).sum()),
                        'included_epochs': int(inclusion.sum()),
                        'excluded_epochs': redact_count((~inclusion).sum())})
    return {'frozen': frozen, 'scorer_pairing': SCORER_PAIRING,
            'scorer_pairing_evidence': [PSGIPA_DOI, SOURCE_DOI],
            'n_psg': len(data), 'per_psg': entries,
            'total_epochs': sum(x['total_epochs'] for x in entries),
            'included_epochs': sum(x['included_epochs'] for x in entries),
            'stage_agreement_computed': False, 'training_executed': False}


def entropy_from_counts(counts: np.ndarray) -> np.ndarray:
    c = np.asarray(counts, dtype=np.float64)
    if c.ndim != 2 or c.shape[1] != 5 or np.any(c < 0):
        raise ValueError('T07_BAD_VOTE_COUNTS')
    n = c.sum(1)
    q = np.divide(c, n[:, None], out=np.zeros_like(c), where=n[:, None] > 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        terms = np.where(q > 0, q * np.log2(q), 0.0)
    return -terms.sum(1)


def _compute_arrays(recs: list[dict]) -> dict:
    vm = np.concatenate([r['V_man'] for r in recs], axis=0)
    vs = np.concatenate([r['V_semi'] for r in recs], axis=0)
    auto = np.concatenate([r['a'] for r in recs])
    names = np.concatenate([np.full(len(r['a']), r['name'], dtype='U32') for r in recs])
    original_idx = np.concatenate([r['epoch_idx'] for r in recs])
    cm = np.column_stack([(vm == k).sum(1) for k in range(5)]).astype('i2')
    cs = np.column_stack([(vs == k).sum(1) for k in range(5)]).astype('i2')
    nman = cm.sum(1)
    nsemi = cs.sum(1)
    eligible = (nman >= 10) & (nsemi >= 10) & (auto >= 0)
    man_majority, tie, _ = _majority(vm.T)
    man_top_votes = cm.max(1)
    # Tie exclusion applies to comparisons with the manual-majority label only.
    agree = (man_majority >= 0) & eligible & (auto == man_majority)
    disagree = (man_majority >= 0) & eligible & (auto != man_majority)
    hman = entropy_from_counts(cm)
    hsemi = entropy_from_counts(cs)
    av = np.where(auto >= 0, auto, 0)
    fman = np.divide(cm[np.arange(len(cm)), av], nman, out=np.zeros(len(cm), dtype=float), where=nman > 0)
    fsemi = np.divide(cs[np.arange(len(cs)), av], nsemi, out=np.zeros(len(cs), dtype=float), where=nsemi > 0)
    mv = np.where(man_majority >= 0, man_majority, 0)
    gman = np.divide(cm[np.arange(len(cm)), mv], nman, out=np.zeros(len(cm), dtype=float), where=nman > 0)
    gsemi = np.divide(cs[np.arange(len(cs)), mv], nsemi, out=np.zeros(len(cs), dtype=float), where=nsemi > 0)
    if not eligible.any():
        raise RuntimeError('T07_NO_INCLUDED_EPOCHS')
    q1, q2 = np.quantile(hman[eligible], [1/3, 2/3])
    # Identical values at either threshold go to LOWER tertile by definition.
    tertile = np.where(hman <= q1, 0, np.where(hman <= q2, 1, 2)).astype('i1')
    s7 = disagree & (man_top_votes >= 7)
    s10 = disagree & (man_top_votes >= 10)
    return {'V_man': vm, 'V_semi': vs, 'a': auto, 'psg_id': names, 'epoch_idx': original_idx,
            'included': eligible, 'n_man': nman, 'n_semi': nsemi, 'm': man_majority,
            'tie': tie, 'man_top_votes': man_top_votes,
            'hman': hman, 'hsemi': hsemi,
            'dh': hsemi - hman, 'df': fsemi - fman, 'dg': gsemi - gman,
            'tert': tertile, 'thresholds': [float(q1), float(q2)],
            'agree': agree, 'disagree': disagree, 's7': s7, 's10': s10}


def _mean(x: np.ndarray, mask: np.ndarray) -> float | None:
    if not np.any(mask):
        return None
    return float(np.mean(x[mask]))


def _contrast(x: np.ndarray, mask: np.ndarray, tertile: np.ndarray) -> float | None:
    low = mask & (tertile == 0)
    high = mask & (tertile == 2)
    if not low.any() or not high.any():
        return None
    return float(x[high].mean() - x[low].mean())


def _stats_subset(a: dict, idx: np.ndarray) -> dict:
    use = a['included'][idx]
    elig = np.asarray(use, dtype=bool)
    df = a['df'][idx]
    dh = a['dh'][idx]
    dg = a['dg'][idx]
    tert = a['tert'][idx]
    s7 = a['s7'][idx]
    s10 = a['s10'][idx]
    agree = a['agree'][idx]
    disagree = a['disagree'][idx]
    return {
        'HA1': _mean(dh, elig),
        'HA2': _contrast(df, elig, tert),
        'HA3': _mean(df, s7),
        'HA3_S10': _mean(df, s10),
        'S2_delta_g_S7': _mean(dg, s7),
        'S1_auto_agrees': _contrast(df, agree, tert),
        'S1_auto_disagrees': _contrast(df, disagree, tert),
    }


def _recording_indices(a: dict) -> list[np.ndarray]:
    result = []
    for psg in sorted(np.unique(a['psg_id'])):
        ix = np.flatnonzero(a['psg_id'] == psg)
        if not np.array_equal(a['epoch_idx'][ix], np.arange(len(ix))):
            raise RuntimeError('T07_ORIGINAL_EPOCH_TIMELINE_NOT_CONTIGUOUS')
        result.append(ix)
    if len(result) != 5:
        raise RuntimeError('T07_REQUIRES_EXACTLY_5_PSG')
    return result


def _bootstrap(a: dict, b: int, block: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    groups = _recording_indices(a)
    metrics = tuple(_stats_subset(a, np.flatnonzero(a['included'])).keys())
    draws = {key: np.full(b, np.nan, dtype=np.float64) for key in metrics}
    for iteration in range(b):
        sampled_groups = rng.integers(0, len(groups), size=len(groups))
        parts = []
        for j in sampled_groups:
            available = groups[int(j)]
            n = len(available)
            starts = rng.integers(0, n, size=math.ceil(n / block))
            offsets = np.arange(block, dtype=np.int64)
            local = ((starts[:, None] + offsets[None, :]) % n).ravel()[:n]
            parts.append(available[local])
        indices = np.concatenate(parts)
        this = _stats_subset(a, indices)
        for key in metrics:
            if this[key] is not None:
                draws[key][iteration] = this[key]
    result = {}
    for key, values in draws.items():
        finite = values[np.isfinite(values)]
        result[key] = {'ci': [float(z) for z in np.quantile(finite, [0.025, 0.975])]
                       if len(finite) else [None, None],
                       'valid_replicates': int(len(finite)),
                       'requested_replicates': b}
        if block == 10:
            # Two-sided bootstrap sign-proportion p-value, as preregistered.
            result[key]['p_raw'] = (float(min(1., 2 * min(np.mean(finite <= 0), np.mean(finite >= 0))))
                                    if len(finite) else None)
    return result


def _cohen_pairwise(matrix: np.ndarray) -> tuple[float, int]:
    all_k = []
    for i in range(12):
        for j in range(i+1, 12):
            mask = (matrix[:, i] >= 0) & (matrix[:, j] >= 0)
            k = _kappa(matrix[mask, i], matrix[mask, j])
            if k is None:
                raise ValueError('T07_UNDEFINED_PAIRWISE_KAPPA')
            all_k.append(k)
    return float(np.mean(all_k)), len(all_k)


def _fleiss_kappa_exact_12(v: np.ndarray) -> tuple[float, int]:
    """Standard Fleiss κ requires fixed 12 raters; use complete 12/12 rows."""
    complete = np.all(v >= 0, axis=1)
    x = v[complete]
    if not len(x):
        raise ValueError('T07_NO_COMPLETE_RATER_EPOCHS_FOR_FLEISS')
    cnt = np.stack([(x == k).sum(1) for k in range(5)], axis=1).astype(float)
    n = 12.
    po = np.mean(np.sum(cnt * (cnt - 1), axis=1) / (n * (n - 1)))
    pj = cnt.sum(0) / (len(x) * n)
    pe = np.sum(pj**2)
    if 1. - pe <= 0:
        raise ValueError('T07_FLEISS_DEGENERATE')
    return float((po - pe) / (1. - pe)), int(complete.sum())


def _exact_signed_rank(d: np.ndarray) -> dict:
    """Two-sided exact sign-permutation signed-rank p; Walsh HL CI inversion."""
    values = np.asarray(d, dtype=float)
    if len(values) != 12 or not np.isfinite(values).all():
        raise ValueError('T07_HA4_REQUIRES_12_FINITE_DIFFERENCES')
    nz = values[values != 0]
    if len(nz) == 0:
        p = 1.0
    else:
        ranks = rankdata(np.abs(nz), method='average')
        obs = float(np.sum(ranks[nz > 0]))
        # Exhaustive sign-flip reference conditional on absolute paired changes.
        choices = np.arange(1 << len(nz), dtype=np.uint16)
        pos = ((choices[:, None] >> np.arange(len(nz))) & 1).astype(float)
        perms = pos @ ranks
        p = float(min(1., 2. * min(np.mean(perms <= obs + 1e-10),
                                      np.mean(perms >= obs - 1e-10))))
    w = np.sort(np.array([(values[i] + values[j]) / 2
                          for i in range(12) for j in range(i, 12)], dtype=float))
    # Invert exact Wilcoxon signed-rank distribution for n=12; CI is
    # conservative due to discreteness, standard symmetric Walsh inversion.
    wsum = 12 * 13 // 2
    signs = np.arange(1 << 12, dtype=np.uint16)
    null_w = ((signs[:, None] >> np.arange(12)) & 1) @ np.arange(1, 13)
    c = max(k for k in range(wsum + 1) if np.mean(null_w <= k) <= .025)
    lo, hi = float(w[c]), float(w[len(w) - c - 1])
    return {'p_raw_two_sided': p, 'hodges_lehmann': float(np.median(w)),
            'hodges_lehmann_ci95': [lo, hi], 'ci_method': 'exact_signed_rank_Walsh_inversion',
            'p_method': 'exhaustive_sign_flips_of_absolute_rank_ties',
            'nonzero_d': int(len(nz)), 'walsh_count': int(len(w)),
            'ci_warning': ('Walsh inversion nominal coverage assumes continuous symmetric paired differences; '
                           'ties/zeros require caution.')}


def _ha4(a: dict, unpaired: bool = False) -> dict:
    inc = a['included']
    vm, vs, auto = a['V_man'], a['V_semi'], a['a']
    rows, dvals = [], []
    u_man, u_semi = [], []
    for j in range(12):
        mans = vm[:, j]
        sems = vs[:, j]
        paired = inc & (mans >= 0) & (sems >= 0)
        # Same paired epochs for both κ(scorer,auto) metrics.
        if paired.sum() < 20:
            raise ValueError(f'T07_HA4_SCORER_TOO_FEW_EPOCHS={j+1}')
        ka_m = _kappa(mans[paired], auto[paired]); ka_s = _kappa(sems[paired], auto[paired])
        loo, tied, _ = _majority(np.delete(vm, j, axis=1).T)
        ref = paired & ~tied
        kl_m = _kappa(mans[ref], loo[ref]); kl_s = _kappa(sems[ref], loo[ref])
        if any(z is None for z in (ka_m, ka_s, kl_m, kl_s)):
            raise ValueError(f'T07_HA4_KAPPA_UNDEFINED_SCORER={j+1}')
        d = float((ka_s - ka_m) - (kl_s - kl_m))
        row = {'scorer': j+1, 'kappa_auto_man': ka_m, 'kappa_auto_semi': ka_s,
               'kappa_loo_man': kl_m, 'kappa_loo_semi': kl_s,
               'D': d, 'epochs_for_auto_kappa': int(paired.sum()),
               'epochs_for_loo_kappa': int(ref.sum()),
               'loo_ties_excluded': redact_count(paired.sum() - ref.sum())}
        rows.append(row); dvals.append(d)
        u_man.append(ka_m - kl_m); u_semi.append(ka_s - kl_s)
    if not unpaired:
        outcome = _exact_signed_rank(np.asarray(dvals))
        outcome['mode'] = 'PAIRED'
    else:
        method = 'exact'  # T07 directive specifies Mann–Whitney for fallback
        p = mannwhitneyu(u_semi, u_man, alternative='two-sided', method=method)
        outcome = {'mode': 'UNPAIRED', 'p_raw_two_sided': float(p.pvalue),
                   'u_statistic': float(p.statistic),
                   'point_difference_medians': float(np.median(u_semi) - np.median(u_man)),
                   'warning': 'Exact Mann–Whitney reference assumes no ties.'}
    outcome['scorers'] = rows
    outcome['d_values'] = [float(v) for v in dvals]
    outcome['pairing_source'] = [SOURCE_DOI, PSGIPA_DOI]
    return outcome


def _random_effects_fisher(per_psg: list[dict]) -> dict:
    rho = np.asarray([v['rho'] for v in per_psg], float)
    ns = np.asarray([v['n'] for v in per_psg], float)
    if len(rho) != 5 or np.any(ns <= 3) or not np.isfinite(rho).all():
        raise ValueError('T07_S3_FISHER_Z_INPUT_INVALID')
    z = np.arctanh(np.clip(rho, -0.9999999, 0.9999999))
    var = 1/(ns - 3)
    w = 1/var
    mu_fixed = np.sum(w*z)/np.sum(w)
    Q = float(np.sum(w*(z - mu_fixed)**2))
    C = float(w.sum() - np.sum(w**2)/w.sum())
    tau2 = float(max(0., (Q - (len(rho)-1))/C)) if C > 0 else 0.
    wre = 1/(var + tau2)
    mean_z = float(np.sum(wre*z)/wre.sum())
    se = float(np.sqrt(1/wre.sum()))
    from scipy.stats import norm
    p = float(min(1., 2*norm.sf(abs(mean_z/se))))
    return {'rho_pooled': float(np.tanh(mean_z)),
            'ci95': [float(np.tanh(mean_z - 1.96*se)), float(np.tanh(mean_z + 1.96*se))],
            'p_raw': p, 'tau2': tau2, 'Q': Q, 'method': 'DerSimonian-Laird_Fisher_z',
            'n_psg': 5, 'uncertainty_note': 'Exploratory; 5 recordings limit random-effects inference.'}


def _one_psg_description(a: dict, ix: np.ndarray) -> dict:
    eligible = a['included'][ix]
    m = a['m'][ix]
    s7 = a['s7'][ix]
    s10 = a['s10'][ix]
    hman, hsemi = a['hman'][ix], a['hsemi'][ix]
    stage = {}
    for code, name in enumerate(STAGES):
        mask = eligible & (m == code)
        stage[name] = {'n_epochs': redact_count(mask.sum()),
                       'mean_hman': _mean(hman, mask), 'mean_hsemi': _mean(hsemi, mask)}
    fper = _stats_subset(a, ix)
    return {'total_epochs': len(ix), 'included_epochs': int(eligible.sum()),
            'excluded_epochs': redact_count((~eligible).sum()),
            'majority_ties': redact_count(np.sum(eligible & (m < 0))),
            's7_epochs': redact_count(s7.sum()), 's10_epochs': redact_count(s10.sum()),
            'mean_hman': _mean(hman, eligible), 'mean_hsemi': _mean(hsemi, eligible),
            'stage_entropy': stage, 'effects': fper}


def _report_descriptive(a: dict, recs: list[dict], human_range: tuple[float, float]) -> dict:
    inc = a['included']; vm = a['V_man']; vs = a['V_semi']; m = a['m']; auto = a['a']
    human_min, human_max = human_range
    pair_man, pair_nman = _cohen_pairwise(vm[inc])
    pair_semi, pair_nsemi = _cohen_pairwise(vs[inc])
    # Require all 12 manual AND semi votes valid, same epochs for both Fleiss κ.
    complete = inc & np.all(vm >= 0, axis=1) & np.all(vs >= 0, axis=1)
    assert pair_nman == pair_nsemi == 66
    fleiss_man, n_f1 = _fleiss_kappa_exact_12(vm[complete])
    fleiss_semi, n_f2 = _fleiss_kappa_exact_12(vs[complete])
    assert n_f1 == n_f2 == int(complete.sum())
    valid = inc & (m >= 0)
    autok = _kappa(m[valid], auto[valid])
    per_psg = {}
    for rec in recs:
        ix = np.flatnonzero(a['psg_id'] == rec['name'])
        per_psg[rec['name']] = _one_psg_description(a, ix)
    each_stage = {}
    for k, stage in enumerate(STAGES):
        selection = inc & (m == k)
        each_stage[stage] = {'n_epochs': redact_count(selection.sum()),
                             'mean_hman': _mean(a['hman'], selection),
                             'mean_hsemi': _mean(a['hsemi'], selection)}
    complete_man = inc & (a['n_man'] == 12) & np.all(vm == vm[:, :1], axis=1)
    complete_semi = inc & (a['n_semi'] == 12) & np.all(vs == vs[:, :1], axis=1)
    tert = a['tert']
    tert_out = {str(i): {'epochs': int(np.sum(inc & (tert==i))),
                          'mean_delta_f': _mean(a['df'], inc & (tert==i))}
                for i in range(3)}
    if any(d['epochs']==0 for d in tert_out.values()):
        # No alternate cut points permitted after preregistration.
        raise RuntimeError('T07_PREREG_TERTILE_EMPTY_STOP_NO_REDEFINITION')
    s7mask = a['s7']; s10mask = a['s10']
    return {
        'R': {'mean_66_pairwise_cohen_manual': pair_man,
              'mean_66_pairwise_cohen_semi': pair_semi,
              'fleiss_kappa_manual': fleiss_man, 'fleiss_kappa_semi': fleiss_semi,
              'pairwise_pairs': pair_nman, 'fleiss_complete_paired_epochs': n_f1,
              'reference_manual': .76, 'reference_semi': .80,
              'cohen_minus_reference_manual': pair_man-.76,
              'cohen_minus_reference_semi': pair_semi-.80,
              'REPRO_FLAG': abs(pair_man-.76)>.03 or abs(pair_semi-.80)>.03,
              'note': 'Pooled 5 PSG per scorer-pair Cohen mean; reference paper may summarize differently.'},
        'D': {'percent_all_12_agree_manual': float(100*complete_man.sum()/inc.sum()),
              'percent_all_12_agree_semi': float(100*complete_semi.sum()/inc.sum()),
              'mean_hman': _mean(a['hman'], inc), 'mean_hsemi': _mean(a['hsemi'], inc),
              'stage_entropy': each_stage, 'per_psg': per_psg,
              'kappa_auto_vs_manual_majority': autok,
              'manual_majority_ties_excluded': redact_count(np.sum(inc & (m < 0))),
              'auto_position_vs_human_loo_T06_range': (
                  'below' if autok is not None and autok < human_min else
                  'above' if autok is not None and autok > human_max else 'inside'),
              'human_loo_T06_range': [human_min,human_max]},
        'thresholds': a['thresholds'], 'tertile': tert_out,
        'S7_n': int(s7mask.sum()), 'S10_n': int(s10mask.sum()),
        'S7_underpowered': bool(s7mask.sum() < 30),
    }


def run_partA(root: Path, t06_audit: Path, cache: Path, *, ha4_mode: str='PAIRED',
              n_boot: int = N_BOOT) -> dict:
    if ha4_mode not in ('PAIRED','UNPAIRED'):
        raise ValueError('T07_HA4_UNKNOWN_PAIRING_MODE')
    frozen = _check_frozen(t06_audit, root)
    targets = {'votes': cache / 't07_votes.npz', 'report': cache / 't07_partA.json'}
    if any(target.exists() for target in targets.values()):
        raise FileExistsError('T07_ALREADY_ANALYZED_REFUSE_RERUN_OR_OVERWRITE')
    recs = _load_all(root)
    a = _compute_arrays(recs)
    inc = a['included']; by_psg = _recording_indices(a)
    t06 = json.loads(t06_audit.read_text(encoding='utf8'))
    human_range = (float(t06['D']['human_loo_min']),float(t06['D']['human_loo_max']))
    descr = _report_descriptive(a, recs, human_range)
    observed = _stats_subset(a, np.flatnonzero(inc))
    per_psg = {rec['name']: _stats_subset(a, np.flatnonzero(a['psg_id']==rec['name']))
               for rec in recs}
    primary_boot = _bootstrap(a, n_boot, 10, seed=SEED)
    sensitive20 = _bootstrap(a, n_boot, 20, seed=SEED)
    sensitive40 = _bootstrap(a, n_boot, 40, seed=SEED)
    # S3: Spearman(Delta_f,H_man) per PSG, DL random effects Fisher-z.
    s3_psg = []
    for rec in recs:
        ix = np.flatnonzero((a['psg_id']==rec['name']) & inc)
        rho = spearmanr(a['df'][ix], a['hman'][ix]).statistic
        if not np.isfinite(rho):
            raise RuntimeError(f'T07_S3_SPEARMAN_UNDEFINED={rec["name"]}')
        s3_psg.append({'psg':rec['name'],'n':len(ix),'rho':float(rho)})
    s3 = {'per_psg': s3_psg, 'pooled': _random_effects_fisher(s3_psg)}
    ha4 = _ha4(a, unpaired=(ha4_mode == 'UNPAIRED'))
    inference = {}
    for key in observed:
        inference[key] = {'estimate': observed[key], 'per_psg': {k: v[key] for k,v in per_psg.items()},
                          'ci95_block10': primary_boot[key]['ci'],
                          'p_raw_block10': primary_boot[key].get('p_raw'),
                          'valid_bootstraps_block10': primary_boot[key]['valid_replicates'],
                          'ci95_block20': sensitive20[key]['ci'],
                          'ci95_block40': sensitive40[key]['ci'],
                          'valid_bootstraps_block20': sensitive20[key]['valid_replicates'],
                          'valid_bootstraps_block40': sensitive40[key]['valid_replicates']}
    if observed['HA2'] is None or observed['HA3'] is None or observed['HA1'] is None:
        raise RuntimeError('T07_PREREG_PRIMARY_METRIC_UNDEFINED_NO_REDEFINITION')
    report = {'task': 'P10-T07', 'preregistration': {'locked': True,
                   'date': '2026-11-15', 'stage': 'PART_A_FIRST_SEMIAUTO_AUTO_ANALYSIS',
                   'frozen_definitions': True, 'main_family': list(PREDEFINED_FAMILY),
                   'holm_status': 'DEFERRED_TO_T09', 'seed': SEED,
                   'bootstrap': {'type':'two_stage_PSG_with_replacement_circular_moving_block',
                                 'replicates':n_boot,'blocks':[10,20,40],
                                 'note':'Blocks sample the original 30-s timeline; missing-vote exclusion is applied after resampling.'},
                   'ha4_mode': ha4_mode},
              'provenance': {'t06_audit_sha256': frozen['t06_audit_sha256'],
                             'source_doi': PSGIPA_DOI, 'original_study_doi': SOURCE_DOI},
              'sample': {'n_psg':5, 'total_epochs':len(a['a']),
                         'included_epochs':int(inc.sum()),
                         'excluded_epochs':redact_count((~inc).sum()),
                         'per_psg': {rec['name']: {
                             'total':len(rec['a']),
                             'included':int(np.sum(inc & (a['psg_id']==rec['name']))),
                             'excluded':redact_count(np.sum((~inc) & (a['psg_id']==rec['name']))),
                             'invalid_auto':redact_count(np.sum((rec['a']<0)))} for rec in recs}},
              'R':descr['R'],'D':descr['D'],
              'HA1':inference['HA1'],
              'HA2':{**inference['HA2'], 'thresholds':descr['thresholds'],
                     'tertile':descr['tertile']},
              'HA3':{**inference['HA3'],
                     's7_n':redact_count(descr['S7_n']),
                     's10_n':redact_count(descr['S10_n']),
                     'HA3_UNDERPOWERED':descr['S7_underpowered'],
                     'S10_effect':inference['HA3_S10']},
              'HA4':ha4,
              'S1':{'auto_agrees_manual_majority':inference['S1_auto_agrees'],
                    'auto_disagrees_manual_majority':inference['S1_auto_disagrees']},
              'S2':{'mean_delta_f_S7':inference['HA3'], 'mean_delta_g_S7':inference['S2_delta_g_S7']},
              'S3':s3,
              'limitations': ['Five PSGs only; clustering and scorer dependence limit population inference.',
                              'Automatic annotations are an algorithm output, not independent ground truth.',
                              'Manual and semi-automatic scorings were performed by same scorers, manual first.',
                              'HA3 refers to disagreement from manual majority, not independently verified algorithm errors.'],
              'training_executed':False,'model_prediction_files_read':False}
    # Do not publish any values/artifacts until the entire analysis succeeds.
    cache.mkdir(parents=True, exist_ok=True)
    staged = {}
    published = []
    try:
        with tempfile.NamedTemporaryFile(dir=cache, suffix='.npz', prefix='.t07votes-', delete=False) as f:
            p = Path(f.name)
        staged['votes'] = p
        np.savez_compressed(p, V_man=a['V_man'][inc].astype('i1'),
                            V_semi=a['V_semi'][inc].astype('i1'), a=a['a'][inc].astype('i1'),
                            psg_id=a['psg_id'][inc], epoch_idx=a['epoch_idx'][inc].astype('i4'))
        with tempfile.NamedTemporaryFile(dir=cache, suffix='.json', prefix='.t07report-',
                                         mode='w', encoding='utf8', delete=False) as f:
            staged['report'] = Path(f.name)
            json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.flush(); os.fsync(f.fileno())
        if any(target.exists() for target in targets.values()):
            raise FileExistsError('T07_OUTPUT_RACE_REFUSE_OVERWRITE')
        # fs exclusive-create provides no-overwrite; prevent partial writes on errors.
        for label in ('votes','report'):
            with open(staged[label], 'rb') as inp:
                with open(targets[label], 'xb') as out:
                    published.append(targets[label])
                    for block in iter(lambda:inp.read(1024*1024), b''):
                        out.write(block)
                    out.flush(); os.fsync(out.fileno())
    except Exception:
        # Roll back only files exclusively created in this attempt.
        for created in published:
            if created.exists(): created.unlink()
        raise
    finally:
        for p in staged.values():
            if p.exists():p.unlink()
    report['outputs'] = {label:{'path':str(dest), 'sha256':file_sha256(dest)}
                         for label,dest in targets.items()}
    return report
