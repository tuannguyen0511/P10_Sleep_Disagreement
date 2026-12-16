#!/usr/bin/env python3
"""Synthetic checks for P10-T13, without patient data or file writes."""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from partA_t07 import _compute_arrays, _ha4, _exact_signed_rank
from analysis_t13 import variants, display_count, infer_variant


def _sample(*, introduce_ties=False):
    rng = np.random.default_rng(20261208)
    n = 360
    stage = rng.integers(0, 5, n, dtype=np.int8)
    auto = stage.copy()
    change_auto = rng.random(n) < 0.15
    auto[change_auto] = (auto[change_auto] + 1) % 5
    # Every manual scorer uses same stage, so all 11-scorer LOO votes are
    # unambiguous, with 12 valid paired votes throughout the baseline test.
    vm = np.tile(stage[:, None], (1, 12))
    vs = vm.copy()
    for j in range(12):
        change = rng.random(n) < (0.07 + 0.01 * j)
        vs[change, j] = (vs[change, j] + (j % 4 + 1)) % 5
    if introduce_ties:
        vm[:20, :5] = 0
        vm[:20, 5:10] = 1
        vm[:20, 10:] = 2
        vm[20:24, 0] = -1  # still >=10 manual votes per epoch
    a = _compute_arrays([{'name':'synthetic', 'V_man':vm, 'V_semi':vs,
                          'a':auto, 'epoch_idx':np.arange(n)}])
    assert np.all(a['included'])
    return a


def run_tests():
    # (a) No missing votes or LOO ties: per-scorer matched-mask D equals
    # the frozen T07 original four-kappa contrast up to floating error.
    a = _sample()
    old = _ha4(a)
    rows, n_global = variants(a, old)
    assert n_global == len(a['a'])
    assert all(r['n_mask_scorer'] == n_global for r in rows)
    assert max(abs(r['D_mask_scorer']-r['D_original']) for r in rows) <= 1e-9
    assert max(abs(r['D_mask_global']-r['D_original']) for r in rows) <= 1e-9
    print('T13_TEST_A_COMPLETE_NO_TIE_H2_EQUALS_T07=PASS')

    # (b) Symmetric null-effect paired differences: zero HL and
    # half the scorers positive. T07's EXACT test is reused.
    null_d = np.r_[-np.arange(1,7), np.arange(1,7)] * 0.01
    null_inference = _exact_signed_rank(null_d)
    assert abs(null_inference['hodges_lehmann']) < 1e-12
    assert sum(null_d > 0) == 6
    assert null_inference['p_raw_two_sided'] >= 0.5
    assert display_count(6) == '<10' and display_count(0) == 0
    assert display_count(10) == 10
    print('T13_TEST_B_NULL_EFFECT_HL_ZERO_SIX_POSITIVE=PASS')

    # (c) Mixed votes with ties and missing valid votes shrink
    # the global mask; global n must not exceed any per-scorer n.
    a = _sample(introduce_ties=True)
    old = _ha4(a)
    rows, n_global = variants(a, old)
    assert n_global <= min(r['n_mask_scorer'] for r in rows)
    assert n_global < len(a['a'])
    for field in ('D_mask_scorer', 'D_mask_global', 'D_raw_agreement'):
        output = infer_variant(rows, field)
        assert np.isfinite(output['HL'])
        assert 0 <= output['p_exact_two_sided'] <= 1
    print('T13_TEST_C_GLOBAL_MASK_SUBSET_AND_INFERENCE=PASS')
    print('T13_SYNTHETIC_PASS=YES;REAL_DATA_USED=NO;TRAINING=NO')


if __name__ == '__main__':
    run_tests()
