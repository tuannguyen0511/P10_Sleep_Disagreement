"""P10-T06 tests using ONLY synthetic labels, no patient data or model training."""
from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os
import sys
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
import audit_t06 as a


def _test_loo() -> None:
    # Exact synthetic example: scorer 1 agrees with the other two at both
    # untied epochs; scorer 2 has kappa 0.4 against the other-two majority.
    votes = np.asarray([[0,0,1,1],[0,1,1,1],[0,0,0,1]], dtype=np.int8)
    others = np.delete(votes, 0, axis=0)
    majority, tie, _ = a._majority(others)
    assert np.array_equal(tie, [False, True, True, False])
    assert a._kappa(majority[~tie], votes[0,~tie]) == 1.0
    majority2, tie2, _ = a._majority(np.delete(votes, 1, axis=0))
    assert abs(a._kappa(majority2[~tie2], votes[1,~tie2]) - 0.4) < 1e-12
    print('SYNTHETIC_T06_1_EXACT_LOO_KAPPA=PASS')


def _test_wake() -> None:
    # 100 W, 20 N2, 120 W; preserve 60 W on each edge and all N2.
    y = np.r_[np.zeros(100, dtype='i1'), np.full(20, 2, dtype='i1'),
              np.zeros(120, dtype='i1')]
    ix = np.arange(len(y), dtype='i4')
    keep = a.wake_trim_mask(y, ix)
    assert len(y) == 240 and keep.sum() == 140
    assert keep[:40].sum() == 0 and keep[40:100].sum() == 60
    assert keep[100:120].sum() == 20 and keep[120:180].sum() == 60
    # Existing gaps in original epoch sequence must not shift time.
    removed_idx = np.delete(ix, [45, 46, 47])
    removed_y = np.delete(y, [45, 46, 47])
    mask = a.wake_trim_mask(removed_y, removed_idx)
    assert mask.sum() == 137
    print('SYNTHETIC_T06_2_WAKE_30MIN_ORIGINAL_INDEX=PASS')


def _test_proper() -> None:
    q = np.asarray([[1.,0,0,0,0], [.2,.2,.2,.2,.2],
                    [.6,.1,.1,.1,.1]], dtype=np.float64)
    r = a.proper_scores(q, q)
    assert abs(r['kl_q_parallel_p']) < 1e-12
    assert abs(r['soft_brier']) < 1e-12
    assert r['soft_nll'] > 0
    assert a.redact_count(0) == 0 and a.redact_count(6) == '<10' and a.redact_count(10) == 10
    print('SYNTHETIC_T06_3_PROPER_SCORE_KL_ZERO=PASS')


def _test_prereg() -> None:
    assert a.PREREG_LOCK is True
    # Synthetic metadata-only stand-in, never a real EDF/label read.
    with TemporaryDirectory(prefix='p10_t06_lock_') as d:
        root = Path(d)
        for src in ('manual','semiauto','auto'):
            (root/'Annotations'/src).mkdir(parents=True)
        (root/'PSG').mkdir()
        pairs = []
        for i in range(1,6):
            p = root/'PSG'/f'SN{i}_SleepStages.edf'
            p.touch()
            manual = []
            for scorer in range(1,13):
                for src in ('manual','semiauto'):
                    fp = root/'Annotations'/src/f'{p.stem}_{src}_scorer{scorer}.edf'
                    fp.touch()
                    if src == 'manual':
                        manual.append(fp)
            (root/'Annotations'/'auto'/f'{p.stem}_auto.edf').touch()
            pairs.append((p, manual))
        def fake_annot(file, hdr, n_epoch):
            return {'raw_label_counts': {'Sleep stage W': 10},
                    'mapped_label_counts': {'W': 10},
                    'stage_events': 10, 'stage_epoch_coverage_nominal': 10,
                    'max_onset_or_duration_grid_error_s': 0.,
                    'header_time_offset_s': 0.,
                    'stage_intervals_outside_psg': 0,
                    'file_grid_aligned': True, 'expected_psg_epochs': n_epoch}
        with patch.object(a, '_discover', return_value=pairs), \
             patch.object(a, '_eeg_channel_header',
                          return_value=({'n_records':10,'record_sec':30},0,256.,'EEG F4-M1')), \
             patch.object(a, '_inspect_one_annotation', side_effect=fake_annot):
            output = a.inspect_annotation_structure(root)
        assert output['file_counts'] == {'manual':60,'semiauto':60,'auto':5}
        assert output['misaligned_grid_files'] == 0
        assert output['unknown_stage_terms'] == []
        def assert_no_epoch_arrays(obj):
            assert not isinstance(obj, np.ndarray)
            if isinstance(obj, dict):
                assert not any(k in {'epoch_labels', 'labels_per_epoch', 'votes', 'labels_soft',
                                     'labels_hard', 'annotation_entropy'} for k in obj)
                for v in obj.values():assert_no_epoch_arrays(v)
            if isinstance(obj, list):
                for v in obj:assert_no_epoch_arrays(v)
        assert_no_epoch_arrays(output)
    print('SYNTHETIC_T06_4_PREREG_LOCK_STRUCTURE_ONLY=PASS')


def _test_comparator() -> None:
    original={'h1':{'rho':.123456789,'ci':[.1,.2]}, 'h2':{'pass':False}}
    same={'h1':{'rho':.123456789 + 1e-10,'ci':[.1,.2]}, 'h2':{'pass':False}}
    diff, errors=a._compare_recursively(original,same)
    assert diff<1e-6 and not errors
    same['h1']['rho']=.3
    _, errors=a._compare_recursively(original,same)
    assert errors and errors[0]['key']=='h1.rho'
    print('SYNTHETIC_T06_5_FROZEN_AUDIT_1E_6=PASS')


def main() -> int:
    _test_loo()
    _test_wake()
    _test_proper()
    _test_prereg()
    _test_comparator()
    print('SYNTHETIC_T06_ALL_REQUIRED_4_AND_EXTRA_1=PASS')
    print('TRAINING_EXECUTED=NO;REAL_EDF_READ=NO;PSGIPA_SEMIAUTO_AUTO_COMPARISONS=NO')
    return 0


if __name__ == '__main__':
    try:raise SystemExit(main())
    except Exception as exc:
        print(f'SYNTHETIC_T06_FAILED={type(exc).__name__}:{exc}',flush=True)
        raise SystemExit(1)
