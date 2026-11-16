"""P10-T03 synthetic-only CNN and T01/raw alignment regression tests."""
from __future__ import annotations

import tempfile
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
sys.path.insert(0, str(PROJECT / 'directives'))
from model_cnn import TinyCNN1D
from extract_raw import extract_edf_raw, _extract_with_details, _mask_against_features
from extract_features import extract_edf_pair, _read_eeg, compute_epoch_features
from test_t01_synthetic import _write_fake_pair
from train_cnn import SleepRawDataset, _scores


def main() -> None:
    torch.manual_seed(42)
    torch.set_num_threads(2)
    rng = np.random.default_rng(42)
    X = torch.from_numpy(rng.normal(size=(100, 1, 3000)).astype('float32'))
    y = torch.from_numpy(rng.integers(0, 5, size=100, dtype=np.int64))
    model = TinyCNN1D(5)
    logits = model(X)
    assert logits.shape == (100, 5) and torch.isfinite(logits).all()
    params = sum(p.numel() for p in model.parameters())
    assert params == 84837, f'Expected 84837 parameters, got {params}'
    loss = torch.nn.CrossEntropyLoss()(logits, y)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss).all()
    print(f'SYNTHETIC_CNN_100X1X3000_FORWARD_BACKWARD=PASS;PARAMS={params}', flush=True)

    with tempfile.TemporaryDirectory(prefix='p10_t03_synthetic_') as path:
        root = Path(path)
        psg, hyp = _write_fake_pair(root)
        # Make a labeled, entirely zero EEG epoch to trigger exactly the
        # T01 PSD rejection. Cannot use a compressed raw index guess here.
        with psg.open('r+b') as fh:
            fh.seek(512 + 4*3000*2)
            fh.write(b'\x00' * (3000*2))
        # Reproduce the PC-A HF0 failure: this constant digital epoch has
        # nonzero PSD at T01 float64 precision but zero PSD after float32.
        with psg.open('r+b') as fh:
            fh.seek(512 + 3*3000*2)
            fh.write(np.full(3000, -24000, dtype='<i2').tobytes())
        eeg64, _, _, _ = _read_eeg(str(psg))
        vec_float64 = compute_epoch_features(eeg64[3*3000:4*3000], 100.)
        assert vec_float64.shape == (10,)
        try:
            compute_epoch_features(eeg64[3*3000:4*3000].astype(np.float32).astype(np.float64), 100.)
        except ValueError:
            pass
        else:
            raise AssertionError('Quantization-sensitive synthetic epoch no longer reproduces HF0 failure')
        result_t01 = extract_edf_pair(str(psg), str(hyp), 30)
        assert result_t01['rejected_feature_epochs'] == 1
        original = _extract_with_details(str(psg), str(hyp))
        a, y_raw = extract_edf_raw(str(psg), str(hyp))
        assert a.shape == (8,3000) and len(y_raw) == 8
        valid = result_t01['labels'] >= 0
        f1, y1 = result_t01['features'][valid], result_t01['labels'][valid]
        mask, excluded = _mask_against_features(original, f1, y1)
        assert excluded == 1 and int(mask.sum()) == 7
        assert original['epoch_indices'][mask].tolist() == [0,1,2,3,5,6,7]
        print('SYNTHETIC_T01_EXACT_INDEX_ALIGNMENT_WITH_ONE_BAD_PSD=PASS', flush=True)
        print('SYNTHETIC_FLOAT64_VS_FLOAT32_PSD_COUNT_MISMATCH_FIXED=PASS', flush=True)
        # Row count and labels alone are insufficient when stages repeat.
        # Ensure a mismatched T01 feature cache aborts rather than guessing.
        tampered = f1.copy()
        tampered[0, 0] += np.float32(2.0)
        try:
            _mask_against_features(original, tampered, y1)
        except ValueError as exc:
            assert 'T01_FLOAT64_RECOMPUTED_FEATURES_DIFFER_FROM_FROZEN_H5' in str(exc)
        else:
            raise AssertionError('Tampered frozen T01 feature row was accepted')
        print('SYNTHETIC_FROZEN_T01_FEATURE_MISMATCH_REJECTED=PASS', flush=True)
        raw_h5 = root / 'sleep_edfx_raw.h5'
        feat_h5 = root / 'sleep_edfx_features.h5'
        with h5py.File(raw_h5, 'x') as rd, h5py.File(feat_h5, 'x') as fd:
            rg = rd.create_group('data').create_group('SC4001E0-PSG')
            rg.create_dataset('epochs', data=original['epochs'][mask])
            rg.create_dataset('labels', data=original['labels'][mask])
            rg.create_dataset('epoch_indices', data=original['epoch_indices'][mask])
            rm = rd.create_group('meta')
            rm.create_dataset('fs', data=100.)
            rm.create_dataset('epoch_sec', data=30.)
            fg = fd.create_group('data').create_group('SC4001E0-PSG')
            fg.create_dataset('features', data=f1)
            fg.create_dataset('labels', data=y1)
        ds = SleepRawDataset(str(raw_h5), ['SC4001E0-PSG'], features_h5_path=str(feat_h5))
        # T02/T03 also impose the frozen -15 log-PSD runtime filter.
        low_power = np.sum(f1[:, :4], axis=1) < -15.0
        assert len(ds) == int((~low_power).sum())
        assert ds.psd_filtered == int(low_power.sum())
        xb, yb = ds[0]
        assert xb.shape == (1, 3000) and yb.item() == 0 and torch.isfinite(xb).all()
        metrics = _scores(np.array([0,1,2,3,4]), np.array([0,1,2,3,4]))
        assert metrics['kappa'] == 1. and metrics['macro_f1'] == 1.
        print('SYNTHETIC_RAW_H5_DATASET_AND_METRICS=PASS', flush=True)
    print('SYNTHETIC_TEST_EXIT_CODE=0', flush=True)


if __name__ == '__main__':
    main()
