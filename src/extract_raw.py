"""P10-T03 raw 30-s Sleep-EDFx EEG cache, precisely aligned to frozen T01.

Only reads Sleep-EDFx and the T01 feature cache. Never reads PSG-IPA.
The T01 feature cache silently drops some bad-PSD epochs; aligning only by
compressed row number is unsafe. Reproduce the T01 valid-row mask for groups
with a count mismatch, and verify exact class labels before publishing.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from fractions import Fraction
from pathlib import Path
import math
import os
import shutil
import time

import h5py
import numpy as np
from scipy.signal import resample_poly

from extract_features import (
    _pair_files, _parse_edf_header, _channel_array, _read_stage_annotations,
    _epoch_stage_labels, _edf_start, _read_eeg, compute_epoch_features,
)

RAW_FS = 100.0
EPOCH_SEC = 30
SAMPLES = 3000


def _read_eeg_allow_resample(psg_path: str) -> tuple[np.ndarray, float, str, dict]:
    """Read only selected EEG channel, using original EDF physical calibration."""
    header = _parse_edf_header(psg_path)
    labels = header["labels"]
    candidates = [i for i, lab in enumerate(labels) if lab.casefold() == 'eeg fpz-cz']
    if not candidates:
        candidates = [i for i, lab in enumerate(labels) if lab.casefold().startswith('eeg')]
    if not candidates:
        raise ValueError(f'No EEG channel: {Path(psg_path).name}')
    i = candidates[0]
    if header["record_sec"] <= 0:
        raise ValueError('Zero-duration PSG forbidden')
    fs = header['samples_per_record'][i] / header['record_sec']
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError('Invalid sampling frequency')
    try:
        p_min, p_max = float(header['phys_min'][i]), float(header['phys_max'][i])
        d_min, d_max = float(header['dig_min'][i]), float(header['dig_max'][i])
    except (TypeError, ValueError) as exc:
        raise ValueError('Invalid EEG calibration fields') from exc
    if not np.all(np.isfinite((p_min, p_max, d_min, d_max))) or d_min == d_max:
        raise ValueError('Invalid EEG calibration interval')
    digital = _channel_array(header, i)
    eeg = (digital.astype(np.float64) - d_min) * (p_max - p_min) / (d_max - d_min) + p_min
    if not np.isfinite(eeg).all():
        raise ValueError('Nonfinite calibrated EEG')
    return eeg, float(fs), labels[i], header


def _extract_with_details(psg_path: str, ann_path: str) -> dict:
    eeg, original_fs, channel, psg_hdr = _read_eeg_allow_resample(psg_path)
    events, hyp_hdr = _read_stage_annotations(ann_path)
    try:
        offset = (_edf_start(hyp_hdr) - _edf_start(psg_hdr)).total_seconds()
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError('PSG/hypnogram header time alignment failed') from exc
    if abs(offset) > 86400:
        raise ValueError('PSG/hypnogram offset exceeds 1 day')

    # T01 evaluates original-rate 30-second epochs. All known Sleep-EDFx
    # EEG inputs are 100 Hz; this branch supports an unexpected EEG fs but
    # alignment to T01 is still required and can fail safely.
    if not math.isclose(original_fs, RAW_FS, abs_tol=1e-6, rel_tol=0.):
        ratio = Fraction(RAW_FS / original_fs).limit_denominator(10000)
        if not math.isclose(original_fs * ratio.numerator / ratio.denominator,
                            RAW_FS, abs_tol=1e-5, rel_tol=0.):
            raise ValueError(f'Cannot represent resample ratio for fs={original_fs}')
        eeg = resample_poly(eeg, ratio.numerator, ratio.denominator)
    n_epochs = len(eeg) // SAMPLES
    if n_epochs < 1:
        raise ValueError('No full 30-s epochs')
    labels_all = _epoch_stage_labels(n_epochs, EPOCH_SEC, events, offset)
    keep = labels_all >= 0
    original_epoch_indices = np.flatnonzero(keep).astype(np.int32)
    if not len(original_epoch_indices):
        raise ValueError('No staged 30-second epochs')
    # Copy only scored epochs; do not retain all PSG channels or epoch arrays.
    ep = np.asarray(eeg[:n_epochs*SAMPLES].reshape(n_epochs, SAMPLES)[keep], dtype=np.float32)
    if not np.isfinite(ep).all():
        raise ValueError('Nonfinite raw epoch')
    return {
        'epochs': ep, 'labels': labels_all[keep].astype(np.int8),
        'epoch_indices': original_epoch_indices, 'fs': RAW_FS,
        'original_fs': original_fs, 'channel': channel,
        'total_epochs': int(n_epochs), 'excluded_unscored': int((~keep).sum()),
        'offset': offset, 'psg_path': str(psg_path),
    }


def extract_edf_raw(psg_path: str, ann_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (N,3000) float32 raw epochs and (N,) int8 labels, excluding -1.

    Direct extraction does NOT apply the T01 PSD-failure mask. For precisely
    aligned raw H5 use process_dataset_raw(), which checks frozen T01 features.
    """
    result = _extract_with_details(psg_path, ann_path)
    return result['epochs'], result['labels']


def _worker(pair: tuple[str, str]) -> tuple[str, dict]:
    psg, hyp = pair
    return Path(psg).stem, _extract_with_details(psg, hyp)


def _mask_against_features(result: dict, feat: np.ndarray, expected_labels: np.ndarray) -> tuple[np.ndarray, int]:
    """Recover the *exact* T01 PSD validity mask using original float64 EEG.

    T01 runs Welch on physically calibrated float64 EDF samples and only then
    stores 10 features as float32. T03 raw epochs are float32 for the CNN.
    Casting the raw epoch back to float64 does NOT recover the original values:
    quantization can change Welch's zero-power decision for constant signals.

    For recordings without missing rows, verify labels and dimensions normally.
    For a row-count mismatch, reopen the same Sleep-EDFx PSG with T01's frozen
    _read_eeg() reader and recompute features on float64 *before* any float32
    conversion. Recovered features must match the locked T01 H5 byte-for-byte,
    and labels must match too. Never guess a dropped index from adjacent labels.
    """
    raw = result['epochs']
    labels = result['labels']
    if len(raw) < len(expected_labels):
        raise ValueError('T01 has more epochs than raw. Refuse ambiguous alignment')
    if feat.shape != (len(expected_labels), 10):
        raise ValueError('Frozen T01 feature dimensions differ')
    if len(result['epoch_indices']) != len(raw):
        raise ValueError('Raw epoch indices and raw rows differ')

    if len(raw) == len(expected_labels):
        keep = np.ones(len(raw), dtype=bool)
    else:
        source = result.get('psg_path')
        if not source:
            raise ValueError('T01_FLOAT64_SOURCE_PATH_MISSING; refuse approximate PSD mask')
        eeg64, fs64, _, _ = _read_eeg(source)  # T01 reader and calibration, unchanged
        if not math.isclose(fs64, RAW_FS, abs_tol=1e-6, rel_tol=0):
            raise ValueError('T01_FLOAT64_SAMPLE_RATE_MISMATCH')
        if len(eeg64) // SAMPLES != result['total_epochs']:
            raise ValueError('T01_FLOAT64_EPOCH_GRID_MISMATCH')
        keep = np.zeros(len(raw), dtype=bool)
        recovered_features: list[np.ndarray] = []
        for j, idx in enumerate(result['epoch_indices']):
            start = int(idx) * SAMPLES
            end = start + SAMPLES
            # Do not replace these float64 samples with result['epochs'][j].
            x64 = eeg64[start:end]
            if len(x64) != SAMPLES:
                raise ValueError('T01_FLOAT64_EPOCH_SLICE_INCOMPLETE')
            try:
                features = compute_epoch_features(x64, fs64)
            except ValueError:
                continue
            keep[j] = True
            recovered_features.append(features)
        del eeg64
        if int(keep.sum()) != len(expected_labels):
            raise ValueError('T01 epoch-count mismatch after ORIGINAL float64 PSD recheck')
        reconstructed = np.asarray(recovered_features, dtype=np.float32)
        if not np.array_equal(reconstructed, feat[:]):
            raise ValueError('T01_FLOAT64_RECOMPUTED_FEATURES_DIFFER_FROM_FROZEN_H5')

    if not np.array_equal(labels[keep], expected_labels):
        raise ValueError('T01 labels disagree with raw labels: stop, no positional guess')
    return keep, int(len(raw) - keep.sum())


def _publish_no_replace(temp: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f'REFUSE_OVERWRITE={output}')
    try:
        os.link(temp, output)
    except OSError:
        with temp.open('rb') as inp, output.open('xb') as dst:
            shutil.copyfileobj(inp, dst, length=16*1024*1024)
            dst.flush()
            os.fsync(dst.fileno())


def process_dataset_raw(edfx_dir: str, h5_out: str, workers: int = 4) -> None:
    """Cache raw epochs with identical groups, rows and labels as locked T01."""
    if workers < 1 or workers > 8:
        raise ValueError('workers must be in [1, 8]')
    root = Path(edfx_dir)
    output = Path(h5_out)
    feat_path = output.with_name('sleep_edfx_features.h5')
    if output.exists():
        raise FileExistsError(f'REFUSE_OVERWRITE_EXISTING_RAW_H5={output}')
    if not feat_path.is_file():
        raise FileNotFoundError(f'REQUIRED_T01_FEATURE_H5_MISSING={feat_path}')
    pairs, warnings = _pair_files(root)
    if warnings or len(pairs) != 197:
        raise ValueError(f'EXPECTED_197_UNIQUE_PAIRS; actual={len(pairs)}; warnings={len(warnings)}')
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(f'.{output.name}.partial.{os.getpid()}')
    if temp.exists():
        raise FileExistsError(f'EXISTING_RAW_PARTIAL_STOP={temp}')
    start = time.perf_counter()
    successes = 0
    fails: list[str] = []
    total_rows = 0
    rescued = 0
    try:
        with h5py.File(feat_path, 'r') as prior, h5py.File(temp, 'x') as out:
            feature_keys = set(prior['data'].keys())
            expected_keys = {psg.stem for psg, _ in pairs}
            if feature_keys != expected_keys:
                raise RuntimeError('T01 groups differ from Sleep-EDFx pairs; stop')
            data = out.create_group('data')
            meta = out.create_group('meta')
            meta.create_dataset('fs', data=np.float64(RAW_FS))
            meta.create_dataset('epoch_sec', data=np.float32(EPOCH_SEC))
            meta.create_dataset('label_map', data='W:0,N1:1,N2:2,N3:3,REM:4', dtype=h5py.string_dtype('utf-8'))
            meta.attrs['source'] = 'Sleep-EDFx 1.0.0 ONLY'
            meta.attrs['alignment'] = 'Exact T01 retained row order and PSD-exclusion mask'
            meta.attrs['T01_reference'] = feat_path.name
            print(f'RAW_PAIR_PREFLIGHT={len(pairs)};WORKERS={workers};WARNINGS={len(warnings)}', flush=True)
            with ProcessPoolExecutor(max_workers=workers) as pool:
                # Bound in-flight EEG buffers. Submitting all 197 jobs at once
                # may keep gigabytes of completed future results in memory.
                todo = iter(pairs)
                tasks = {}

                def enqueue_one():
                    try:
                        psg, hyp = next(todo)
                    except StopIteration:
                        return False
                    job = pool.submit(_worker, (str(psg), str(hyp)))
                    tasks[job] = psg.name
                    return True

                for _ in range(workers * 2):
                    enqueue_one()
                while tasks:
                    job = next(as_completed(tasks))
                    name = tasks.pop(job)
                    enqueue_one()
                    try:
                        key, result = job.result()
                        group_feat = prior['data'][key]
                        labels_expected = group_feat['labels'][:]
                        mask, bad_psd = _mask_against_features(
                            result, group_feat['features'], labels_expected)
                        gp = data.create_group(key)
                        gp.create_dataset('epochs', data=result['epochs'][mask],
                                          dtype='f4', compression='lzf', chunks=(min(64, len(labels_expected)), SAMPLES))
                        gp.create_dataset('labels', data=result['labels'][mask], dtype='i1', compression='lzf')
                        gp.create_dataset('epoch_indices', data=result['epoch_indices'][mask], dtype='i4')
                        gp.attrs['channel'] = result['channel']
                        gp.attrs['fs_Hz'] = result['fs']
                        gp.attrs['total_epochs'] = result['total_epochs']
                        gp.attrs['T01_bad_psd_excluded'] = bad_psd
                        gp.attrs['excluded_unscored'] = result['excluded_unscored']
                        gp.attrs['hyp_psg_start_offset_s'] = result['offset']
                        total_rows += int(mask.sum())
                        rescued += bad_psd
                        successes += 1
                        if successes % 20 == 0:
                            print(f'RAW_PROGRESS={successes}/{len(pairs)};FAILURES={len(fails)}', flush=True)
                    except Exception as exc:
                        msg = f'{name}:{type(exc).__name__}:{exc}'
                        fails.append(msg)
                        print(f'RAW_WARNING_PARSE_ERROR={msg}', flush=True)
            if successes != len(pairs):
                raise RuntimeError(f'RAW_EXTRACTION_INCOMPLETE={successes}/{len(pairs)};FAILURES={len(fails)}')
            if total_rows != int(sum(prior['data'][k]['labels'].shape[0] for k in feature_keys)):
                raise RuntimeError('RAW_H5_TOTAL_ROWS_DIFFER_FROM_T01')
            out.flush()
        _publish_no_replace(temp, output)
        with h5py.File(output, 'r') as rd:
            if len(rd['data']) != len(pairs) or sum(len(rd['data'][g]['labels']) for g in rd['data']) != total_rows:
                raise RuntimeError('RAW_H5_READBACK_INVALID')
        print('P10_T03_RAW_EXTRACTION_REPORT', flush=True)
        print(f'RAW_H5_GROUPS={successes}', flush=True)
        print(f'RAW_H5_EPOCHS={total_rows}', flush=True)
        print(f'RAW_H5_T01_BAD_PSD_EXCLUDED={rescued}', flush=True)
        print(f'RAW_H5_FAILURES={len(fails)}', flush=True)
        print(f'RAW_EXTRACTION_WALL_S={time.perf_counter()-start:.2f}', flush=True)
        print(f'RAW_H5_PATH={output}', flush=True)
    finally:
        if temp.exists():
            temp.unlink()
