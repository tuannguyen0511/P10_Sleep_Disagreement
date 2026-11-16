"""P10-T04: evaluate-only PSG-IPA manual 12-scorer sleep stage data.

Uses frozen T01 EDF header/channel primitives; does not modify any frozen files.
EDF+ annotation TALs use *both* bytes per 16-bit slot. No training takes place.
Only ``Sleep_stages/Annotations/manual`` contributes expert votes.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from fractions import Fraction
from pathlib import Path
import math
import os
import re
import shutil
import time

import h5py
import numpy as np
from scipy.signal import resample_poly

from extract_features import _parse_edf_header, _channel_array, _edf_start, _epoch_stage_labels

EPOCH_SEC = 30
TARGET_FS = 100.0
STAGE_MAP = {
    'sleep stage w': 0, 'sleep stage wake': 0, 'sleep stage 1': 1,
    'sleep stage n1': 1, 'sleep stage 2': 2, 'sleep stage n2': 2,
    'sleep stage 3': 3, 'sleep stage n3': 3, 'sleep stage 4': 3,
    'sleep stage r': 4, 'sleep stage rem': 4,
    'sleep stage ?': -1, 'sleep stage unknown': -1,
    'movement time': -1,
}
STAGES = ('W', 'N1', 'N2', 'N3', 'REM')


def _norm(s: str) -> str:
    return ' '.join(s.casefold().strip().split())


def _discover(psgipa_dir: str | Path) -> list[tuple[Path, list[Path]]]:
    root = Path(psgipa_dir)
    psgdir, manualdir = root / 'PSG', root / 'Annotations' / 'manual'
    if not psgdir.is_dir() or not manualdir.is_dir():
        raise FileNotFoundError('PSG_IPA_SLEEP_STAGES_PSG_OR_MANUAL_DIR_MISSING')
    recordings = sorted(psgdir.glob('*.edf'))
    if len(recordings) != 5:
        raise ValueError(f'EXPECTED_5_PSG_IPA_PSG;FOUND={len(recordings)}')
    result = []
    found = set()
    for psg in recordings:
        matched = []
        for scorer in range(1, 13):
            candidate = manualdir / f'{psg.stem}_manual_scorer{scorer}.edf'
            if not candidate.is_file():
                raise ValueError(f'MISSING_MANUAL_SCORER={psg.stem}:{scorer}')
            matched.append(candidate)
            found.add(candidate.resolve())
        result.append((psg, matched))
    all_manual = {p.resolve() for p in manualdir.glob('*.edf')}
    if len(all_manual) != 60 or all_manual != found:
        raise ValueError(f'MANUAL_EDF_60_EXACT_REQUIREMENT;FOUND={len(all_manual)}')
    return result


def _eeg_channel_header(psg: Path, hint: str = 'F4') -> tuple[dict, int, float, str]:
    hdr = _parse_edf_header(psg)
    labels = hdr['labels']
    def find(term: str):
        return [i for i, lab in enumerate(labels) if term.casefold() in lab.casefold() and
                not lab.casefold().startswith('edf annotations')]
    eeg_ids = [i for i, lab in enumerate(labels) if 'eeg' in lab.casefold()]
    if not eeg_ids:
        # Native PSG-IPA channel may be just 'F4-M1' without 'EEG' prefix.
        eeg_ids = [i for i, lab in enumerate(labels) if re.search(r'\b(?:f4|c4|cz|o2)[\s-]*m1\b', lab, re.I)]
    if not eeg_ids:
        raise ValueError(f'NO_EEG_CHANNEL={psg.name}')
    f4 = [i for i in eeg_ids if re.search(r'\bf4\b', labels[i], re.I)]
    c4 = [i for i in eeg_ids if re.search(r'\bc4\b', labels[i], re.I)]
    preferred = f4 if _norm(hint) == 'f4' else [i for i in eeg_ids if hint.casefold() in labels[i].casefold()]
    index = (preferred or c4 or eeg_ids)[0]
    if hdr['record_sec'] <= 0:
        raise ValueError('PSG_SIGNAL_RECORD_DURATION_NONPOSITIVE')
    fs = hdr['samples_per_record'][index] / hdr['record_sec']
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError('PSG_EEG_FS_INVALID')
    return hdr, index, float(fs), labels[index]


def _manual_stage_events(path: Path) -> tuple[list[tuple[float, float, int]], dict]:
    hdr = _parse_edf_header(path)
    annot_ids = [i for i, x in enumerate(hdr['labels']) if x.casefold().startswith('edf annotations')]
    if not annot_ids:
        raise ValueError(f'EDFPLUS_ANNOTATION_CHANNEL_MISSING={path.name}')
    events = []
    unknown = set()
    for idx in annot_ids:
        # EDF+ characters are consecutive 8-bit bytes across 16-bit slots.
        raw = _channel_array(hdr, idx).astype('<i2', copy=False).tobytes()
        for tal in raw.split(b'\x00'):
            if b'\x14' not in tal:
                continue
            head, *labels_raw = tal.split(b'\x14')
            matched = []
            for encoded in labels_raw:
                name = _norm(encoded.decode('utf-8', errors='replace'))
                if name in STAGE_MAP:
                    matched.append(STAGE_MAP[name])
                elif name.startswith('sleep stage') or name.startswith('movement time'):
                    unknown.add(name)
            if not matched:
                continue  # lights on/off and timekeeping TALs do not define sleep stages
            if b'\x15' not in head:
                raise ValueError(f'SLEEP_STAGE_DURATION_MISSING={path.name}')
            onset_raw, duration_raw = head.split(b'\x15', 1)
            try:
                onset, duration = float(onset_raw), float(duration_raw)
            except ValueError as exc:
                raise ValueError(f'SLEEP_STAGE_TIMES_INVALID={path.name}') from exc
            if not math.isfinite(onset) or not math.isfinite(duration) or duration <= 0:
                raise ValueError(f'SLEEP_STAGE_INTERVAL_INVALID={path.name}')
            events.extend((onset, duration, stage) for stage in matched)
    if unknown:
        raise ValueError(f'UNKNOWN_SLEEP_STAGE_TERMS={path.name}:{sorted(unknown)}')
    if not events:
        raise ValueError(f'NO_MANUAL_SLEEP_STAGE_EVENTS={path.name}')
    return sorted(events), hdr


def _header_offset(ann_hdr: dict, psg_hdr: dict) -> float:
    try:
        dt = (_edf_start(ann_hdr) - _edf_start(psg_hdr)).total_seconds()
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError('EDFPLUS_PSG_HEADER_TIME_ALIGNMENT_UNAVAILABLE') from exc
    if not math.isfinite(dt) or abs(dt) > 86400:
        raise ValueError(f'EDFPLUS_PSG_HEADER_TIME_OFFSET_EXCESSIVE={dt}')
    return float(dt)


def preflight_psgipa(psgipa_dir: str) -> dict:
    """Metadata and manual EDF+ TAL only; no PSG waveform reads or writes."""
    pairs = _discover(psgipa_dir)
    metadata = []
    total_stage_events = 0
    print('P10_T04_PSGIPA_PREFLIGHT=START;TRAINING_EXECUTED=NO;PSG_SIGNAL_READ=NO', flush=True)
    for psg, files in pairs:
        hdr, idx, fs, channel = _eeg_channel_header(psg)
        duration = hdr['n_records'] * hdr['record_sec']
        n_epoch = int(math.floor(duration / EPOCH_SEC))
        if n_epoch <= 0:
            raise ValueError(f'PSG_ZERO_EPOCHS={psg.name}')
        counts = []
        channel_notice = 'EXPECTED_F4' if re.search(r'\bf4\b', channel, re.I) else 'MONTAGE_DIFFERENCE_REVIEW'
        for n, path in enumerate(files, 1):
            events, ann_hdr = _manual_stage_events(path)
            offset = _header_offset(ann_hdr, hdr)
            if abs(offset) > 0.001:
                print(f'PSGIPA_ANNOTATION_HEADER_OFFSET={psg.stem}:scorer{n}:{offset:.3f}s', flush=True)
            counts.append(len(events))
            total_stage_events += len(events)
            if n == 1:
                # Stage identity/onset only; never expose patient header or waveform.
                short = ';'.join(f'{onset:g}s:{STAGES[stage] if stage >= 0 else "excluded"}'
                                 for onset, _, stage in events[:10])
                print(f'PSGIPA_SAMPLE_STAGE_ONSETS_{psg.stem}={short}', flush=True)
        print(f'PSGIPA_PSG={psg.stem};CHANNEL={channel};FS_HZ={fs:g};'
              f'FULL_30S_EPOCHS={n_epoch};MANUAL_SCORERS={len(files)};'
              f'MANUAL_STAGE_EVENTS={sum(counts)};CHANNEL_STATUS={channel_notice}', flush=True)
        metadata.append({'psg': psg.stem, 'fs': fs, 'channel': channel,
                         'epochs': n_epoch, 'channel_status': channel_notice,
                         'manual_events': int(sum(counts))})
    print(f'PSGIPA_PREFLIGHT_PSG=5;MANUAL_EDF=60;MANUAL_STAGE_EVENTS={total_stage_events}', flush=True)
    print('PSGIPA_PREFLIGHT_PASS=YES;RAW_EXPORTED=NO;TRAINING_EXECUTED=NO', flush=True)
    return {'recordings': metadata, 'n_psg': 5, 'manual_edf': 60}


def _read_calibrated_channel(hdr: dict, idx: int) -> np.ndarray:
    try:
        pmin, pmax = float(hdr['phys_min'][idx]), float(hdr['phys_max'][idx])
        dmin, dmax = float(hdr['dig_min'][idx]), float(hdr['dig_max'][idx])
    except ValueError as exc:
        raise ValueError('INVALID_PSG_CHANNEL_CALIBRATION') from exc
    if not np.all(np.isfinite((pmin,pmax,dmin,dmax))) or dmin == dmax:
        raise ValueError('INVALID_PSG_CHANNEL_SCALING')
    dg = _channel_array(hdr, idx)
    out = (dg.astype(np.float64) - dmin) * ((pmax-pmin)/(dmax-dmin)) + pmin
    if not np.isfinite(out).all():
        raise ValueError('NONFINITE_PSG_CHANNEL')
    return out


def _extract_one(psg: Path, annotations: list[Path], hint: str) -> dict:
    hdr, idx, fs, channel = _eeg_channel_header(psg, hint)
    # Explicit 256->100 resampling for PSG-IPA, allow other rates only when exact rational.
    if not math.isclose(fs, 256.0, rel_tol=0, abs_tol=1e-6):
        print(f'WARNING_PSGIPA_SAMPLING_RATE={psg.stem}:{fs:g}Hz', flush=True)
    frac = Fraction(TARGET_FS / fs).limit_denominator(10000)
    if not math.isclose(fs * frac.numerator / frac.denominator, TARGET_FS, rel_tol=0, abs_tol=1e-6):
        raise ValueError(f'UNREPRESENTABLE_RESAMPLING_RATIO={psg.stem}:{fs}')
    signal = _read_calibrated_channel(hdr, idx)
    resampled = resample_poly(signal, frac.numerator, frac.denominator)
    n_epoch_original = int(math.floor(len(signal) / (fs * EPOCH_SEC) + 1e-10))
    n_epoch = min(n_epoch_original, len(resampled) // (int(TARGET_FS)*EPOCH_SEC))
    if not n_epoch:
        raise ValueError(f'NO_FULL_PSG_EPOCHS={psg.name}')
    all_votes = np.full((12, n_epoch), -1, dtype=np.int8)
    for i, ann in enumerate(annotations):
        events, ann_hdr = _manual_stage_events(ann)
        offset = _header_offset(ann_hdr, hdr)
        all_votes[i] = _epoch_stage_labels(n_epoch, EPOCH_SEC, events, offset)
    counts = np.zeros((n_epoch, 5), dtype=np.int8)
    for label in range(5):
        counts[:, label] = (all_votes == label).sum(axis=0)
    n_votes = counts.sum(axis=1)
    keep = n_votes > 0
    if not np.any(keep):
        raise ValueError(f'NO_EPOCHS_WITH_MANUAL_VOTES={psg.name}')
    n_kept = int(keep.sum())
    labels_soft = counts[keep].astype(np.float32) / n_votes[keep, None]
    labels_hard = np.argmax(counts[keep], axis=1).astype(np.int8)  # tie: lower class
    ann_entropy = -np.sum(labels_soft * np.log2(np.maximum(labels_soft, 1e-15)), axis=1)
    data = resampled[:n_epoch*3000].reshape(n_epoch, 3000)[keep].astype(np.float32)
    if data.shape != (n_kept, 3000) or not np.isfinite(data).all():
        raise ValueError('PSGIPA_RAW_NONFINITE_OR_SHAPE_MISMATCH')
    if not np.allclose(labels_soft.sum(axis=1), 1., atol=1e-6, rtol=0):
        raise ValueError('PSGIPA_SOFT_LABELS_NOT_NORMALIZED')
    return {'epochs': data, 'labels_hard': labels_hard, 'labels_soft': labels_soft,
            'ann_entropy': ann_entropy.astype('f4'), 'n_scorers': n_votes[keep].astype('i1'),
            'epoch_indices': np.flatnonzero(keep).astype('i4'), 'channel': channel,
            'fs_original': float(fs), 'total_epochs': n_epoch,
            'unscored_epochs': int((~keep).sum())}


def _publish_no_replace(temp: Path, dst: Path) -> None:
    if dst.exists():
        raise FileExistsError(f'REFUSE_OVERWRITE={dst}')
    try:
        os.link(temp, dst)
    except OSError:
        with temp.open('rb') as fh, dst.open('xb') as out:
            shutil.copyfileobj(fh, out, length=8*1024*1024)
            out.flush(); os.fsync(out.fileno())


def extract_psgipa_epochs(psgipa_dir: str, h5_out: str, eeg_channel_hint: str = 'F4') -> None:
    """Evaluate-only raw + 12-manual-scorer H5. No train/fine-tune."""
    pairs = _discover(psgipa_dir)
    dst = Path(h5_out)
    if dst.exists():
        raise FileExistsError(f'REFUSE_OVERWRITE_PSGIPA_H5={dst}')
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f'.{dst.name}.partial.{os.getpid()}')
    if tmp.exists():
        raise FileExistsError(f'EXISTING_PARTIAL={tmp}')
    print('PSGIPA_EXTRACTION_START=YES;TRAINING_EXECUTED=NO;SCORING=MANUAL_ONLY', flush=True)
    try:
        with h5py.File(tmp, 'x') as out:
            d = out.create_group('data'); meta = out.create_group('meta')
            string = h5py.string_dtype('utf-8')
            meta.create_dataset('eeg_channel', data=eeg_channel_hint, dtype=string)
            meta.create_dataset('fs_original', data=np.float32(256.0))
            meta.create_dataset('fs_resampled', data=np.float32(100.0))
            meta.create_dataset('epoch_sec', data=np.float32(30.0))
            meta.create_dataset('label_map', data='W:0,N1:1,N2:2,N3:3,REM:4', dtype=string)
            meta.attrs['manual_only'] = True
            meta.attrs['evaluation_only'] = True
            meta.attrs['vote_rule'] = '12 manual EDF+ annotations, missing votes excluded, tie->lowest label'
            for psg, annotations in pairs:
                item = _extract_one(psg, annotations, eeg_channel_hint)
                gp = d.create_group(psg.stem)
                for name, dtype in [('epochs','f4'), ('labels_hard','i1'), ('labels_soft','f4'),
                                    ('ann_entropy','f4'),('n_scorers','i1'),('epoch_indices','i4')]:
                    arr = item[name]
                    if name == 'epochs':
                        gp.create_dataset(name, data=arr, dtype=dtype, compression='lzf', chunks=(min(64,len(arr)),3000))
                    else:
                        gp.create_dataset(name, data=arr, dtype=dtype, compression='lzf')
                gp.attrs['eeg_channel'] = item['channel']
                gp.attrs['fs_original'] = item['fs_original']
                gp.attrs['total_epochs'] = item['total_epochs']
                gp.attrs['unscored_epochs'] = item['unscored_epochs']
                print(f'PSGIPA_EXTRACT={psg.stem};EPOCHS={len(item["labels_hard"])};'
                      f'NO_VOTE_EPOCHS={item["unscored_epochs"]};'
                      f'SCORERS_MIN={int(item["n_scorers"].min())};'
                      f'SCORERS_12_EPOCHS={int((item["n_scorers"]==12).sum())};'
                      f'AVG_ANNOTATOR_ENTROPY={item["ann_entropy"].mean():.6f};'
                      f'HARD_STAGE_COUNTS={np.bincount(item["labels_hard"], minlength=5).tolist()}', flush=True)
            out.flush()
        _publish_no_replace(tmp, dst)
        with h5py.File(dst, 'r') as f:
            if len(f['data']) != 5 or any(len(f['data'][g]['labels_hard']) == 0 for g in f['data']):
                raise ValueError('PSGIPA_H5_INVALID_READBACK')
        print(f'PSGIPA_H5_CREATED={dst};GROUPS=5', flush=True)
    finally:
        if tmp.exists():
            tmp.unlink()
