"""P10-T06, frozen-model audit and preregistration-safe structural inspection.

No model training. No access to HMC/CAP. Semiauto/auto EDF+ data are inspected
ONLY for file counts, label vocabulary, event timing, and epoch-grid coverage.
The structural inspection function returns aggregate scalars/dicts, never
per-epoch annotation labels. No frozen P10/common files are modified.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any
import hashlib
import json
import math
import os
import shutil
import time

import h5py
import numpy as np
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

from extract_features import _parse_edf_header, _channel_array, _epoch_stage_labels
from extract_psgipa import (_discover, _eeg_channel_header, _header_offset,
                            _manual_stage_events, _norm, STAGE_MAP)
from eval_hypotheses import evaluate_h1_h2_h3, get_model_probs
from compute_calibration import compute_hard_ece, compute_soft_ece
from model_cnn import TinyCNN1D
from sleep_splits import canonical_subject_id

PREREG_LOCK = True
STAGES = ('W', 'N1', 'N2', 'N3', 'REM')
COUNT_MASK_LIMIT = 10
TOL = 1e-6
EPOCH_SEC = 30.0


def redact_count(x: int) -> int | str:
    """Public reports suppress counts of 1 through 9, retaining zero."""
    x = int(x)
    return '<10' if 0 < x < COUNT_MASK_LIMIT else x


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _compare_recursively(expected: Any, observed: Any, name: str = '') -> tuple[float, list[dict]]:
    """Compare every frozen T04 numeric/boolean/string/list item, not rounded log text."""
    errors: list[dict] = []
    max_delta = 0.0
    def walk(a: Any, b: Any, key: str) -> None:
        nonlocal max_delta
        if isinstance(a, dict):
            if not isinstance(b, dict) or set(a) != set(b):
                errors.append({'key': key, 'reason': 'KEYS_OR_TYPE_MISMATCH'})
                return
            for k in sorted(a):
                walk(a[k], b[k], f'{key}.{k}' if key else k)
        elif isinstance(a, list):
            if not isinstance(b, list) or len(a) != len(b):
                errors.append({'key': key, 'reason': 'LIST_LENGTH_OR_TYPE_MISMATCH'})
                return
            for i, (aa, bb) in enumerate(zip(a, b)):
                walk(aa, bb, f'{key}[{i}]')
        elif isinstance(a, bool) or a is None or isinstance(a, str):
            if a != b or type(a) is not type(b):
                errors.append({'key': key, 'reason': 'EXACT_VALUE_MISMATCH'})
        elif isinstance(a, (float, int)) and not isinstance(a, bool):
            if not isinstance(b, (float, int)) or isinstance(b, bool):
                errors.append({'key': key, 'reason': 'NUMERIC_TYPE_MISMATCH'})
            elif not math.isfinite(float(a)) or not math.isfinite(float(b)):
                errors.append({'key': key, 'reason': 'NONFINITE_VALUE'})
            else:
                diff = abs(float(a) - float(b))
                max_delta = max(max_delta, diff)
                if diff > TOL:
                    errors.append({'key': key, 'reason': 'DIFFERENCE_GT_1E-6',
                                   'expected': float(a), 'observed': float(b),
                                   'abs_difference': diff})
        elif a != b:
            errors.append({'key': key, 'reason': 'UNSUPPORTED_OR_MISMATCH'})
    walk(expected, observed, name)
    return max_delta, errors


def _checkpoint_valid(path: Path) -> None:
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if ck.get('architecture') != 'TinyCNN1D':
        raise ValueError(f'INVALID_FROZEN_CHECKPOINT={path.name}')
    TinyCNN1D(5).load_state_dict(ck['state_dict'], strict=True)


def validate_inputs(paths: dict[str, Path]) -> dict:
    """Read-only model/data provenance preflight. Does not run model inference."""
    for key in ('hard', 'soft', 'psg_h5', 'edfx_raw', 'edfx_feat', 'split', 't04', 'psg_root'):
        p = paths[key]
        if not (p.is_dir() if key == 'psg_root' else p.is_file()):
            raise FileNotFoundError(f'MISSING_FROZEN_INPUT={key}:{p}')
    split = json.loads(paths['split'].read_text(encoding='utf8'))
    if split.get('seed') != 42:
        raise ValueError('SPLIT_SEED_NOT_42')
    keys = [split[k] for k in ('train', 'val', 'test')]
    ids = [set(map(canonical_subject_id, section)) for section in keys]
    if len(set(sum(keys, []))) != len(sum(keys, [])) or any(ids[i] & ids[j]
           for i in range(3) for j in range(i + 1, 3)):
        raise ValueError('SPLIT_SUBJECT_LEAKAGE')
    _checkpoint_valid(paths['hard'])
    _checkpoint_valid(paths['soft'])
    with h5py.File(paths['psg_h5'], 'r') as psg, h5py.File(paths['edfx_raw'], 'r') as raw:
        if len(psg['data']) != 5 or not bool(psg['meta'].attrs.get('manual_only', False)):
            raise ValueError('PSGIPA_MANUAL_H5_NOT_FROZEN_EXPECTED_SCHEMA')
        if len(raw['data']) != 197 or set(raw['data']) != set(sum(keys, [])):
            raise ValueError('EDFX_RAW_SPLIT_NOT_197')
    original = json.loads(paths['t04'].read_text(encoding='utf8'))
    provenance = original.get('provenance', {})
    for pkey, target in [('hard_model_sha256', 'hard'),
                         ('soft_model_sha256', 'soft'), ('split_sha256', 'split')]:
        if pkey not in provenance or provenance[pkey] != file_sha256(paths[target]):
            raise ValueError(f'T04_FROZEN_SHA256_MISMATCH={pkey}')
    return {'source_t04_sha256': file_sha256(paths['t04']),
            'hard_model_sha256': file_sha256(paths['hard']),
            'soft_model_sha256': file_sha256(paths['soft']),
            'split_sha256': file_sha256(paths['split']),
            'test_subjects': len(ids[2]), 'train_subjects': len(ids[0]),
            'val_subjects': len(ids[1])}


def _map_raw_label(raw: str) -> str:
    key = _norm(raw)
    if key in STAGE_MAP:
        y = STAGE_MAP[key]
        return STAGES[y] if y >= 0 else 'OTHER'
    if key.startswith('sleep stage') or key.startswith('movement time'):
        return 'UNMAPPED'
    return 'OTHER'


def _circular_grid_error(value: float, period: float = EPOCH_SEC) -> float:
    return float(abs(value - round(value / period) * period))


def _inspect_one_annotation(path: Path, psg_hdr: dict, expected_epochs: int) -> dict:
    """Return aggregate vocabulary and grid statistics only.

    Neither the return value nor any nested member contains epoch-level labels,
    votes, label sequences, patient identifiers, or signal samples.
    """
    if not PREREG_LOCK:
        raise RuntimeError('PREREG_LOCK_DISABLED_STOP')
    hdr = _parse_edf_header(path)
    offset = _header_offset(hdr, psg_hdr)
    annot_ids = [i for i, label in enumerate(hdr['labels'])
                 if label.casefold().startswith('edf annotations')]
    if not annot_ids:
        raise ValueError(f'NO_EDF_ANNOTATIONS_CHANNEL={path.name}')
    vocab = Counter()
    mapped = Counter()
    n_intervals = 0
    n_stage_epochs_nominal = 0
    max_err = 0.0
    stage_range_outside = 0
    for ch in annot_ids:
        payload = _channel_array(hdr, ch).astype('<i2', copy=False).tobytes()
        for raw_tal in payload.split(b'\x00'):
            if b'\x14' not in raw_tal:
                continue
            head, *label_parts = raw_tal.split(b'\x14')
            terms = [p.decode('utf-8', errors='replace').strip() for p in label_parts if p.strip()]
            if not terms:
                continue
            for term in terms:
                vocab[term] += 1
                mapped[_map_raw_label(term)] += 1
            stage_terms = [t for t in terms if _norm(t).startswith(('sleep stage', 'movement time'))]
            if not stage_terms:
                continue
            if b'\x15' not in head:
                raise ValueError(f'STAGE_INTERVAL_WITHOUT_DURATION={path.name}')
            onset_text, duration_text = head.split(b'\x15', 1)
            try:
                onset = float(onset_text) + offset
                duration = float(duration_text)
            except ValueError as exc:
                raise ValueError(f'BAD_TAL_TIMING={path.name}') from exc
            if not all(map(math.isfinite, (onset, duration))) or duration <= 0:
                raise ValueError(f'NONPOSITIVE_TAL_INTERVAL={path.name}')
            max_err = max(max_err, _circular_grid_error(onset), _circular_grid_error(duration))
            if onset < -0.001 or onset + duration > expected_epochs * EPOCH_SEC + 0.001:
                stage_range_outside += 1
            n_intervals += 1
            n_stage_epochs_nominal += int(round(duration / EPOCH_SEC))
    return {'raw_label_counts': dict(vocab), 'mapped_label_counts': dict(mapped),
            'stage_events': n_intervals, 'stage_epoch_coverage_nominal': n_stage_epochs_nominal,
            'max_onset_or_duration_grid_error_s': max_err,
            'header_time_offset_s': float(offset),
            'stage_intervals_outside_psg': stage_range_outside,
            'file_grid_aligned': bool(max_err <= 1e-3),
            'expected_psg_epochs': expected_epochs}


def inspect_annotation_structure(psg_root: str | Path) -> dict:
    """PREREG-LOCKED read-only metadata scan for manual/semiauto/auto.

    The function deliberately exposes only aggregate numbers and label terms.
    It MUST NEVER return a per-epoch label vector or scorer vote array.
    """
    if not PREREG_LOCK:
        raise RuntimeError('PREREG_LOCK_FALSE')
    root = Path(psg_root)
    discovered = _discover(root)  # frozen T04 manual file discovery
    folders = {k: root / 'Annotations' / k for k in ('manual', 'semiauto', 'auto')}
    if any(not folder.is_dir() for folder in folders.values()):
        raise FileNotFoundError('PSGIPA_MANUAL_SEMIAUTO_AUTO_FOLDERS_REQUIRED')
    expected = {'manual': 60, 'semiauto': 60, 'auto': 5}
    actual = {k: len(list(d.glob('*.edf'))) for k, d in folders.items()}
    per_psg: dict[str, dict] = {}
    vocab_by_source: dict[str, Counter] = {k: Counter() for k in folders}
    mapped_by_source: dict[str, Counter] = {k: Counter() for k in folders}
    issues: list[str] = []
    file_count = 0
    misaligned = 0
    max_err = 0.0
    for psg, manual_paths in discovered:
        hdr, _, fs, channel = _eeg_channel_header(psg)
        n_psg = int(math.floor(hdr['n_records'] * hdr['record_sec'] / EPOCH_SEC))
        per_psg[psg.stem] = {'psg_epochs': n_psg, 'eeg_channel': channel,
                            'eeg_fs_hz': fs, 'sources': {}}
        file_sets = {'manual': manual_paths}
        for source in ('semiauto', 'auto'):
            file_sets[source] = sorted(p for p in folders[source].glob('*.edf')
                                       if p.name.casefold().startswith(psg.stem.casefold() + '_'))
        if len(file_sets['semiauto']) != 12 or len(file_sets['auto']) != 1:
            issues.append(f'{psg.stem}:BAD_FILE_COUNT_PER_SOURCE')
        for source, paths in file_sets.items():
            if source == 'semiauto':
                # Scorer names, never scorer labels, must be unique.
                names = [p.name.rsplit('scorer', 1)[-1].removesuffix('.edf')
                         for p in paths]
                if len(set(names)) != len(names):
                    issues.append(f'{psg.stem}:DUPLICATE_SEMIAUTO_SCORERS')
            summaries: list[dict] = []
            for file in paths:
                agg = _inspect_one_annotation(file, hdr, n_psg)
                summaries.append({'file': file.name,
                                  'epoch_coverage_nominal': agg['stage_epoch_coverage_nominal'],
                                  'n_stage_events': agg['stage_events'],
                                  'max_grid_error_s': agg['max_onset_or_duration_grid_error_s'],
                                  'header_offset_s': agg['header_time_offset_s'],
                                  'out_of_range_intervals': redact_count(agg['stage_intervals_outside_psg'])})
                vocab_by_source[source].update(agg['raw_label_counts'])
                mapped_by_source[source].update(agg['mapped_label_counts'])
                file_count += 1
                max_err = max(max_err, agg['max_onset_or_duration_grid_error_s'])
                misaligned += int(not agg['file_grid_aligned'])
            per_psg[psg.stem]['sources'][source] = {'files': len(paths),
                                                    'file_summary': summaries,
                                                    'min_nominal_covered_epochs': min((s['epoch_coverage_nominal'] for s in summaries), default=None),
                                                    'max_nominal_covered_epochs': max((s['epoch_coverage_nominal'] for s in summaries), default=None)}
    if actual != expected:
        issues.append(f'SOURCE_FILE_TOTALS_MISMATCH={actual}')
    if file_count != 125:
        issues.append(f'FILES_SCANNED={file_count};EXPECTED=125')
    vocab_out = {}
    unknown_stage_terms = []
    for source in folders:
        vocab_out[source] = [
            {'raw_label': label, 'mapped_to': _map_raw_label(label),
             'occurrences': redact_count(count)}
            for label, count in sorted(vocab_by_source[source].items())]
        unknown_stage_terms.extend({'source': source, 'label': label}
                                   for label in vocab_by_source[source]
                                   if _map_raw_label(label) == 'UNMAPPED')
    return {'PREREG_LOCK': True, 'n_psg': len(discovered),
            'file_counts': actual, 'total_annotation_files_scanned': file_count,
            'misaligned_grid_files': misaligned,
            'max_grid_error_s': max_err, 'unknown_stage_terms': unknown_stage_terms,
            'mapped_counts': {src: {k: redact_count(v) for k, v in sorted(cnt.items())}
                              for src, cnt in mapped_by_source.items()},
            'raw_label_vocabulary': vocab_out, 'per_psg': per_psg,
            'structural_issues': issues}


def wake_trim_mask(labels: np.ndarray, epoch_indices: np.ndarray, context_epochs: int = 60) -> np.ndarray:
    """Retain all sleep and W within ±30 min of first/last sleep per recording.

    Original epoch indices prevent deleted/invalid epochs from shifting time.
    """
    y = np.asarray(labels)
    idx = np.asarray(epoch_indices)
    if y.ndim != 1 or idx.shape != y.shape or len(y) == 0:
        raise ValueError('WAKE_TRIM_SHAPE_INVALID')
    if np.any(np.diff(idx) <= 0):
        raise ValueError('WAKE_TRIM_EPOCH_INDICES_NOT_INCREASING')
    if np.any((y < 0) | (y > 4)):
        raise ValueError('WAKE_TRIM_LABELS_INVALID')
    sleep = y > 0
    if not np.any(sleep):
        raise ValueError('WAKE_TRIM_RECORDING_NO_SLEEP')
    first, last = int(idx[sleep][0]), int(idx[sleep][-1])
    return sleep | ((idx >= first-context_epochs) & (idx <= last+context_epochs))


def proper_scores(probs: np.ndarray, soft_targets: np.ndarray) -> dict:
    p = np.asarray(probs, np.float64)
    q = np.asarray(soft_targets, np.float64)
    if p.ndim != 2 or p.shape[1] != 5 or p.shape != q.shape or not len(p):
        raise ValueError('PROPER_SCORE_BAD_SHAPE')
    if not np.isfinite(p).all() or not np.isfinite(q).all():
        raise ValueError('PROPER_SCORE_NONFINITE')
    if not np.allclose(p.sum(1), 1, atol=2e-5) or not np.allclose(q.sum(1), 1, atol=2e-5):
        raise ValueError('PROPER_SCORE_NOT_NORMALIZED')
    pclip = np.maximum(p, 1e-7)
    logp = np.log(pclip)
    logq = np.log(np.maximum(q, 1e-30))
    nll = -np.sum(q * logp, axis=1)
    brier = np.sum((p - q) ** 2, axis=1)
    kl = np.sum(np.where(q > 0, q * (logq - logp), 0.0), axis=1)
    return {'soft_nll': float(nll.mean()), 'soft_brier': float(brier.mean()),
            'kl_q_parallel_p': float(kl.mean()), 'n_epochs': len(p)}


def _majority(vote_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    votes = np.asarray(vote_matrix, dtype=np.int8)
    if votes.ndim != 2 or np.any((votes < -1) | (votes > 4)):
        raise ValueError('VOTE_MATRIX_INVALID')
    counts = np.stack([(votes == k).sum(0) for k in range(5)], axis=1)
    max_count = counts.max(1)
    tie = ((counts == max_count[:, None]).sum(1) != 1) | (max_count == 0)
    majority = counts.argmax(1).astype(np.int8)
    majority[tie] = -1
    return majority, tie, counts


def _kappa(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    if len(y_true) == 0:
        return None
    v = float(cohen_kappa_score(y_true, y_pred, labels=list(range(5)), weights=None))
    return v if np.isfinite(v) else None


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, *, include_cm: bool = True) -> dict:
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError('METRICS_NO_VALID_EPOCHS')
    per_class = f1_score(y_true, y_pred, labels=list(range(5)), average=None, zero_division=0)
    result = {'n_epochs': len(y_true),
              'accuracy': float(accuracy_score(y_true, y_pred)),
              'kappa': _kappa(y_true, y_pred),
              'macro_f1': float(f1_score(y_true, y_pred, labels=list(range(5)), average='macro', zero_division=0)),
              'per_class_f1': {STAGES[i]: float(per_class[i]) for i in range(5)}}
    if include_cm:
        cm = confusion_matrix(y_true, y_pred, labels=list(range(5)))
        result['confusion_matrix'] = [[redact_count(v) for v in row] for row in cm]
        result['confusion_matrix_order'] = list(STAGES)
    return result


def _read_manual_votes(paths: dict[str, Path], names: list[str]) -> np.ndarray:
    """Reconstruct MANUAL labels alone and verify T04 q, n, hard majority."""
    discovery = {p.stem: (p, anns) for p, anns in _discover(paths['psg_root'])}
    mats = []
    with h5py.File(paths['psg_h5'], 'r') as h5:
        for name in names:
            psg, files = discovery[name]
            hdr, _, _, _ = _eeg_channel_header(psg)
            g = h5['data'][name]
            idx = g['epoch_indices'][:]
            total = int(g.attrs['total_epochs'])
            if len(idx) != len(g['labels_hard']) or np.any(idx < 0) or np.any(idx >= total):
                raise ValueError(f'H5_MANUAL_EPOCH_INDICES_INVALID={name}')
            mat = np.empty((12, len(idx)), dtype=np.int8)
            for scorer, file in enumerate(files):
                events, ahdr = _manual_stage_events(file)
                offset = _header_offset(ahdr, hdr)
                mat[scorer] = _epoch_stage_labels(total, int(EPOCH_SEC), events, offset)[idx]
            _, _, counts = _majority(mat)
            n = counts.sum(1)
            if np.any(n == 0):
                raise ValueError(f'MANUAL_RECONSTRUCTION_NO_VOTES={name}')
            q = counts.astype(np.float32) / n[:, None]
            if not np.allclose(q, g['labels_soft'][:], atol=1e-6, rtol=0):
                raise ValueError(f'FROZEN_T04_SOFT_VOTE_MISMATCH={name}')
            if not np.array_equal(n.astype(np.int8), g['n_scorers'][:]):
                raise ValueError(f'FROZEN_T04_SCORER_COUNT_MISMATCH={name}')
            if not np.array_equal(counts.argmax(1), g['labels_hard'][:]):
                raise ValueError(f'FROZEN_T04_MAJORITY_MISMATCH={name}')
            mats.append(mat)
    return np.concatenate(mats, axis=1)


def _human_benchmark(votes: np.ndarray, predictions: dict[str, np.ndarray], ids: np.ndarray) -> dict:
    if votes.shape != (12, len(ids)):
        raise ValueError('HUMAN_BENCHMARK_VOTE_SHAPE_INVALID')
    scorer_rows = []
    per_model = {model: [] for model in predictions}
    for s in range(12):
        consensus, tie, _ = _majority(np.delete(votes, s, axis=0))
        use = (votes[s] >= 0) & (~tie)
        if not use.any():
            raise ValueError(f'LOO_SCORER_NO_VALID_EPOCHS={s+1}')
        k = _kappa(consensus[use], votes[s, use])
        scorer_rows.append({'scorer': s+1, 'n_usable_epochs': int(use.sum()),
                            'n_ties_excluded': redact_count((votes[s] >= 0).sum()-use.sum()),
                            'kappa_scorer_vs_other_11': k})
        for name, pred in predictions.items():
            per_model[name].append(_kappa(consensus[use], pred[use]))
    human_vals = np.asarray([r['kappa_scorer_vs_other_11'] for r in scorer_rows], dtype=np.float64)
    if not np.isfinite(human_vals).all():
        raise ValueError('HUMAN_LOO_KAPPAS_NONFINITE')
    pair_kappas = []
    for i in range(12):
        for j in range(i+1, 12):
            keep = (votes[i] >= 0) & (votes[j] >= 0)
            pair_kappas.append(_kappa(votes[i, keep], votes[j, keep]))
    pair_vals = np.asarray(pair_kappas, np.float64)
    if len(pair_vals) != 66 or not np.isfinite(pair_vals).all():
        raise ValueError('HUMAN_PAIRWISE_KAPPAS_INVALID')
    per_psg = {}
    for i in np.unique(ids):
        w = votes[:, ids==i]
        tmp = []
        for s in range(12):
            majority, tie, _ = _majority(np.delete(w, s, axis=0))
            ok = (w[s] >= 0) & (~tie)
            k = _kappa(majority[ok], w[s, ok])
            if k is not None:
                tmp.append(k)
        per_psg[str(i)] = {'human_loo_kappa_mean': float(np.mean(tmp)) if tmp else None,
                           'n_scorers_evaluable': len(tmp)}
    models = {}
    for name, vals in per_model.items():
        if any(v is None for v in vals):
            raise ValueError('MODEL_LOO_UNDEFINED')
        avg = float(np.mean(vals))
        models[name] = {'mean_kappa_vs_11_human_consensus': avg,
                        'position_vs_human_range': 'below' if avg < human_vals.min() else
                        ('above' if avg > human_vals.max() else 'inside'),
                        'per_scorer_kappa': [float(v) for v in vals]}
    return {'n_paired_scorers': 12, 'scorer_loo': scorer_rows,
            'human_loo_min': float(human_vals.min()),
            'human_loo_median': float(np.median(human_vals)),
            'human_loo_max': float(human_vals.max()),
            'mean_pairwise_human_kappa': float(pair_vals.mean()),
            'n_pairwise_pairs': 66, 'per_psg': per_psg,
            'models_vs_loo': models}


def _edfx_arrays(paths: dict[str, Path], test_keys: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    labels, ids, indices, trim, per_rec = [], [], [], [], {}
    with h5py.File(paths['edfx_raw'], 'r') as raw, h5py.File(paths['edfx_feat'], 'r') as feat:
        for key in test_keys:
            g, fg = raw['data'][key], feat['data'][key]
            y = g['labels'][:]
            ft = fg['features'][:]
            if not np.array_equal(y, fg['labels'][:]) or len(ft) != len(y):
                raise ValueError(f'EDFX_FEATURE_RAW_ALIGNMENT_INVALID={key}')
            keep = np.sum(ft[:,:4], axis=1) >= -15.
            ind = g['epoch_indices'][:]
            if ind.shape != y.shape:
                raise ValueError(f'EDFX_EPOCH_INDICES_INVALID={key}')
            kept_y, kept_ind = y[keep], ind[keep]
            if not len(kept_y):
                raise ValueError(f'EDFX_TEST_GROUP_EMPTY_AFTER_FILTER={key}')
            selection = wake_trim_mask(kept_y, kept_ind)
            labels.append(kept_y)
            indices.append(kept_ind)
            ids.append(np.full(len(kept_y), key, dtype='U32'))
            trim.append(selection)
            per_rec[key] = {'before': len(kept_y), 'after': int(selection.sum()),
                            'wake_before_pct': float((kept_y==0).mean()*100),
                            'wake_after_pct': float((kept_y[selection]==0).mean()*100),
                            'channel': str(g.attrs.get('channel','NOT_REPORTED')),
                            'fs_hz': float(g.attrs.get('fs_Hz', raw['meta/fs'][()]))}
    return (np.concatenate(labels), np.concatenate(ids),
            np.concatenate(indices), np.concatenate(trim), per_rec)


def _npz_stage(target: Path, **arrays: Any) -> Path:
    """Stage NPZ without modifying existing audit artifacts."""
    temp = target.with_name(f'.{target.name}.partial.{os.getpid()}')
    if temp.exists() or target.exists():
        raise FileExistsError(f'OUTPUT_OR_PARTIAL_EXISTS={target.name}')
    with temp.open('xb') as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    with np.load(temp, allow_pickle=False) as check:
        if set(check.files) != set(arrays):
            raise RuntimeError(f'NPZ_READBACK_KEYS_MISMATCH={target.name}')
    return temp


def _json_stage(target: Path, data: dict) -> Path:
    temp = target.with_name(f'.{target.name}.partial.{os.getpid()}')
    if temp.exists() or target.exists():
        raise FileExistsError(f'OUTPUT_OR_PARTIAL_EXISTS={target.name}')
    with temp.open('x', encoding='utf8', newline='\n') as f:
        json.dump(data, f, indent=2, allow_nan=False, ensure_ascii=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    return temp


def _publish_no_replace(temp: Path, dst: Path) -> None:
    if dst.exists():
        raise FileExistsError(f'OUTPUT_EXISTS={dst}')
    try:
        os.link(temp, dst)
    except OSError:
        with temp.open('rb') as src, dst.open('xb') as out:
            shutil.copyfileobj(src, out, length=4*1024*1024)
            out.flush()
            os.fsync(out.fileno())


def run_t06(paths: dict[str, Path], out_dir: Path) -> dict:
    """Audit with strict A-first gate; writes no outputs until G4 checks pass."""
    torch.set_num_threads(4)
    np.random.seed(42)
    provenance = validate_inputs(paths)
    print('T06_A_REEVALUATE_T04=START;TRAINING_EXECUTED=NO', flush=True)
    previous = json.loads(paths['t04'].read_text(encoding='utf8'))
    reproduced = evaluate_h1_h2_h3(str(paths['hard']), str(paths['soft']),
                                    str(paths['psg_h5']), str(paths['edfx_raw']),
                                    str(paths['edfx_feat']), str(paths['split']),
                                    n_boot=1000, seed=42)
    comparison_keys = ('methodology', 'h1', 'h2', 'h3', 'psgipa_summary',
                       'edfx_test_summary', 'reliability_soft_hard_model',
                       'reliability_soft_soft_model')
    diff, errors = _compare_recursively({k: previous[k] for k in comparison_keys},
                                        {k: reproduced[k] for k in comparison_keys})
    print(f'T06_A_MAX_ABS_DIFF={diff:.12g};NONNUMERIC_OR_NUMERIC_MISMATCHES={len(errors)}', flush=True)
    if errors:
        for issue in errors[:15]:
            print('T06_A_MISMATCH=' + json.dumps(issue, ensure_ascii=False), flush=True)
        raise RuntimeError('G4_A_REPRODUCTION_FAIL_STOP_BEFORE_EXPORT')
    names = sorted(reproduced['psgipa_summary']['per_psg_epoch_counts'])
    p_h = get_model_probs(str(paths['hard']), str(paths['psg_h5']), names)
    p_s = get_model_probs(str(paths['soft']), str(paths['psg_h5']), names)
    q_parts, y_parts, ids_parts, index_parts = [], [], [], []
    psg_channels = {}
    with h5py.File(paths['psg_h5'], 'r') as h5:
        for name in names:
            g = h5['data'][name]
            q = g['labels_soft'][:]
            n = len(q)
            q_parts.append(q)
            y_parts.append(g['labels_hard'][:])
            ids_parts.append(np.full(n, name, dtype='U32'))
            index_parts.append(g['epoch_indices'][:])
            psg_channels[name] = {'channel': str(g.attrs.get('eeg_channel', 'NOT_REPORTED')),
                                  'fs_original_hz': float(g.attrs.get('fs_original', 0)),
                                  'fs_input_cnn_hz': 100.0}
    q_all = np.concatenate(q_parts)
    y_all = np.concatenate(y_parts)
    id_all = np.concatenate(ids_parts)
    idx_all = np.concatenate(index_parts)
    if p_h.shape != q_all.shape or p_s.shape != q_all.shape:
        raise ValueError('T06_PROBABILITIES_LENGTH_INVALID')
    print('T06_E_F_STRUCTURAL_AUDIT=START;PREREG_LOCK=TRUE', flush=True)
    structure = inspect_annotation_structure(paths['psg_root'])
    if structure['misaligned_grid_files'] or structure['structural_issues'] or structure['unknown_stage_terms']:
        raise RuntimeError('G4_EF_PREREG_STRUCTURAL_FAIL_STOP_BEFORE_EXPORT')
    with h5py.File(paths['psg_h5'], 'r') as h5:
        for name, record in structure['per_psg'].items():
            g = h5['data'][name]
            if int(g.attrs['total_epochs']) != record['psg_epochs']:
                raise RuntimeError(f'G4_F_FROZEN_H5_PSG_EPOCH_GRID_MISMATCH={name}')
            if not np.array_equal(np.sort(g['epoch_indices'][:]), g['epoch_indices'][:]):
                raise RuntimeError(f'G4_F_EPOCH_INDICES_NOT_SORTED={name}')
            if not np.all((g['epoch_indices'][:] >= 0) & (g['epoch_indices'][:] < record['psg_epochs'])):
                raise RuntimeError(f'G4_F_EPOCH_INDICES_OUT_OF_RANGE={name}')
    print('T06_D_MANUAL_VOTE_RECONSTRUCTION=START', flush=True)
    votes = _read_manual_votes(paths, names)
    _, ties, _ = _majority(votes)
    clean = ~ties
    if not np.any(clean):
        raise RuntimeError('ALL_MANUAL_MAJORITIES_TIED')
    model_predictions = {'hard': p_h.argmax(axis=1), 'soft': p_s.argmax(axis=1)}
    c_models = {}
    for model_name, pred in model_predictions.items():
        overall = _metrics(y_all[clean], pred[clean])
        by_psg = {}
        for name in names:
            subset = (id_all == name) & clean
            by_psg[name] = {'n_epochs': int(subset.sum()),
                            'kappa': _kappa(y_all[subset], pred[subset])}
        c_models[model_name] = {'overall': overall, 'per_psg': by_psg}
    humans = _human_benchmark(votes, model_predictions, id_all)
    print('T06_G_H_EDFX_WAKE_AND_PROPER_SCORES=START', flush=True)
    split = json.loads(paths['split'].read_text(encoding='utf8'))
    test_keys = split['test']
    ey, eids, eidx, selection, edfx_channels = _edfx_arrays(paths, test_keys)
    eh = get_model_probs(str(paths['hard']), str(paths['edfx_raw']), test_keys, str(paths['edfx_feat']))
    es = get_model_probs(str(paths['soft']), str(paths['edfx_raw']), test_keys, str(paths['edfx_feat']))
    if len(eh) != len(ey) or len(es) != len(ey):
        raise RuntimeError('EDFX_PROBS_OR_LABELS_MISALIGNED')
    raw_perf = _metrics(ey, eh.argmax(axis=1), include_cm=False)
    trimmed_perf = _metrics(ey[selection], eh.argmax(axis=1)[selection], include_cm=False)
    raw_perf['wake_pct'] = float(100 * (ey == 0).mean())
    trimmed_perf['wake_pct'] = float(100 * (ey[selection] == 0).mean())
    t03_report = paths.get('t03')
    t03_check = {'status': 'NOT_AVAILABLE'}
    if t03_report is not None and t03_report.is_file():
        t03 = json.loads(t03_report.read_text(encoding='utf8'))
        diffs = {k: abs(raw_perf[k] - float(t03[k])) for k in ('accuracy', 'kappa', 'macro_f1')}
        diffs.update({'f1_'+k: abs(raw_perf['per_class_f1'][k] - float(t03['per_class_f1'][k])) for k in STAGES})
        max_t03 = max(diffs.values())
        t03_check = {'max_metric_difference': max_t03, 'matches_frozen_t03': max_t03 <= TOL,
                     'differences': diffs}
        if max_t03 > TOL:
            raise RuntimeError(f'G4_G_UNTRIMMED_EDFX_NOT_REPRODUCING_T03={max_t03}')
    scoring = {}
    for key, prob in [('hard', p_h), ('soft', p_s)]:
        scoring[key] = {'overall': proper_scores(prob, q_all), 'per_psg': {}}
        for name in names:
            ix = id_all == name
            scoring[key]['per_psg'][name] = proper_scores(prob[ix], q_all[ix])
    channel_info = {'psgipa_per_recording': psg_channels,
                    'edfx_test_per_recording': edfx_channels}
    summary = {'task': 'P10-T06', 'training_executed': False,
               'psgipa_used_for_training': False, 'PREREG_LOCK': True,
               'A': {'max_abs_diff': diff, 'tolerance': TOL,
                     't04_reproduced_all_frozen_fields': True,
                     'n_fields': len(comparison_keys)},
               'B': {'psgipa_epochs': len(y_all), 'edfx_test_epochs': len(ey),
                     'local_prediction_npz_only': True},
               'C': {'manual_majority_ties_excluded': redact_count(ties.sum()),
                     'epochs_after_tie_exclusion': int(clean.sum()),
                     'models': c_models},
               'D': humans,
               'E_F': structure,
               'G': {'hard_cnn_without_wake_trim': raw_perf,
                     'hard_cnn_with_30_min_wake_trim': trimmed_perf,
                     'per_recording': edfx_channels,
                     'frozen_t03_agreement': t03_check},
               'H': scoring,
               'I': channel_info,
               'provenance': provenance,
               'G4': {'A_pass': True, 'E_label_mapping_pass': not structure['unknown_stage_terms'],
                      'F_epoch_grid_pass': structure['misaligned_grid_files'] == 0,
                      'overall': 'PASS'},
               'limitations': ['Only five PSG recordings support cross-subject assessment.',
                               'T04 reproduction uses frozen epoch-bootstrap definitions; inferential claims need cluster-aware analysis.',
                               'Manual vs semi-auto/auto disagreement was NOT calculated in T06.',
                               'M0 Fpz-Cz vs PSG-IPA F4-M1 are not montage matched.']}
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = {'audit': out_dir / 't06_audit.json',
               'psg': out_dir / 't06_pred_psgipa.npz',
               'edfx': out_dir / 't06_pred_edfx_test.npz'}
    if any(p.exists() for p in targets.values()):
        raise FileExistsError('T06_OUTPUT_EXISTS_REFUSE_OVERWRITE')
    staged = {}
    try:
        staged['psg'] = _npz_stage(targets['psg'],
                                   probs_hard=p_h.astype('f4'), probs_soft=p_s.astype('f4'),
                                   recording_id=id_all, original_epoch_index=idx_all)
        staged['edfx'] = _npz_stage(targets['edfx'],
                                    probs_hard=eh.astype('f4'), probs_soft=es.astype('f4'),
                                    recording_id=eids, original_epoch_index=eidx)
        staged['audit'] = _json_stage(targets['audit'], summary)
        for key in ('psg', 'edfx', 'audit'):
            _publish_no_replace(staged[key], targets[key])
    finally:
        for temp in staged.values():
            if temp.exists():
                temp.unlink()
    print('T06_A_REPRODUCED=PASS', flush=True)
    print(f'T06_C_KAPPA_HARD={c_models["hard"]["overall"]["kappa"]:.6f};'
          f'T06_C_KAPPA_SOFT={c_models["soft"]["overall"]["kappa"]:.6f};'
          f'T06_C_TIES_EXCLUDED={redact_count(ties.sum())}', flush=True)
    print(f'T06_D_HUMAN_LOO_KAPPA_MIN_MEDIAN_MAX='
          f'{humans["human_loo_min"]:.6f},{humans["human_loo_median"]:.6f},{humans["human_loo_max"]:.6f}', flush=True)
    print(f'T06_E_UNKNOWN_STAGE_TERMS={len(structure["unknown_stage_terms"])};'
          f'T06_F_GRID_MISALIGNED_FILES={structure["misaligned_grid_files"]}', flush=True)
    print(f'T06_G_HARD_KAPPA_RAW={raw_perf["kappa"]:.6f};TRIM={trimmed_perf["kappa"]:.6f};'
          f'WAKE_RAW_PCT={raw_perf["wake_pct"]:.3f};WAKE_TRIM_PCT={trimmed_perf["wake_pct"]:.3f}', flush=True)
    print('T06_H_SOFT_NLL_HARD=' + str(scoring['hard']['overall']['soft_nll']) +
          ';SOFT_NLL_SOFT=' + str(scoring['soft']['overall']['soft_nll']), flush=True)
    for key, value in targets.items():
        print(f'T06_OUTPUT_{key.upper()}={value};SHA256={file_sha256(value)}', flush=True)
    print('G4_AEF=PASS;PREREG_LOCK=TRUE;NO_TRAINING=YES', flush=True)
    return summary
