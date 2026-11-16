"""P10-T03: frozen TinyCNN1D cross-entropy baseline, one seed, CPU only.

Uses T02 patient-level split as-is, validates raw/T01 row alignment,
filters bad PSD by the T02 rule, and tests only once after model selection
on validation kappa. Never touches PSG-IPA, HMC, CAP, EIT or common/.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import random
import time
from typing import Any

import h5py
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from model_cnn import TinyCNN1D

CLASSES = ('W', 'N1', 'N2', 'N3', 'REM')


class SleepRawDataset(Dataset):
    """Resident float32 epochs; per-epoch z-score normalized in __getitem__.

    The process reads each H5 group once and copies it into one contiguous
    allocation. DataLoader has num_workers=0 on Windows to avoid spawning four
    independent copies of a ~4.5-GiB train array. With Windows 'spawn', using
    four DataLoader workers can exhaust 32 GiB RAM even though model is tiny.
    """
    def __init__(self, h5_path: str, group_keys: list[str],
                 bad_psd_threshold: float = -15.0,
                 features_h5_path: str | None = None):
        if not group_keys or len(group_keys) != len(set(group_keys)):
            raise ValueError('Empty or duplicated group keys')
        self.group_keys = list(group_keys)
        self.psd_filtered = 0
        self.original_rows = 0
        feat_obj = h5py.File(features_h5_path, 'r') if features_h5_path else None
        try:
            with h5py.File(h5_path, 'r') as raw:
                if int(raw['meta/epoch_sec'][()]) != 30 or float(raw['meta/fs'][()]) != 100:
                    raise ValueError('Raw cache not 30sec/100Hz')
                rows = []
                for key in group_keys:
                    if key not in raw['data']:
                        raise KeyError(f'RAW_GROUP_MISSING={key}')
                    grp = raw['data'][key]
                    y = grp['labels'][:]
                    n = len(y)
                    if grp['epochs'].shape != (n, 3000):
                        raise ValueError(f'RAW_GROUP_SHAPE_MISMATCH={key}')
                    if not n or np.any((y < 0) | (y > 4)):
                        raise ValueError(f'RAW_LABELS_INVALID={key}')
                    if feat_obj is not None:
                        if key not in feat_obj['data']:
                            raise KeyError(f'FEATURE_GROUP_MISSING={key}')
                        prior = feat_obj['data'][key]
                        if not np.array_equal(y, prior['labels'][:]):
                            raise ValueError(f'RAW_T01_LABEL_ALIGNMENT_MISMATCH={key}')
                        f = prior['features'][:]
                        if f.shape != (n, 10) or not np.isfinite(f).all():
                            raise ValueError(f'FEATURE_SHAPE_OR_FINITE_INVALID={key}')
                        keep = np.sum(f[:, 0:4], axis=1) >= bad_psd_threshold
                    else:
                        keep = np.ones(n, dtype=bool)
                    self.original_rows += n
                    self.psd_filtered += n - int(keep.sum())
                    rows.append((key, np.flatnonzero(keep), y[keep]))
                total = sum(len(inds) for _, inds, _ in rows)
                if total == 0:
                    raise ValueError('Empty split after filtering')
                self.epochs = np.empty((total, 3000), dtype=np.float32)
                self.labels = np.empty(total, dtype=np.int8)
                offset = 0
                for key, inds, y in rows:
                    if not len(inds):
                        continue
                    n = len(inds)
                    self.epochs[offset:offset+n, :] = raw['data'][key]['epochs'][inds, :]
                    self.labels[offset:offset+n] = y
                    offset += n
                if offset != total or not np.isfinite(self.epochs).all():
                    raise ValueError('Raw matrix is incomplete/nonfinite')
        finally:
            if feat_obj is not None:
                feat_obj.close()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.epochs[idx].copy()
        mu, sigma = x.mean(), x.std()
        x = (x - mu) / (sigma + 1e-8)
        return torch.from_numpy(x).float().unsqueeze(0), torch.tensor(int(self.labels[idx]), dtype=torch.long)


def _scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError('Empty/misaligned predictions')
    if not set(np.unique(y_pred)).issubset(set(range(5))):
        raise ValueError('Predictions outside 5 classes')
    f1 = f1_score(y_true, y_pred, labels=list(range(5)), average=None, zero_division=0)
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'kappa': float(cohen_kappa_score(y_true, y_pred, labels=list(range(5)), weights=None)),
        'macro_f1': float(f1_score(y_true, y_pred, labels=list(range(5)), average='macro', zero_division=0)),
        'per_class_f1': {name: float(f1[i]) for i, name in enumerate(CLASSES)},
    }


@torch.no_grad()
def _predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        logits = model(x.to(device, non_blocking=False))
        ps.append(logits.argmax(dim=1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def train_cnn(h5_path: str, split_json: str, seed: int = 42,
              epochs_max: int = 50, patience: int = 10,
              batch_size: int = 256, lr: float = 1e-3,
              model_out: str | None = None,
              features_h5: str | None = None) -> dict:
    """Train once; checkpoint selected by validation kappa, evaluate held-out test once.

    Returns metrics with a `checkpoint` state_dict for the runner to store. The
    returned checkpoint is intentionally not JSON-serializable.
    """
    if (seed, epochs_max, patience, batch_size, lr) != (42, 50, 10, 256, 1e-3):
        # This main experiment is preregistered and fixed. Synthetic unit tests
        # use train-loop helpers directly instead of changing run parameters.
        raise ValueError('T03 fixed hyperparameters/seed must not change')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # already initialized in this Python process
    torch.backends.cudnn.benchmark = False
    device = torch.device('cpu')
    split = json.loads(Path(split_json).read_text(encoding='utf-8'))
    if split['seed'] != 42:
        raise ValueError('T02 frozen split seed mismatch')
    for part in ('train', 'val', 'test'):
        if part not in split or not split[part]:
            raise ValueError(f'Missing split {part}')
    from sleep_splits import canonical_subject_id
    ids = [set(map(canonical_subject_id, split[k])) for k in ('train','val','test')]
    if ids[0]&ids[1] or ids[0]&ids[2] or ids[1]&ids[2]:
        raise ValueError('PATIENT_LEAKAGE_DETECTED')
    with h5py.File(h5_path, 'r') as raw:
        allkeys = set(raw['data'].keys())
    if allkeys != set(sum((split[k] for k in ('train', 'val', 'test')), [])):
        raise ValueError('FROZEN_SPLIT_GROUPS_MISMATCH_RAW_H5')

    datasets = {}
    for part in ('train', 'val', 'test'):
        datasets[part] = SleepRawDataset(h5_path, split[part], -15., features_h5)
        ds = datasets[part]
        print(f'CNN_SPLIT_{part.upper()}_GROUPS={len(split[part])};ROWS={len(ds)};'
              f'PSD_FILTERED={ds.psd_filtered};CLASS_COUNTS='
              f'{np.bincount(ds.labels, minlength=5).tolist()}', flush=True)
    counts = np.bincount(datasets['train'].labels, minlength=5)
    if np.any(counts == 0):
        raise ValueError('Missing class in training split')
    weight = len(datasets['train']) / (5. * counts.astype(np.float64))
    print('CNN_TRAIN_CLASS_WEIGHTS=' + ','.join(f'{w:.6f}' for w in weight), flush=True)

    generator = torch.Generator().manual_seed(seed)
    loaders = {
        'train': DataLoader(datasets['train'], batch_size=batch_size, shuffle=True,
                            num_workers=0, pin_memory=False, generator=generator),
        'val': DataLoader(datasets['val'], batch_size=batch_size, shuffle=False,
                          num_workers=0, pin_memory=False),
        'test': DataLoader(datasets['test'], batch_size=batch_size, shuffle=False,
                           num_workers=0, pin_memory=False),
    }
    model = TinyCNN1D(5).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weight, dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)
    print(f'CNN_PARAMS={n_params};TORCH_THREADS=4;LOADER_WORKERS=0;DEVICE=cpu', flush=True)
    start = time.perf_counter()
    best_kappa = float('-inf')
    best_epoch = 0
    best_state = None
    no_improve = 0
    history: list[dict] = []
    for ep in range(1, epochs_max + 1):
        model.train()
        loss_weighted = 0.0
        count_total = 0
        for x, y in loaders['train']:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x.to(device))
            loss = criterion(logits, y.to(device))
            loss.backward()
            optimizer.step()
            nb = len(y)
            loss_weighted += float(loss.item()) * nb
            count_total += nb
        val_y, val_pred = _predict(model, loaders['val'], device)
        val_kappa = float(cohen_kappa_score(val_y, val_pred, labels=list(range(5)), weights=None))
        if not np.isfinite(val_kappa):
            raise ValueError('Nonfinite validation kappa')
        mean_loss = loss_weighted / count_total
        history.append({'epoch': ep, 'loss_train': mean_loss, 'val_kappa': val_kappa})
        if val_kappa > best_kappa + 1e-12:
            best_kappa = val_kappa
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        scheduler.step()
        print(f'CNN_EPOCH={ep}/{epochs_max};TRAIN_LOSS={mean_loss:.5f};'
              f'VAL_KAPPA={val_kappa:.6f};BEST_VAL_KAPPA={best_kappa:.6f};'
              f'BEST_EPOCH={best_epoch};PATIENCE_LEFT={patience-no_improve}', flush=True)
        if no_improve >= patience:
            print(f'CNN_EARLY_STOPPED_AT_EPOCH={ep}', flush=True)
            break
    elapsed = time.perf_counter() - start
    assert best_state is not None
    model.load_state_dict(best_state, strict=True)
    test_y, test_pred = _predict(model, loaders['test'], device)
    metrics = _scores(test_y, test_pred)
    metrics.update({
        'seed': 42, 'source_dataset': 'Sleep-EDFx 1.0.0 ONLY',
        'loss': 'weighted_cross_entropy', 'selection': 'maximum validation unweighted Cohen kappa',
        'test_evaluated_once': True, 'epochs_run': len(history),
        'best_epoch': best_epoch, 'best_val_kappa': best_kappa,
        'early_stopped': len(history) < epochs_max,
        'train_wall_s': elapsed, 'model_num_parameters': n_params,
        'model_architecture': 'TinyCNN1D: fixed 3x Conv1d, 5 classes',
        'hyperparameters': {'epochs_max': epochs_max, 'patience': patience,
                            'batch_size': batch_size, 'lr': lr, 'optimizer': 'Adam',
                            'scheduler': 'StepLR(step_size=20,gamma=0.1)',
                            'num_workers': 0, 'cpu_threads': 4},
        'rows_after_psd_filter': {k: len(datasets[k]) for k in datasets},
        'psd_filtered': {k: datasets[k].psd_filtered for k in datasets},
        'split_group_counts': {k: len(split[k]) for k in datasets},
        'class_weights': weight.tolist(),
        'history': history,
        'G1_kappa_pass': bool(metrics['kappa'] >= .70),
        'G1_macro_f1_expected': bool(metrics['macro_f1'] >= .60),
        'G1_N1_f1_gt_030_expected': bool(metrics['per_class_f1']['N1'] > .30),
        'training_environment': {'torch': torch.__version__, 'device': 'cpu', 'data_loader_workers': 0},
    })
    metrics['checkpoint'] = best_state
    return metrics
