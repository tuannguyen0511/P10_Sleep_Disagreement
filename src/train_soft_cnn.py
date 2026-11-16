"""P10-T04: one-seed TinyCNN1D label-smoothing training on Sleep-EDFx only.

Frozen T03 split, architecture and hyperparameters are reused without modification.
PSG-IPA is neither imported nor read in this module.
"""
from __future__ import annotations
import json
import random
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import cohen_kappa_score

from model_cnn import TinyCNN1D
from train_cnn import SleepRawDataset, _predict
from sleep_splits import canonical_subject_id


def label_smooth_ce(logits: torch.Tensor, targets: torch.Tensor, eps: float = 0.1,
                    n_classes: int = 5, weights: torch.Tensor | None = None) -> torch.Tensor:
    """Equivalent to torch.nn.CrossEntropyLoss(weight=weights,label_smoothing=eps).

    Crucially, class weighting is applied to each *soft-target class*, not
    to weights[hard_target], which defines a different loss.
    """
    import torch.nn.functional as F
    p = F.log_softmax(logits, dim=-1)
    target = F.one_hot(targets, num_classes=n_classes).to(logits.dtype)
    target = (1-eps)*target + eps/n_classes
    if weights is not None:
        return -(target * p * weights[None, :]).sum(dim=1).mean() * (
            logits.shape[0] / weights[targets].sum())  # torch CE weighted mean normalizer
    return -(target * p).sum(dim=1).mean()


def train_soft_cnn(h5_path: str, split_json: str, seed: int = 42,
                   epochs_max: int = 50, patience: int = 10,
                   batch_size: int = 256, lr: float = 1e-3,
                   features_h5: str | None = None) -> dict:
    """Train soft-label CNN exactly once; select checkpoint using val-kappa.

    Returns history, metrics and `checkpoint`; the runner persists checkpoint.
    No Sleep-EDFx test or PSG-IPA examples are used during training.
    """
    if (seed, epochs_max, patience, batch_size, lr) != (42,50,10,256,1e-3):
        raise ValueError('T04_LOCKED_SOFT_TRAINING_PARAMS_MUST_NOT_CHANGE')
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.backends.cudnn.benchmark = False
    device = torch.device('cpu')

    split = json.loads(Path(split_json).read_text(encoding='utf8'))
    if split.get('seed') != 42 or not all(split.get(k) for k in ('train','val','test')):
        raise ValueError('INVALID_FROZEN_T02_SPLIT')
    groups = [split[k] for k in ('train','val','test')]
    if len(set(sum(groups, []))) != sum(len(x) for x in groups):
        raise ValueError('DUPLICATE_FROZEN_SPLIT_GROUP')
    ids = [set(canonical_subject_id(key) for key in part) for part in groups]
    if any(ids[i] & ids[j] for i in range(3) for j in range(i+1,3)):
        raise ValueError('SUBJECT_LEAKAGE_IN_FROZEN_SPLIT')
    with h5py.File(h5_path, 'r') as f:
        if set(f['data']) != set(sum(groups, [])):
            raise ValueError('RAW_H5_NOT_MATCHING_FROZEN_SPLIT')

    ds_train = SleepRawDataset(h5_path, split['train'], -15., features_h5)
    ds_val = SleepRawDataset(h5_path, split['val'], -15., features_h5)
    counts = np.bincount(ds_train.labels, minlength=5)
    if np.any(counts == 0):
        raise ValueError('TRAIN_MISSING_CLASS')
    weights = len(ds_train) / (5. * counts.astype(np.float64))
    loaders = {
        'train': DataLoader(ds_train, batch_size=batch_size, shuffle=True,
                            num_workers=0, pin_memory=False,
                            generator=torch.Generator().manual_seed(seed)),
        'val': DataLoader(ds_val, batch_size=batch_size, shuffle=False,
                          num_workers=0, pin_memory=False),
    }
    model = TinyCNN1D(5).to(device)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32),
                                    label_smoothing=0.1)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)
    start = time.perf_counter()
    best_kappa = float('-inf')
    best_epoch = 0
    best_state = None
    patience_used = 0
    history = []
    print(f'SOFT_TRAIN_START=YES;SOURCE=Sleep-EDFx_ONLY;SEED=42;EPSILON=0.1;'
          f'ROWS_TRAIN={len(ds_train)};ROWS_VAL={len(ds_val)};'
          f'CLASS_WEIGHTS={weights.tolist()};'
          'TORCH_THREADS=4;DATALOADER_WORKERS=0;PSGIPA_TRAIN_EXAMPLES=0', flush=True)
    for epoch in range(1, epochs_max+1):
        model.train()
        weighted_loss = 0.0
        seen = 0
        for x,y in loaders['train']:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            weighted_loss += float(loss.item()) * len(y)
            seen += len(y)
        val_y, val_pred = _predict(model, loaders['val'], device)
        val_kappa = float(cohen_kappa_score(val_y, val_pred, labels=list(range(5)), weights=None))
        if not np.isfinite(val_kappa):
            raise ValueError('NONFINITE_VALIDATION_KAPPA')
        loss_epoch = weighted_loss / seen
        history.append({'epoch':epoch,'train_loss':loss_epoch,'val_kappa':val_kappa})
        if val_kappa > best_kappa + 1e-12:
            best_kappa = val_kappa
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
            patience_used = 0
        else:
            patience_used += 1
        scheduler.step()
        print(f'SOFT_CNN_EPOCH={epoch}/50;TRAIN_LOSS={loss_epoch:.6f};'
              f'VAL_KAPPA={val_kappa:.6f};BEST_VAL_KAPPA={best_kappa:.6f};'
              f'BEST_EPOCH={best_epoch};PATIENCE_LEFT={patience-patience_used}',flush=True)
        if patience_used >= patience:
            print(f'SOFT_CNN_EARLY_STOP_AT={epoch}',flush=True)
            break
    return {
        'checkpoint':best_state,'seed':42,'epsilon':0.1,'loss':'nn.CrossEntropyLoss(weight=class_weights,label_smoothing=0.1)',
        'source':'Sleep-EDFx only','patient_overlap':0,'test_used_for_checkpoint_selection':False,
        'epochs_run':len(history),'best_epoch':best_epoch,'best_val_kappa':best_kappa,
        'early_stopped':len(history)<epochs_max,'train_wall_s':time.perf_counter()-start,
        'train_rows':len(ds_train),'val_rows':len(ds_val),'psd_filtered_train':ds_train.psd_filtered,
        'psd_filtered_val':ds_val.psd_filtered,'class_counts':counts.tolist(),'class_weights':weights.tolist(),
        'model_num_parameters':sum(p.numel() for p in model.parameters()),
        'hyperparameters':{'batch_size':256,'epochs_max':50,'patience':10,'lr':1e-3,
                           'optimizer':'Adam','scheduler':'StepLR(20,0.1)','num_workers':0},
        'history': history,
    }
