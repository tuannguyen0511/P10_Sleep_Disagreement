"""P10-T02 LightGBM hard-label baseline, single seed=42, fixed hyperparameters.

Train on Sleep-EDFx H5 only. Note: class_weight='balanced' is implemented by
lightgbm.LGBMClassifier (sklearn wrapper), then its lgb.Booster is returned.
"""
from __future__ import annotations

import h5py
import lightgbm as lgb
import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

FEATURE_NAMES = (
    "delta_bp", "theta_bp", "alpha_bp", "beta_bp", "delta_rel",
    "theta_rel", "alpha_rel", "beta_rel", "spec_entropy", "zcr",
)
CLASS_NAMES = ("W", "N1", "N2", "N3", "REM")


# Locked by P10-T02 directive: do not tune.
def _locked_params(seed: int) -> dict:
    return {
        "objective": "multiclass",
        "num_class": 5,
        "n_estimators": 500,
        "max_depth": 7,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 20,
        "n_jobs": 4,
        "random_state": seed,
        "class_weight": "balanced",
        "verbose": -1,
    }


def validate_h5_schema(h5_path: str) -> None:
    with h5py.File(h5_path, "r") as h5:
        names = [name.decode("utf-8") if isinstance(name, bytes) else str(name)
                 for name in h5["meta/feature_names"][:]]
        if tuple(names) != FEATURE_NAMES:
            raise ValueError(f"UNEXPECTED_FEATURE_SCHEMA={names}")
        if int(h5["meta/epoch_sec"][()]) != 30:
            raise ValueError("UNEXPECTED_EPOCH_LENGTH")
        if len(h5["data"]) < 150:
            raise ValueError("TOO_FEW_GROUPS_IN_T01_CACHE")


def load_split_data(h5_path: str, group_keys: list,
                    bad_psd_threshold: float = -15.0) -> tuple:
    """Load cache and drop epochs where sum(log10 absolute band powers) < -15.

    This rule is as specified in the directive and may remove more epochs than
    the 48 bad-PSD epochs already rejected at T01. No new PSD is computed.
    """
    if not group_keys:
        raise ValueError("EMPTY_SPLIT")
    features = []
    labels = []
    removed = 0
    originals = 0
    with h5py.File(h5_path, "r") as h5:
        for key in group_keys:
            if key not in h5["data"]:
                raise KeyError(f"MISSING_H5_GROUP={key}")
            x = h5["data"][key]["features"][:]
            y = h5["data"][key]["labels"][:]
            if x.ndim != 2 or x.shape[1] != 10 or x.shape[0] != y.shape[0]:
                raise ValueError(f"FEATURE_LABEL_SHAPE_MISMATCH={key}")
            if not np.isfinite(x).all():
                raise ValueError(f"NONFINITE_T01_FEATURES={key}")
            if not np.isin(y, np.arange(5)).all():
                raise ValueError(f"INVALID_LABELS={key}")
            mask = np.sum(x[:, :4].astype(np.float64), axis=1) >= bad_psd_threshold
            originals += len(y)
            removed += int((~mask).sum())
            if mask.any():
                features.append(x[mask].astype(np.float32, copy=False))
                labels.append(y[mask].astype(np.int8, copy=False))
    if not features:
        raise ValueError("ALL_EPOCHS_REMOVED_BY_PSD_FILTER")
    X = np.concatenate(features, axis=0)
    Y = np.concatenate(labels, axis=0)
    print(f"LOAD_GROUPS={len(group_keys)};EPOCHS_ORIGINAL={originals};"
          f"PSD_THRESHOLD_FILTERED={removed};EPOCHS_RETAINED={len(Y)}", flush=True)
    return X, Y


def train_lgbm(X_train, y_train, X_val, y_val,
               seed: int = 42) -> lgb.Booster:
    """Train locked LightGBM classifier with validation early stopping 50 rounds."""
    for name, X, y in (("train", X_train, y_train), ("val", X_val, y_val)):
        if np.ndim(X) != 2 or X.shape[1] != 10 or len(X) != len(y):
            raise ValueError(f"INVALID_{name.upper()}_SHAPES")
        if not np.isfinite(X).all() or not np.isin(y, range(5)).all():
            raise ValueError(f"INVALID_{name.upper()}_DATA")
        if not len(y):
            raise ValueError(f"EMPTY_{name.upper()}_SPLIT")
    if set(np.unique(y_train).tolist()) != {0, 1, 2, 3, 4}:
        raise ValueError("TRAIN_MISSING_ONE_OR_MORE_OF_FIVE_CLASSES")
    clf = lgb.LGBMClassifier(**_locked_params(seed))
    clf.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="multi_logloss",
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    booster = clf.booster_
    if booster is None:
        raise RuntimeError("LIGHTGBM_BOOSTER_MISSING")
    return booster


def predict_labels(model: lgb.Booster, X: np.ndarray) -> np.ndarray:
    """Booster.predict returns class probabilities (N,5), not class IDs."""
    if not isinstance(model, lgb.Booster):
        raise TypeError("Expected lightgbm.Booster")
    proba = model.predict(X, num_iteration=(model.best_iteration or None))
    if proba.ndim != 2 or proba.shape != (len(X), 5) or not np.isfinite(proba).all():
        raise ValueError("INVALID_CLASS_PROBABILITIES")
    return np.argmax(proba, axis=1).astype(np.int8)


def evaluate(model, X_test, y_test) -> dict:
    """Accuracy, unweighted Cohen's kappa, macro F1 and five classwise F1."""
    y_pred = predict_labels(model, X_test)
    y_test = np.asarray(y_test)
    if len(y_test) != len(y_pred):
        raise ValueError("TEST_LABEL_COUNT_MISMATCH")
    scores = f1_score(y_test, y_pred, average=None, labels=[0, 1, 2, 3, 4], zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "kappa": float(cohen_kappa_score(y_test, y_pred, weights=None, labels=[0, 1, 2, 3, 4])),
        "macro_f1": float(f1_score(y_test, y_pred, labels=[0, 1, 2, 3, 4], average="macro", zero_division=0)),
        "per_class_f1": {cls: float(score) for cls, score in zip(CLASS_NAMES, scores)},
    }
