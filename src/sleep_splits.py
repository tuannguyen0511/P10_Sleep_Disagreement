"""P10 T02: deterministic Sleep-EDFx patient-level splits.

IMPORTANT SCIENTIFIC FIX from draft directive: Sleep-EDFx filenames encode
subject as SC4ss or ST7ss (first FIVE characters), followed by night N.
SC4001 and SC4002 are the SAME subject, so splitting by key[:6] leaks nights.
See https://physionet.org/content/sleep-edfx/1.0.0/

No PSG-IPA, HMC, CAP or shared 'common' modules are accessed here.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re

import h5py
import numpy as np

SPLIT_NAME = "edfx_splits_s42.json"
_SLEEP_EDFX_RE = re.compile(r"^(SC4\d{2}|ST7\d{2})(\d)[A-Za-z0-9]+-PSG$", re.IGNORECASE)


def canonical_subject_id(key: str) -> str:
    """Return true subject key (five chars), never combine two nights as subjects."""
    match = _SLEEP_EDFX_RE.match(key)
    if match:
        return match.group(1).upper()
    print(f"WARNING_UNRECOGNIZED_GROUP_KEY={key};FALLBACK_WHOLE_KEY_AS_SUBJECT", flush=True)
    return key


def _check_assignment(keys: list[str], result: dict) -> None:
    expected = set(keys)
    got = [k for section in ("train", "val", "test") for k in result[section]]
    if len(got) != len(expected) or set(got) != expected:
        raise RuntimeError("SPLIT_INVALID_DUPLICATED_OR_MISSING_RECORDING")
    subject_sets = [{canonical_subject_id(k) for k in result[section]}
                    for section in ("train", "val", "test")]
    if (subject_sets[0] & subject_sets[1] or subject_sets[0] & subject_sets[2]
            or subject_sets[1] & subject_sets[2]):
        raise RuntimeError("SUBJECT_LEAKAGE_DETECTED_STOP")


def make_edfx_splits(h5_path: str, seed: int = 42,
                     train_frac: float = 0.8, val_frac: float = 0.1) -> dict:
    """Assign unique Sleep-EDFx patients (not recordings) to train/val/test.

    Side effect: creates or validates ``edfx_splits_s42.json`` beside H5.
    A pre-existing, different split is NEVER overwritten.
    """
    if not 0 < train_frac < 1 or not 0 < val_frac < 1 or train_frac + val_frac >= 1:
        raise ValueError("Invalid train/val fractions")
    if not isinstance(seed, int):
        raise TypeError("Seed must be int")
    p = Path(h5_path)
    if not p.is_file():
        raise FileNotFoundError(f"H5_MISSING={p}")
    with h5py.File(p, "r") as h5:
        if "data" not in h5:
            raise ValueError("H5_MISSING_DATA_GROUP")
        keys = sorted(h5["data"].keys())
        if not keys:
            raise ValueError("H5_DATA_GROUP_EMPTY")
        epoch_counts = {k: int(h5["data"][k]["labels"].shape[0]) for k in keys}

    subject_to_keys: dict[str, list[str]] = {}
    for key in keys:
        subject_to_keys.setdefault(canonical_subject_id(key), []).append(key)
    subjects = sorted(subject_to_keys)
    # Equivalent to np.random.seed(seed) followed by np.random.shuffle,
    # but does not mutate global NumPy state.
    shuffled = np.asarray(subjects, dtype=object)
    np.random.RandomState(seed).shuffle(shuffled)
    n = len(shuffled)
    n_train = int(np.floor(n * train_frac))
    n_val = int(np.floor(n * val_frac))
    if min(n_train, n_val, n - n_train - n_val) == 0:
        raise ValueError("Too few subjects for a nonempty train/val/test split")
    ids_by_split = {
        "train": set(shuffled[:n_train].tolist()),
        "val": set(shuffled[n_train:n_train+n_val].tolist()),
        "test": set(shuffled[n_train+n_val:].tolist()),
    }
    split = {part: sorted(k for sid in ids_by_split[part] for k in subject_to_keys[sid])
             for part in ("train", "val", "test")}
    split["seed"] = seed
    split["subject_id_method"] = "Sleep-EDFx canonical subject key: first 5 chars (SC4ss, ST7ss); character 6 is night"
    split["subject_counts"] = {part: len(ids_by_split[part]) for part in ("train", "val", "test")}
    split["epoch_counts_unfiltered"] = {
        part: sum(epoch_counts[k] for k in split[part])
        for part in ("train", "val", "test")
    }
    split["group_counts"] = {part: len(split[part]) for part in ("train", "val", "test")}
    _check_assignment(keys, split)
    print(f"SPLIT_PATIENTS_TOTAL={len(subjects)};RECORDINGS_TOTAL={len(keys)}", flush=True)
    for part in ("train", "val", "test"):
        print(f"SPLIT_{part.upper()}_PATIENTS={split['subject_counts'][part]};"
              f"GROUPS={split['group_counts'][part]};"
              f"EPOCHS_BEFORE_PSD_FILTER={split['epoch_counts_unfiltered'][part]}", flush=True)
    print("SPLIT_PATIENT_OVERLAP=0", flush=True)

    out = p.with_name(SPLIT_NAME)
    if out.exists():
        with out.open("r", encoding="utf-8") as stream:
            old = json.load(stream)
        if old != split:
            raise FileExistsError(f"REFUSE_OVERWRITE_DIFFERENT_SPLIT={out}")
        print("SPLIT_JSON_EXISTING_MATCH=PASS", flush=True)
    else:
        # exclusive create, preventing accidental replacement
        with out.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(split, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        print(f"SPLIT_JSON_CREATED={out}", flush=True)
    return split
