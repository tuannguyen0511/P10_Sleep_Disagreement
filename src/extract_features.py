"""P10 T01: Sleep-EDFx EDF/EDF+ EEG feature extraction (CPU only).

No pyedflib / MNE required. Reads one EEG channel at a time, decodes EDF+
Time-stamped Annotation Lists (TAL), and writes features only to HDF5.
Does not read PSG-IPA, HMC, CAP, or files in common/.
"""
from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
import re
import shutil
import time
from typing import Any

import h5py
import numpy as np
from scipy.signal import welch

FEATURE_NAMES = (
    "delta_bp", "theta_bp", "alpha_bp", "beta_bp", "delta_rel",
    "theta_rel", "alpha_rel", "beta_rel", "spec_entropy", "zcr",
)
LABEL_MAP = {"Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2,
             "Sleep stage 3": 3, "Sleep stage 4": 3, "Sleep stage R": 4,
             "Movement time": -1, "Sleep stage ?": -1}
BANDS = ((0.5, 4.), (4., 8.), (8., 13.), (13., 30.))


def _ascii(chunk: bytes) -> str:
    return chunk.decode("latin-1", errors="replace").strip()


def _parse_edf_header(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("rb") as fh:
        fixed = fh.read(256)
        if len(fixed) != 256 or _ascii(fixed[0:8]) != "0":
            raise ValueError(f"Not a valid EDF fixed header: {path.name}")
        try:
            header_nbytes = int(_ascii(fixed[184:192]))
            records = int(_ascii(fixed[236:244]))
            record_sec = float(_ascii(fixed[244:252]))
            n_sig = int(_ascii(fixed[252:256]))
        except ValueError as exc:
            raise ValueError(f"Invalid EDF header numeric fields: {path.name}") from exc
        if n_sig < 1 or n_sig > 512 or header_nbytes != 256 + n_sig*256:
            raise ValueError(f"Invalid EDF header size/signals: {path.name}")
        if not np.isfinite(record_sec) or record_sec < 0:
            raise ValueError(f"Invalid EDF record duration: {path.name}")
        # Sleep-EDFx hypnogram EDF+ files can declare a zero-second data
        # record (single annotation payload). Validate annotation-only status
        # after parsing channel labels; signal PSGs must have duration > 0.
        h = fh.read(n_sig*256)
        if len(h) != n_sig*256:
            raise ValueError(f"Truncated EDF channel headers: {path.name}")

    k = 0
    def take(width: int) -> list[str]:
        nonlocal k
        out = [_ascii(h[k+i*width:k+(i+1)*width]) for i in range(n_sig)]
        k += width * n_sig
        return out
    labels = take(16)
    if record_sec == 0:
        # Dataset-specific compatibility: accept zero only for EDF+ files
        # containing EDF Annotations channels and no sampled signals.
        # The record duration is not used to decode TAL event onsets.
        edf_plus = _ascii(fixed[192:236]).upper().startswith(("EDF+C", "EDF+D"))
        annot_only = all(x.casefold().startswith("edf annotations") for x in labels)
        if not (edf_plus and annot_only):
            raise ValueError(f"Invalid EDF record duration: {path.name}")
    take(80)  # transducer
    units = take(8)
    phys_min = take(8)
    phys_max = take(8)
    dig_min = take(8)
    dig_max = take(8)
    take(80)  # prefilter
    samples_per_record = [int(x) for x in take(8)]
    take(32)  # reserved
    if any(s <= 0 for s in samples_per_record):
        raise ValueError(f"Nonpositive samples per EDF record: {path.name}")

    samples_total = sum(samples_per_record)
    bytes_per_record = 2*samples_total
    file_bytes = path.stat().st_size
    available = file_bytes - header_nbytes
    if available < 0 or available % bytes_per_record:
        raise ValueError(f"Truncated/misaligned EDF payload: {path.name}")
    actual_records = available // bytes_per_record
    if records not in (-1, actual_records):
        raise ValueError(f"EDF record count/file size mismatch: {path.name}")
    if actual_records <= 0:
        raise ValueError(f"EDF has zero records: {path.name}")
    return {
        "path": str(path), "header_bytes": header_nbytes,
        "record_sec": record_sec, "n_records": actual_records,
        "labels": labels, "units": units, "phys_min": phys_min,
        "phys_max": phys_max, "dig_min": dig_min, "dig_max": dig_max,
        "samples_per_record": samples_per_record, "samples_total": samples_total,
        "startdate": _ascii(fixed[168:176]), "starttime": _ascii(fixed[176:184]),
    }


def _edf_start(header: dict[str, Any]) -> datetime:
    d, m, yy = (int(x) for x in header["startdate"].split("."))
    hh, mm, ss = (int(x) for x in header["starttime"].split("."))
    year = 1900 + yy if yy >= 85 else 2000 + yy
    return datetime(year, m, d, hh, mm, ss)


def _channel_array(hdr: dict[str, Any], index: int) -> np.ndarray:
    """View a single EDF channel's digital samples; does not load other channels."""
    arr = np.memmap(hdr["path"], dtype="<i2", mode="r",
                    offset=hdr["header_bytes"],
                    shape=(hdr["n_records"], hdr["samples_total"]))
    i0 = sum(hdr["samples_per_record"][:index])
    i1 = i0 + hdr["samples_per_record"][index]
    # copy() ensures the array is independent of the memmap and can be flattened.
    return arr[:, i0:i1].copy().reshape(-1)


def _read_eeg(psg_path: str | Path) -> tuple[np.ndarray, float, str, dict[str, Any]]:
    hdr = _parse_edf_header(psg_path)
    candidates = [i for i, label in enumerate(hdr["labels"])
                  if label.casefold() == "eeg fpz-cz"]
    if not candidates:
        candidates = [i for i, label in enumerate(hdr["labels"])
                      if label.casefold().startswith("eeg")]
    if not candidates:
        raise ValueError(f"No EEG channel in {Path(psg_path).name}")
    idx = candidates[0]
    fs = hdr["samples_per_record"][idx] / hdr["record_sec"]
    if not math.isfinite(fs) or fs <= 60:  # Nyquist must exceed beta upper bound (30 Hz)
        raise ValueError(f"EEG sample rate too low for beta band: {fs}")
    # T01 protocol fixes fs=100. Avoid reporting meta/fs=100 for a different fs.
    if not np.isclose(fs, 100., rtol=0, atol=1.e-6):
        raise ValueError(f"Unexpected EEG fs={fs:g} Hz in {Path(psg_path).name} (expected 100 Hz)")
    try:
        pmin, pmax = float(hdr["phys_min"][idx]), float(hdr["phys_max"][idx])
        dmin, dmax = float(hdr["dig_min"][idx]), float(hdr["dig_max"][idx])
    except ValueError as exc:
        raise ValueError(f"Invalid EEG channel calibration in {Path(psg_path).name}") from exc
    if not np.all(np.isfinite([pmin, pmax, dmin, dmax])) or dmax == dmin:
        raise ValueError(f"Invalid EEG scale in {Path(psg_path).name}")
    digital = _channel_array(hdr, idx)
    eeg = (digital.astype(np.float64) - dmin) * ((pmax - pmin)/(dmax - dmin)) + pmin
    if not np.isfinite(eeg).all():
        raise ValueError(f"Nonfinite EEG samples: {Path(psg_path).name}")
    return eeg, float(fs), hdr["labels"][idx], hdr


def _read_stage_annotations(hyp_path: str | Path) -> tuple[list[tuple[float, float, int]], dict[str, Any]]:
    """Decode EDF+ TALs using *both* bytes of each 16-bit annotation slot.

    EDF+ annotation samples are packed as consecutive bytes, not as
    single ASCII bytes in the low half of each int16. Splitting [::2]
    silently drops alternating bytes of real Sleep-EDFx stage labels.
    Timekeeping TALs (and non-stage annotations) are not stage intervals.
    """
    hdr = _parse_edf_header(hyp_path)
    indices = [i for i, x in enumerate(hdr["labels"])
               if x.casefold().startswith("edf annotations")]
    if not indices:
        raise ValueError(f"No EDF+ annotation channel: {Path(hyp_path).name}")
    events: list[tuple[float, float, int]] = []
    unknown_stages: set[str] = set()
    for idx in indices:
        digital = _channel_array(hdr, idx)
        # Standard EDF+ TAL storage: TWO consecutive 8-bit characters per
        # 16-bit annotation slot, in little-endian byte order. Do not [::2].
        raw = digital.astype("<i2", copy=False).tobytes()
        for tal in raw.split(b"\x00"):
            if b"\x14" not in tal:
                continue
            head, *annotations = tal.split(b"\x14")
            # Ignore empty/timekeeping TALs, which need not have a duration.
            recognized_labels: list[int] = []
            for raw_label in annotations:
                stage = raw_label.decode("utf-8", errors="replace").strip()
                if stage in LABEL_MAP:
                    recognized_labels.append(LABEL_MAP[stage])
                elif stage.casefold().startswith("sleep stage"):
                    unknown_stages.add(stage)
            if not recognized_labels:
                continue
            if b"\x15" not in head:
                raise ValueError(f"Sleep stage TAL without duration: {Path(hyp_path).name}")
            on_b, dur_b = head.split(b"\x15", 1)
            try:
                onset, duration = float(on_b), float(dur_b)
            except ValueError as exc:
                raise ValueError(f"Malformed EDF+ stage times: {Path(hyp_path).name}") from exc
            if not math.isfinite(onset) or not math.isfinite(duration) or duration <= 0:
                raise ValueError(f"Invalid EDF+ stage interval: {Path(hyp_path).name}")
            events.extend((onset, duration, lab) for lab in recognized_labels)
    if unknown_stages:
        raise ValueError(f"Unknown Sleep-EDFx stages: {sorted(unknown_stages)}")
    if not events:
        raise ValueError(f"No recognized sleep-stage annotations: {Path(hyp_path).name}")
    return events, hdr


def _epoch_stage_labels(n_epochs: int, epoch_sec: int,
                        stages: list[tuple[float, float, int]],
                        offset_sec: float) -> np.ndarray:
    """Assign only unambiguously fully covered epochs; no majority/partial guesses."""
    coverage = np.zeros((n_epochs, 6), dtype=np.float64)  # slot 5 = excluded stage
    for onset, duration, label in stages:
        start, end = onset + offset_sec, onset + duration + offset_sec
        if end <= 0 or start >= n_epochs*epoch_sec:
            continue
        first = max(0, int(math.floor(start / epoch_sec)))
        last = min(n_epochs, int(math.ceil(end / epoch_sec)))
        for ep in range(first, last):
            overlap = min(end, (ep+1)*epoch_sec) - max(start, ep*epoch_sec)
            if overlap > 0:
                coverage[ep, 5 if label == -1 else label] += overlap
    labels = np.full(n_epochs, -1, dtype=np.int8)
    tol = 1.e-3
    for c in range(5):
        valid = (np.abs(coverage[:, c] - epoch_sec) <= tol) & \
                (np.abs(coverage.sum(axis=1) - epoch_sec) <= tol)
        labels[valid] = c
    return labels


def compute_epoch_features(epoch: np.ndarray, fs: float) -> np.ndarray:
    """Compute 10 ordered EEG features from one 1-D epoch.

    Power = sum of Welch PSD bins * delta_f; mutually exclusive bands
    [0.5,4), [4,8), [8,13), [13,30]. Last band includes 30 Hz.
    Spectral entropy uses 0.5-30 Hz discrete PSD probabilities.
    ZCR uses zero-mean EEG to limit the impact of EDF DC offsets.
    """
    x = np.asarray(epoch, dtype=np.float64)
    if x.ndim != 1 or x.size < 8 or not np.isfinite(x).all():
        raise ValueError("Epoch must be a finite 1-D array of at least 8 samples")
    if not np.isfinite(fs) or fs <= 60:
        raise ValueError("Sampling rate must exceed 60 Hz")
    nperseg = min(256, x.size//4)
    n_overlap = nperseg // 2
    f, pxx = welch(x, fs=fs, nperseg=nperseg, noverlap=n_overlap,
                   detrend="constant", scaling="density")
    mask = (f >= 0.5) & (f <= 30)
    if not np.any(mask):
        raise ValueError("No PSD bins in 0.5–30 Hz")
    df = float(f[1] - f[0])
    powers = np.array([np.sum(pxx[(f >= lo) & ((f < hi) if j < 3 else (f <= hi))]) * df
                       for j, (lo, hi) in enumerate(BANDS)], dtype=np.float64)
    power_total = float(powers.sum())
    if not np.isfinite(power_total) or power_total <= 0:
        raise ValueError("Zero/invalid spectral power in 0.5–30 Hz")
    rel = powers / power_total
    pdf = pxx[mask].astype(np.float64)
    if pdf.size < 2 or pdf.sum() <= 0:
        raise ValueError("Insufficient spectral bins for entropy")
    pdf /= pdf.sum()
    positive = pdf[pdf > 0]
    entropy = float(np.clip(-np.sum(positive * np.log(positive)) / np.log(pdf.size), 0., 1.))
    # De-mean for ZCR only (removes arbitrary EEG DC offset).
    centered = x - x.mean()
    crossings = np.count_nonzero(np.signbit(centered[1:]) != np.signbit(centered[:-1]))
    zcr = crossings / (x.size / fs)
    features = np.concatenate([np.log10(np.maximum(powers, np.finfo(float).tiny)),
                               rel, [entropy, zcr]]).astype(np.float32)
    if features.shape != (10,) or not np.isfinite(features).all():
        raise ValueError("Invalid computed feature vector")
    return features


def extract_edf_pair(psg_path: str, hyp_path: str, epoch_sec: int = 30) -> dict[str, Any]:
    """Load one PSG/Hypnogram pair; return (N_epoch,10) features and labels.

    Excluded/unscored epochs retain -1 in the returned array; they are
    removed before writing HDF5 by the dataset processor.
    """
    if epoch_sec <= 0:
        raise ValueError("epoch_sec must be positive")
    eeg, fs, label, psg_hdr = _read_eeg(psg_path)
    events, hyp_hdr = _read_stage_annotations(hyp_path)
    samples_ep_float = fs*epoch_sec
    samples_ep = int(round(samples_ep_float))
    if abs(samples_ep - samples_ep_float) > 1.e-6:
        raise ValueError("Epoch length must be an integer number of samples")
    n_epochs = eeg.size // samples_ep
    if n_epochs < 1:
        raise ValueError("PSG has no complete 30s epoch")
    try:
        offset_sec = (_edf_start(hyp_hdr) - _edf_start(psg_hdr)).total_seconds()
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"Cannot align EDF start times: {Path(psg_path).name}") from exc
    if abs(offset_sec) > 86400:
        raise ValueError("PSG/Hypnogram start difference exceeds one day")
    labels = _epoch_stage_labels(n_epochs, epoch_sec, events, offset_sec)
    features = np.zeros((n_epochs, len(FEATURE_NAMES)), dtype=np.float32)
    rejected_nonfinite = 0
    for ep in range(n_epochs):
        # No need to process unlabeled epochs; they will not be cached.
        if labels[ep] < 0:
            continue
        try:
            features[ep] = compute_epoch_features(eeg[ep*samples_ep:(ep+1)*samples_ep], fs)
        except ValueError:
            labels[ep] = -1
            rejected_nonfinite += 1
    return {
        "features": features, "labels": labels, "fs": fs,
        "channel": label, "total_epochs": n_epochs,
        "excluded_epochs": int(np.count_nonzero(labels < 0)),
        "rejected_feature_epochs": rejected_nonfinite,
        "onset_offset_sec": offset_sec,
    }


def _pair_files(root_dir: str | Path) -> tuple[list[tuple[Path, Path]], list[str]]:
    root = Path(root_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Sleep-EDFx root missing: {root}")
    # Match SC4001E0-PSG.edf -> SC4001EC-Hypnogram.edf using all but
    # the final identifier character, not a naive equal-stem match.
    psgs = sorted((p for p in root.rglob("*.edf")
                   if p.name.casefold().endswith("-psg.edf")),
                  key=lambda p: p.name.casefold())
    hyps = sorted((p for p in root.rglob("*.edf")
                   if p.name.casefold().endswith("-hypnogram.edf")),
                  key=lambda p: p.name.casefold())
    if not psgs:
        raise FileNotFoundError(f"No *-PSG.edf in {root}")

    def base(p: Path, suffix: str) -> str:
        stem = p.name[:-len(suffix)]
        if len(stem) < 2:
            raise ValueError(f"Unrecognized Sleep-EDFx filename: {p.name}")
        return stem[:-1].casefold()

    by_hyp: dict[str, list[Path]] = {}
    for hyp in hyps:
        by_hyp.setdefault(base(hyp, "-Hypnogram.edf"), []).append(hyp)
    pairs: list[tuple[Path, Path]] = []
    warnings: list[str] = []
    seen_psg_keys: set[str] = set()
    for psg in psgs:
        key = base(psg, "-PSG.edf")
        if key in seen_psg_keys:
            warnings.append(f"AMBIGUOUS_PSG_KEY={key}")
            continue
        seen_psg_keys.add(key)
        candidates = by_hyp.pop(key, [])
        if len(candidates) != 1:
            warnings.append(f"PAIR_NOT_UNIQUE={psg.name};hyp_matches={len(candidates)}")
            continue
        pairs.append((psg, candidates[0]))
    for key, unmatched in by_hyp.items():
        for hyp in unmatched:
            warnings.append(f"UNMATCHED_HYPNOGRAM={hyp.name};key={key}")
    return pairs, warnings


def _extract_worker(pair: tuple[str, str]) -> tuple[str, dict[str, Any]]:
    psg_path, hyp_path = pair
    return Path(psg_path).stem, extract_edf_pair(psg_path, hyp_path, 30)


def process_dataset(root_dir: str, out_h5: str, n_workers: int = 4) -> None:
    """Process paired EDFs with <=8 CPU workers, write atomic no-overwrite H5."""
    if not 1 <= n_workers <= 8:
        raise ValueError("n_workers must be in [1, 8]")
    out = Path(out_h5)
    if out.exists():
        raise FileExistsError(f"REFUSE_OVERWRITE_EXISTING_H5={out}")
    pairs, preflight_warnings = _pair_files(root_dir)
    if not pairs:
        raise ValueError("No unique PSG/Hypnogram pairs")
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_name(f".{out.name}.partial.{os.getpid()}")
    if temp.exists():
        raise FileExistsError(f"Existing partial output; inspect manually: {temp}")

    counts = np.zeros(5, dtype=np.int64)
    total_epochs = excluded = rejected = succeeded = failed = 0
    failure_list = []
    started = time.perf_counter()
    try:
        with h5py.File(temp, "x") as h5:
            data = h5.create_group("data")
            meta = h5.create_group("meta")
            str_type = h5py.string_dtype(encoding="utf-8")
            meta.create_dataset("feature_names", data=np.asarray(FEATURE_NAMES, dtype=object), dtype=str_type)
            meta.create_dataset("label_map", data="0=W,1=N1,2=N2,3=N3,4=REM,-1=excluded", dtype=str_type)
            meta.create_dataset("fs", data=np.float64(100.))
            meta.create_dataset("epoch_sec", data=np.int32(30))
            meta.attrs["source_corpus"] = "Sleep-EDFx 1.0.0 ONLY"
            meta.attrs["T01_preprocessing"] = "EDF+ TAL, 30s exact-coverage stage assignment, Welch 10 features"
            for msg in preflight_warnings[:30]:
                print(f"WARNING_PAIR={msg}", flush=True)
            print(f"PAIR_PREFLIGHT: unique={len(pairs)} warnings={len(preflight_warnings)} workers={n_workers}", flush=True)
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                jobs = {pool.submit(_extract_worker, (str(psg), str(hyp))): psg.name
                        for psg, hyp in pairs}
                for fut in as_completed(jobs):
                    filename = jobs[fut]
                    try:
                        key, result = fut.result()
                        keep = result["labels"] >= 0
                        f = result["features"][keep]
                        l = result["labels"][keep]
                        if f.ndim != 2 or f.shape[1] != 10 or not len(f):
                            raise ValueError("Zero valid epochs / incorrect feature dimensions")
                        if len(f) != len(l) or not np.isfinite(f).all():
                            raise ValueError("Nonfinite features or label/feature mismatch")
                        if key in data:
                            raise ValueError(f"Duplicate HDF5 group key {key}")
                        g = data.create_group(key)
                        g.create_dataset("features", data=f.astype(np.float32), compression="gzip", compression_opts=1)
                        g.create_dataset("labels", data=l.astype(np.int8), compression="gzip", compression_opts=1)
                        g.attrs["eeg_channel"] = result["channel"]
                        g.attrs["fs_Hz"] = result["fs"]
                        g.attrs["total_epochs"] = result["total_epochs"]
                        g.attrs["excluded_epochs"] = result["excluded_epochs"]
                        g.attrs["rejected_feature_epochs"] = result["rejected_feature_epochs"]
                        g.attrs["hyp_psg_start_offset_s"] = result["onset_offset_sec"]
                        succeeded += 1
                        total_epochs += result["total_epochs"]
                        excluded += result["excluded_epochs"]
                        rejected += result["rejected_feature_epochs"]
                        counts += np.bincount(l, minlength=5)[:5]
                        if succeeded % 20 == 0:
                            print(f"PROGRESS=groups:{succeeded}/{len(pairs)} failures:{failed}", flush=True)
                    except Exception as exc:
                        failed += 1
                        failure = f"{filename}: {type(exc).__name__}: {exc}"
                        failure_list.append(failure)
                        print(f"WARNING_PARSE_ERROR={failure}", flush=True)
            if succeeded == 0:
                raise RuntimeError("No recordings parsed successfully; refusing empty cache")
            h5.flush()
        # Publish only complete, readable HDF5. os.link is an atomic create
        # and never replaces a preexisting final target (NTFS same directory).
        try:
            os.link(temp, out)
        except OSError as exc:
            # On unusual filesystems where NTFS hardlinks are disallowed, use
            # exclusive creation. No overwrite; output could be incomplete if
            # the machine powers off during this fallback copy.
            if out.exists():
                raise FileExistsError(f"REFUSE_OVERWRITE_EXISTING_H5={out}") from exc
            print(f"WARNING_HARDLINK_UNAVAILABLE={type(exc).__name__};EXCLUSIVE_COPY_FALLBACK", flush=True)
            with temp.open("rb") as src, out.open("xb") as dest:
                shutil.copyfileobj(src, dest, length=8*1024*1024)
                dest.flush()
                os.fsync(dest.fileno())
        with h5py.File(out, "r") as f:
            groups_readback = len(f["data"])
            if groups_readback != succeeded:
                raise RuntimeError("Readback group count mismatch")
        elapsed = time.perf_counter() - started
        print("P10-T01 EXTRACTION REPORT", flush=True)
        print(f"TRAINING_EXECUTED=NO", flush=True)
        print(f"PSG_IPA_READ=NO", flush=True)
        print(f"RAW_EEG_EXPORTED=NO", flush=True)
        print(f"PAIRED_RECORDINGS={len(pairs)}", flush=True)
        print(f"H5_GROUPS={succeeded}", flush=True)
        print(f"PAIR_WARNINGS={len(preflight_warnings)}", flush=True)
        print(f"PARSE_FAILURES={failed}", flush=True)
        print(f"TOTAL_EPOCHS={total_epochs}", flush=True)
        print(f"CACHED_EPOCHS={int(counts.sum())}", flush=True)
        print(f"EXCLUDED_EPOCHS={excluded}", flush=True)
        print(f"BAD_PSD_EPOCHS={rejected}", flush=True)
        print(f"T01_WALL_TIME_S={elapsed:.2f}", flush=True)
        print(f"G1_PRECOND_3_GROUPS_GE_150={'PASS' if succeeded >= 150 else 'WARNING'}", flush=True)
        for idx, name in enumerate(("W", "N1", "N2", "N3", "REM")):
            percent = 100 * int(counts[idx]) / max(int(counts.sum()), 1)
            print(f"LABEL_{name}={counts[idx]};PERCENT={percent:.2f}", flush=True)
        if failure_list:
            print("PARSE_FAILURE_FILENAMES_BEGIN", flush=True)
            for failure in failure_list:
                print(failure, flush=True)
            print("PARSE_FAILURE_FILENAMES_END", flush=True)
        print(f"H5_PATH={out}", flush=True)
    finally:
        if temp.exists():
            temp.unlink()
