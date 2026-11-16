"""Synthetic tests only; creates NO patient-data artifacts and reads NO real EDF."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))  # python -I
from extract_features import compute_epoch_features, extract_edf_pair, _pair_files, process_dataset


def _pad(text: str, width: int) -> bytes:
    encoded = str(text).encode("ascii")
    assert len(encoded) <= width
    return encoded.ljust(width, b" ")


def _edf_header(labels: list[str], n_rec: int, sec: int, samples: list[int],
                annotation: bool = False) -> bytes:
    n_sig = len(labels)
    channels = [
        (16, labels),
        (80, [""]*n_sig),
        (8, ["" if annotation else "uV"]*n_sig),
        (8, ["-100"]*n_sig),
        (8, ["100"]*n_sig),
        (8, ["-32768"]*n_sig),
        (8, ["32767"]*n_sig),
        (80, [""]*n_sig),
        (8, [str(n) for n in samples]),
        (32, [""]*n_sig),
    ]
    fixed = b"".join([
        _pad("0", 8), _pad("", 80), _pad("", 80), _pad("01.01.01", 8),
        _pad("22.00.00", 8), _pad(str(256+n_sig*256), 8),
        _pad("EDF+C" if annotation else "", 44),
        _pad(str(n_rec), 8), _pad(str(sec), 8), _pad(str(n_sig), 4),
    ])
    assert len(fixed) == 256
    out = fixed + b"".join(_pad(value, width)
                           for width, values in channels for value in values)
    assert len(out) == 256+n_sig*256
    return out


def _write_fake_pair(tmp: Path) -> tuple[Path, Path]:
    sig_path = tmp / "SC4001E0-PSG.edf"
    hyp_path = tmp / "SC4001EC-Hypnogram.edf"
    rng = np.random.default_rng(42)
    # Ten 30s records, one EEG Fpz-Cz channel at 100 Hz.
    digital = (rng.normal(0, 3500, 30000)).clip(-20000, 20000).astype("<i2")
    with sig_path.open("wb") as fh:
        fh.write(_edf_header(["EEG Fpz-Cz"], 10, 30, [3000]))
        fh.write(digital.tobytes())
    stages = [(0,60,"Sleep stage W"), (60,30,"Sleep stage 1"),
              (90,60,"Sleep stage 2"), (150,30,"Sleep stage 3"),
              (180,30,"Sleep stage 4"), (210,30,"Sleep stage R"),
              (240,30,"Movement time"), (270,30,"Sleep stage ?")]
    text = b"+0\x14\x14\x00"  # timekeeping-only TAL, no duration
    # A non-stage annotation without a duration must not cause a stage error.
    text += b"+15\x14Lights off\x14\x00"
    for onset, duration, label in stages:
        text += (f"+{onset}\x15{duration}\x14{label}\x14\x00").encode("ascii")
    assert len(text) < 1024
    # Real EDF+ uses BOTH bytes of every 16-bit annotation slot. Intentionally
    # pack consecutive ASCII bytes, so an old [::2] parser would fail.
    if len(text) % 2:
        text += b"\x00"
    encoded = np.frombuffer(text, dtype="<i2")
    padded = np.zeros(1024, dtype="<i2")
    padded[:len(encoded)] = encoded
    with hyp_path.open("wb") as fh:
        fh.write(_edf_header(["EDF Annotations"], 1, 300, [1024], annotation=True))
        fh.write(padded.tobytes())
    return sig_path, hyp_path


def main() -> None:
    rng = np.random.default_rng(42)
    x = rng.standard_normal(3000)
    vec = compute_epoch_features(x, 100.)
    assert vec.shape == (10,), f"wrong shape: {vec.shape}"
    assert np.all(np.isfinite(vec)), "NaN or infinity in features"
    assert np.isclose(vec[4:8].sum(), 1.0, atol=1e-3), "relative bands do not sum to 1"
    assert 0 <= vec[8] <= 1, "spectral entropy outside [0,1]"
    assert vec[9] >= 0, "negative ZCR"
    # ZCR should be invariant to large constant DC offsets, up to rounding.
    vec_offset = compute_epoch_features(x + 20., 100.)
    assert np.isclose(vec[9], vec_offset[9], atol=1e-5), "ZCR DC-offset sensitive"
    print("SYNTHETIC_FEATURE_10_FINITE_REL_SUM=PASS")

    with tempfile.TemporaryDirectory(prefix="p10_t01_synthetic_") as d:
        root = Path(d)
        psg, hyp = _write_fake_pair(root)
        pairs, warnings = _pair_files(root)
        assert len(pairs) == 1 and not warnings, f"pairing failed: {warnings}"
        out = extract_edf_pair(str(psg), str(hyp), epoch_sec=30)
        assert out["features"].shape == (10, 10), out["features"].shape
        assert out["labels"].tolist() == [0,0,1,2,2,3,3,4,-1,-1], out["labels"]
        assert np.isfinite(out["features"]).all()
        assert out["excluded_epochs"] == 2
        print("SYNTHETIC_EDFPLUS_TWO_BYTES_PER_SLOT=PASS")
        print("SYNTHETIC_TIMEKEEPING_AND_NONSTAGE_TALS_IGNORED=PASS")
        print("SYNTHETIC_EDF_EDFPLUS_TAL_ALIGNMENT_AND_EXCLUSION=PASS")
        # Regression for the real Sleep-EDFx annotation-only hypnograms:
        # their EDF+ header may declare data-record duration equal to 0.
        # Alter only the eight-byte duration field of the fake hypnogram.
        with hyp.open("r+b") as fh:
            fh.seek(244)
            fh.write(_pad("0", 8))
        zero_duration_out = extract_edf_pair(str(psg), str(hyp), epoch_sec=30)
        assert zero_duration_out["labels"].tolist() == out["labels"].tolist()
        assert np.array_equal(zero_duration_out["features"], out["features"])
        print("SYNTHETIC_ZERO_DURATION_ANNOTATION_ONLY_EDFPLUS=PASS")
        # The exception must not permit a zero-duration PSG signal.
        with psg.open("r+b") as fh:
            fh.seek(244)
            old_dur = fh.read(8)
            fh.seek(244)
            fh.write(_pad("0", 8))
        try:
            extract_edf_pair(str(psg), str(hyp), epoch_sec=30)
        except ValueError as exc:
            assert "Invalid EDF record duration" in str(exc), str(exc)
        else:
            raise AssertionError("Zero-duration signal PSG unexpectedly accepted")
        finally:
            with psg.open("r+b") as fh:
                fh.seek(244)
                fh.write(old_dur)
        print("SYNTHETIC_ZERO_DURATION_SIGNAL_PSG_REJECTED=PASS")
        # Reject an invalid duration associated with a *recognized* stage.
        from extract_features import _read_stage_annotations
        hyp_bytes = hyp.read_bytes()
        assert b"+60\x1530\x14Sleep stage 1" in hyp_bytes
        hyp.write_bytes(hyp_bytes.replace(
            b"+60\x1530\x14Sleep stage 1", b"+60\x150 \x14Sleep stage 1", 1))
        try:
            _read_stage_annotations(hyp)
        except ValueError as exc:
            assert "Invalid EDF+ stage interval" in str(exc), str(exc)
        else:
            raise AssertionError("Zero-duration recognized stage unexpectedly accepted")
        finally:
            hyp.write_bytes(hyp_bytes)
        print("SYNTHETIC_INVALID_STAGE_DURATION_REJECTED=PASS")
        # Unknown labels must not be silently dropped or mapped to a class.
        assert b"Sleep stage 1" in hyp_bytes
        hyp.write_bytes(hyp_bytes.replace(b"Sleep stage 1", b"Sleep stage Z", 1))
        try:
            _read_stage_annotations(hyp)
        except ValueError as exc:
            assert "Unknown Sleep-EDFx stages" in str(exc), str(exc)
        else:
            raise AssertionError("Unknown stage unexpectedly accepted")
        finally:
            hyp.write_bytes(hyp_bytes)
        print("SYNTHETIC_UNKNOWN_STAGE_REJECTED=PASS")
        import h5py
        h5_file = root / "fake_sleep_edfx_features.h5"
        from contextlib import redirect_stdout
        from io import StringIO
        with redirect_stdout(StringIO()):
            process_dataset(str(root), str(h5_file), n_workers=1)
        with h5py.File(h5_file, "r") as file:
            assert len(file["data"]) == 1
            gp = file["data/SC4001E0-PSG"]
            assert gp["features"].shape == (8, 10)
            assert gp["labels"][:].tolist() == [0,0,1,2,2,3,3,4]
            assert file["meta/feature_names"].shape == (10,)
            assert float(file["meta/fs"][()]) == 100.0
        try:
            process_dataset(str(root), str(h5_file), n_workers=1)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Existing H5 was not protected")
        print("SYNTHETIC_HDF5_SAVE_AND_NO_OVERWRITE=PASS")
    print("SYNTHETIC_TEST_EXIT_CODE=0")


if __name__ == "__main__":
    main()
