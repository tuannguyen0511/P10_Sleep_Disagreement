"""P10-T11 E3b Director 2026-11-16 approved dual-montage YASA inference.

Two fixed variants: main (PSG1 Cz-M1; PSG2-5 C4-M1), sensitivity (all F4-M1).
No synthetic channel construction, rereferencing, preprocessing, or model training.
Uses frozen T09 statistical utilities through the previously audited B2 module.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import cohen_kappa_score

from audit_t06 import _majority
from analysis_t11_b2 import (map_yasa_probabilities, e3b_summary,
                             e7_sensitivity, e8_m3, YASA_VERSION,
                             HUMAN_KAPPA_RANGE)

MODES = ('main', 'F4')
APPROVAL_DATE = '2026-11-16'


def _canon(label: str) -> str:
    return re.sub(r'[^a-z0-9]', '', str(label).casefold())


def resolve_channels_director(labels: list[str], mode: str, psg_number: int) -> dict:
    """Exactly the Director-approved channels, with no hidden fallback."""
    if mode not in MODES or psg_number not in range(1, 6):
        raise ValueError('B2D_INVALID_MODE_OR_PSG_NUMBER')
    if len(labels) != len(set(labels)) or len(set(map(_canon, labels))) != len(labels):
        raise ValueError('B2D_DUPLICATE_OR_AMBIGUOUS_CHANNELS')
    normalized = [_canon(s) for s in labels]

    def exact(regex: str) -> list[str]:
        return [labels[i] for i, key in enumerate(normalized)
                if re.fullmatch(regex, key)]

    desired = ('F4-M1' if mode == 'F4' else
               'Cz-M1' if psg_number == 1 else 'C4-M1')
    key = {'Cz-M1': 'czm1', 'C4-M1': 'c4m1', 'F4-M1': 'f4m1'}[desired]
    eeg = exact(r'(?:eeg)?' + key)
    eog = exact(r'(?:eog)?e1m2')
    chin = [labels[i] for i, key in enumerate(normalized)
            if ('chin' in key and (key.startswith('emg') or key.startswith('chin')))]
    if len(eeg) != 1 or len(eog) != 1 or len(chin) != 1:
        raise ValueError('B2D_DIRECTOR_CHANNEL_MISSING_OR_AMBIGUOUS;'
                         f'MODE={mode};PSG={psg_number};EEG_TARGET={desired};'
                         f'EEG_MATCH={eeg};EOG={eog};CHIN_EMG={chin}')
    if len(set((eeg[0], eog[0], chin[0]))) != 3:
        raise ValueError('B2D_CHANNEL_MODALITIES_NOT_DISJOINT')
    return {'eeg': eeg[0], 'eog': eog[0], 'emg': chin[0],
            'eeg_montage': desired, 'mode': mode}


def validate_montages(psg_paths: dict[str, Path], names: list[str],
                      totals: dict[str, int], header_reader) -> list[dict]:
    """Read EDF headers only; returns anonymous per-PSG channel audit."""
    if len(names) != 5 or set(psg_paths) != set(names) or set(totals) != set(names):
        raise RuntimeError('B2D_INVENTORY_MUST_CONTAIN_FIVE_PSG')
    rows = []
    for i, name in enumerate(names, 1):
        header = header_reader(psg_paths[name])
        labels = list(header['labels'])
        n_full = int(float(header['n_records']) * float(header['record_sec']) // 30)
        if n_full != totals[name]:
            raise RuntimeError(f'B2D_T07_FULL_GRID_MISMATCH=PSG_{i}')
        choice = {}
        for mode in MODES:
            selected = resolve_channels_director(labels, mode, i)
            fs = {k: float(header['samples_per_record'][labels.index(selected[k])] /
                           header['record_sec']) for k in ('eeg', 'eog', 'emg')}
            if any(not np.isfinite(z) or z < 81 for z in fs.values()):
                raise ValueError(f'B2D_YASA_SAMPLING_FREQUENCY_INVALID=PSG_{i};{mode}')
            units = {k: str(header['units'][labels.index(selected[k])])
                     for k in ('eeg', 'eog', 'emg')}
            if any(_canon(u) not in ('uv', 'microvolts', 'microvolt') for u in units.values()):
                raise ValueError(f'B2D_REQUIRED_PSG_CHANNEL_UNITS_NOT_MICROVOLT=PSG_{i};{mode}')
            choice[mode] = {'channels': selected, 'fs_hz': fs, 'edf_units': units}
        rows.append({'psg': f'PSG_{i}', 'n_original_epochs': n_full,
                     'main': choice['main'], 'F4': choice['F4']})
    return rows


def infer_dual_montage(psg_paths: dict[str, Path], a: dict) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Same YASA API, input PSD epoch grid and class order for both variants."""
    import mne
    import yasa

    if str(yasa.__version__) != YASA_VERSION:
        raise RuntimeError('B2D_YASA_VERSION_MISMATCH=' + str(yasa.__version__))
    names = list(a['names'])
    if len(names) != 5 or set(psg_paths) != set(names):
        raise RuntimeError('B2D_INFERENCE_PSG_INVENTORY_INVALID')
    probabilities = {mode: np.full((a['n'], 5), np.nan, dtype=np.float64)
                     for mode in MODES}
    records = []
    for n_psg, name in enumerate(names, 1):
        raw = mne.io.read_raw_edf(str(psg_paths[name]), preload=False,
                                  verbose='ERROR', infer_types=False,
                                  stim_channel=None)
        try:
            if raw.first_samp != 0:
                raise RuntimeError(f'B2D_CROPPED_RAW_PSG_{n_psg}')
            n_full = int(math.floor(raw.n_times / float(raw.info['sfreq']) / 30.0 + 1e-9))
            timeline = a['timelines'][n_psg-1]
            if n_full != len(timeline):
                raise RuntimeError(f'B2D_MNE_ORIGINAL_GRID_MISMATCH=PSG_{n_psg}')
            ix = np.asarray(a['lookup'][name], dtype=int)
            original_ix = np.asarray(a['epoch'][ix], dtype=int)
            if (len(np.unique(original_ix)) != len(ix) or
                    np.any(original_ix < 0) or np.any(original_ix >= n_full)):
                raise RuntimeError(f'B2D_ANALYTIC_ALIGNMENT_INVALID=PSG_{n_psg}')
            info = {'psg': f'PSG_{n_psg}', 'n_original_epochs': n_full,
                    'n_analytic_epochs': len(ix), 'modes': {}}
            for mode in MODES:
                selected = resolve_channels_director(list(raw.ch_names), mode, n_psg)
                chosen = [selected['eeg'], selected['eog'], selected['emg']]
                sub = raw.copy().pick(chosen).load_data(verbose='ERROR')
                try:
                    sub.set_channel_types({selected['eeg']: 'eeg',
                                           selected['eog']: 'eog',
                                           selected['emg']: 'emg'}, verbose='ERROR')
                    # Exactly metadata=None. No age, male/sex or inferred subject metadata.
                    model = yasa.SleepStaging(sub, eeg_name=selected['eeg'],
                                              eog_name=selected['eog'],
                                              emg_name=selected['emg'], metadata=None)
                    hyp = model.predict()
                    full_p = map_yasa_probabilities(hyp, n_full)
                    probabilities[mode][ix] = full_p[original_ix]
                    info['modes'][mode] = {
                        'channels': selected,
                        'epoch_alignment_error_s': 0.0,
                        'original_analytic_indices_preserved': True,
                        'metadata_argument': None, 'age_passed': False, 'sex_passed': False,
                        'additional_filtering': False, 'rereferencing': False,
                        'preprocessing': 'YASA default only; MNE EDF physical scaling'}
                    del model, hyp, full_p
                finally:
                    sub.close()
            records.append(info)
        finally:
            raw.close()
    for mode, p in probabilities.items():
        if (p.shape != (a['n'], 5) or not np.isfinite(p).all() or
                np.any(p < 0) or np.max(np.abs(p.sum(1)-1)) > 1e-5):
            raise RuntimeError(f'B2D_G6_PROBABILITY_NORMALIZATION_FAIL={mode}')
    return probabilities, records


def per_psg_kappas(source: dict, p: np.ndarray) -> list[dict]:
    """Additional descriptive model κ versus human manual-majority and LOO per PSG."""
    pred = np.argmax(p, axis=1)
    majority = np.asarray(source['majority'])
    tied = np.asarray(source['tie'], dtype=bool)
    votes = np.asarray(source['v']['V_man'])
    rows = []
    for n_psg, name in enumerate(source['psg_names'], 1):
        mask = np.asarray(source['v']['psg_id']).astype(str) == name
        ok = mask & ~tied
        if ok.sum() < 10:
            raise RuntimeError(f'B2D_KAPPA_TOO_FEW_EPOCHS=PSG_{n_psg}')
        kappa = float(cohen_kappa_score(majority[ok], pred[ok], labels=list(range(5))))
        if not np.isfinite(kappa):
            raise RuntimeError(f'B2D_KAPPA_UNDEFINED=PSG_{n_psg}')
        loo = []
        for scorer in range(12):
            consensus, tie_loo, _ = _majority(np.delete(votes, scorer, axis=1).T)
            use = mask & (votes[:, scorer] >= 0) & ~tie_loo
            if not use.any():
                raise RuntimeError(f'B2D_PSG_SCORER_LOO_NO_VALID=PSG_{n_psg};SCORER={scorer+1}')
            v = float(cohen_kappa_score(consensus[use], pred[use], labels=list(range(5))))
            if not np.isfinite(v):
                raise RuntimeError(f'B2D_PSG_SCORER_LOO_UNDEFINED=PSG_{n_psg}')
            loo.append(v)
        rows.append({'psg': f'PSG_{n_psg}', 'n_untied': int(ok.sum()),
                     'kappa_vs_manual_majority': kappa,
                     'mean_kappa_LOO_12': float(np.mean(loo))})
    return rows


def summarize_s4_sign(main: dict, f4: dict) -> dict:
    x = main['S4']['pooled']['rho_pooled']
    y = f4['S4']['pooled']['rho_pooled']
    if x is None or y is None or not np.isfinite(x) or not np.isfinite(y):
        status = 'INDETERMINATE'
    elif x == 0 or y == 0:
        status = 'ZERO_EFFECT_SIGN_UNDETERMINED'
    elif np.sign(x) == np.sign(y):
        status = 'SAME_SIGN'
    else:
        status = 'OPPOSITE_SIGN'
    return {'status': status, 'S4_main_rho': x, 'S4_F4_rho': y,
            'primary_selected_in_advance': 'main',
            'interpretation_rule': ('If same sign, channel-choice sign robust; '
                                    'if opposite sign, report both without choosing by result'),
            'do_not_claim_causality': True}


def dual_analysis(source: dict, a: dict, probs: dict[str, np.ndarray],
                  t09: dict, baseline: np.ndarray, *, n_boot: int) -> dict:
    if set(probs) != set(MODES):
        raise ValueError('B2D_MISSING_VARIANT')
    results = {}
    for mode in MODES:
        p = probs[mode]
        e3 = e3b_summary(source, p, t09, baseline, n_boot=n_boot)
        e7 = e7_sensitivity(source, {'M1': source['probs']['M1'],
                                     'M2': source['probs']['M2'], 'M3': p})
        e8 = e8_m3(a, p, n_boot=n_boot)
        per_psg = per_psg_kappas(source, p)
        e3['per_psg_kappa'] = per_psg
        e3['PSG_1_kappa'] = per_psg[0]
        e3['variant'] = mode
        e3['competence_gate'] = ('human-level' if e3['competence'] == 'inside' else e3['competence'])
        e3['YASA_metadata'] = None
        e3['age_supplied'] = False
        e3['sex_supplied'] = False
        e8['variant'] = mode
        if int(e3['n_analytic_epochs']) != a['n'] or int(e8['n_S7']) != int(a['s7'].sum()):
            raise RuntimeError('B2D_BASELINE_COUNTS_CHANGED')
        results[mode] = {'E3b': e3, 'E7': e7, 'E8_M3': e8}
    return {'variants': results,
            'S4_montage_comparison': summarize_s4_sign(results['main']['E3b'],
                                                        results['F4']['E3b'])}
