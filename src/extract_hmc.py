"""T08: HMC/PSG-IPA 3-channel extraction with frozen EDF/T04 signal primitives.

Read-only EDF access; no T07 votes, human-disagreement analysis, or model use.
Every H5 publication is no-replace; PSG-IPA F4 must equal frozen T04 H5.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from scipy.signal import resample_poly
from extract_features import _parse_edf_header, _epoch_stage_labels
from extract_psgipa import (_discover, _manual_stage_events, _header_offset,
                            _read_calibrated_channel, _norm)
from audit_t06 import _inspect_one_annotation, redact_count

TARGET_FS = 100
EPOCH_SEC = 30
STAGES = ('W', 'N1', 'N2', 'N3', 'REM')
CHANNELS = ('F4-M1', 'E1-M2', 'EMG chin')


def _find_signal_channels(hdr: dict) -> dict:
    labels = hdr['labels']
    result = {}
    for key, pattern in [('F4-M1', r'\bf4\s*[-/]\s*m1\b'),
                         ('E1-M2', r'\be1\s*[-/]\s*m2\b')]:
        hits = [i for i, s in enumerate(labels) if re.search(pattern, s, re.I) and
                'edf annotations' not in s.casefold()]
        if len(hits) == 1:
            i = hits[0]
            result[key] = {'idx': i, 'label': labels[i], 'fs': float(hdr['samples_per_record'][i]/hdr['record_sec'])}
        elif len(hits) > 1:
            raise ValueError(f'AMBIGUOUS_CHANNEL={key}')
    hits = [i for i, s in enumerate(labels) if 'emg' in s.casefold() and 'chin' in s.casefold()]
    if len(hits) == 1:
        i = hits[0]
        result['EMG chin'] = {'idx': i, 'label': labels[i], 'fs': float(hdr['samples_per_record'][i]/hdr['record_sec'])}
    elif len(hits) > 1:
        raise ValueError('AMBIGUOUS_CHANNEL=EMG_chin')
    for value in result.values():
        if not math.isfinite(value['fs']) or value['fs'] <= 0:
            raise ValueError('INVALID_SIGNAL_SAMPLE_RATE')
    return result


def hmc_pairs(hmc_root: Path) -> list[tuple[Path, Path]]:
    folder = hmc_root / 'recordings' if (hmc_root/'recordings').is_dir() else hmc_root
    if not folder.is_dir():
        raise FileNotFoundError(f'HMC_RECORDINGS_NOT_FOUND={folder}')
    psgs = sorted(p for p in folder.glob('SN*.edf') if re.fullmatch(r'SN\d{3}', p.stem, flags=re.I))
    anns = sorted(folder.glob('SN*_sleepscoring.edf'))
    pairs = [(p, folder / f'{p.stem}_sleepscoring.edf') for p in psgs]
    if len(psgs) != 151 or len(anns) != 151 or any(not a.is_file() for _,a in pairs):
        raise ValueError(f'HMC_FILE_PAIR_COUNT_INVALID;PSG={len(psgs)};ANNOTATIONS={len(anns)};EXPECTED=151')
    if {p.resolve() for _,p in pairs} != {p.resolve() for p in anns}:
        raise ValueError('HMC_UNPAIRED_SLEEP_SCORING_EDF')
    return pairs


def _raw_patient_hash(psg: Path) -> str | None:
    with psg.open('rb') as f:
        f.seek(8)
        text = f.read(80).strip(b' \x00')
    if not text or text.lower() in (b'x',b'unknown',b'anonymous',b'anonymized'):
        return None
    return hashlib.sha256(text).hexdigest()


def _header_signature(hdr: dict) -> str:
    obj = (int(hdr['n_records']), round(float(hdr['record_sec']),6), len(hdr['labels']))
    return hashlib.sha256(json.dumps(obj).encode('ascii')).hexdigest()


def _channel_metadata(psg: Path) -> tuple[dict,dict]:
    hdr = _parse_edf_header(psg)
    if hdr['record_sec'] <= 0:
        raise ValueError(f'PSG_RECORD_DURATION_INVALID={psg.stem}')
    return hdr, _find_signal_channels(hdr)


def preflight(hmc_root: Path, psgipa_root: Path, drive_root: Path) -> dict:
    free_gb = shutil.disk_usage(drive_root).free / (1024**3)
    print(f'T08_PREFLIGHT_D_FREE_GIB={free_gb:.3f};MIN_REQUIRED_GIB=10',flush=True)
    if free_gb < 10:
        raise RuntimeError('T08_DISK_FREE_LT_10_GIB')
    hmc = hmc_pairs(hmc_root)
    ipa = [(p, None) for p,_ in _discover(psgipa_root)]
    missing = Counter(); anomalies=[]; vocab = Counter()
    patient_hashes = set(); header_hashes = set(); unknown_patients=0
    hmc_stats=[]; ipa_stats=[]
    for p,a in hmc:
        hdr, channels = _channel_metadata(p)
        absent = [ch for ch in CHANNELS if ch not in channels]
        for ch in absent: missing[ch] += 1
        ph = _raw_patient_hash(p)
        if ph is None: unknown_patients += 1
        else: patient_hashes.add(ph)
        header_hashes.add(_header_signature(hdr))
        # Frozen TAL and vocabulary reader. Stage strings are aggregate only.
        result = _inspect_one_annotation(a,hdr,int(hdr['n_records']*hdr['record_sec']//30))
        vocab.update(result['raw_label_counts'])
        bad = [s for s,n in result['mapped_label_counts'].items() if s=='UNMAPPED' and n]
        if bad or result['max_onset_or_duration_grid_error_s']>1e-3:
            anomalies.append(p.stem)
        hmc_stats.append({'record':p.stem,'duration_s':hdr['n_records']*hdr['record_sec'],
                          'channels':{c:{'label':v['label'],'fs_hz':v['fs']} for c,v in channels.items()},
                          'missing':absent,'label_grid_error_s':result['max_onset_or_duration_grid_error_s']})
    patient_matches=header_matches=0
    for p,_ in ipa:
        hdr, channels = _channel_metadata(p)
        ipa_stats.append({'record':p.stem,'channels':{c:{'label':v['label'],'fs_hz':v['fs']} for c,v in channels.items()},
                          'missing':[c for c in CHANNELS if c not in channels]})
        ph=_raw_patient_hash(p)
        if ph is not None and ph in patient_hashes: patient_matches+=1
        if _header_signature(hdr) in header_hashes: header_matches+=1
    from audit_t06 import _map_raw_label
    vocab_report=[{'raw_label':s, 'mapped_to':_map_raw_label(s), 'count':redact_count(n)} for s,n in sorted(vocab.items())]
    if any(item['mapped_to']=='UNMAPPED' or _norm(item['raw_label']).startswith('sleepstage') for item in vocab_report):
        raise RuntimeError('HMC_UNKNOWN_STAGING_TERMS')
    if any(item['missing'] for item in ipa_stats):
        raise RuntimeError('PSGIPA_THREE_CHANNELS_NOT_FOUND')
    result = {'disk_free_gib':free_gb,'hmc_psg_count':len(hmc),'hmc_annotation_count':len(hmc),
              'hmc':hmc_stats,'psgipa':ipa_stats,'hmc_missing_counts':{c:redact_count(missing[c]) for c in CHANNELS},
              'hmc_label_vocabulary':vocab_report,'hmc_grid_anomalies':anomalies,
              'overlap_header_patient_hash_matches':patient_matches,
              'overlap_header_structure_hash_matches':header_matches,
              'hmc_blank_patient_headers':unknown_patients,
              'overlap_limitation':'Header hashes cannot establish patient-level independence; de-identified patient fields may differ'}
    print(f'T08_HMC_PREFLIGHT_PSG={len(hmc)};SLEEP_SCORING_EDF={len(hmc)};MISSING_CHANNELS={result["hmc_missing_counts"]};'
          f'GRID_ANOMALY_FILES={len(anomalies)}',flush=True)
    for x in hmc_stats:
        print(f'T08_HMC_CHANNELS={x["record"]};'+ ';'.join(f'{c}:{x["channels"].get(c,{"label":"MISSING","fs_hz":"NA"})["label"]}@'
              f'{x["channels"].get(c,{"fs_hz":"NA"})["fs_hz"]}' for c in CHANNELS),flush=True)
    for x in ipa_stats:
        print(f'T08_IPA_CHANNELS={x["record"]};'+ ';'.join(f'{c}:{x["channels"].get(c,{"label":"MISSING","fs_hz":"NA"})["label"]}@'
              f'{x["channels"].get(c,{"fs_hz":"NA"})["fs_hz"]}' for c in CHANNELS),flush=True)
    print('T08_HMC_RAW_LABEL_MAPPING='+json.dumps(vocab_report,ensure_ascii=False),flush=True)
    print(f'T08_PATIENT_HEADER_HASH_MATCHES={patient_matches};HEADER_TUPLE_HASH_MATCHES={header_matches};'
          f'UNKNOWN_HMC_PATIENT_HEADERS={unknown_patients};NOT_PROOF_OF_INDEPENDENCE=YES',flush=True)
    if anomalies:
        raise RuntimeError('HMC_LABEL_GRID_ANOMALIES_REQUIRE_STOP')
    print('T08_PREFLIGHT_PASS=YES;TRAINING=NO;PSGIPA_DISAGREEMENT_NOT_READ=YES',flush=True)
    return result


def _resample_wave(hdr: dict, channel: dict, record: str) -> np.ndarray:
    fs = channel['fs']
    frac = Fraction(TARGET_FS/fs).limit_denominator(10000)
    if not np.isclose(fs*frac.numerator/frac.denominator,TARGET_FS,atol=1e-6,rtol=0):
        raise ValueError(f'UNREPRESENTABLE_FS={record}:{channel["label"]}:{fs}')
    if not np.isclose(fs,256,atol=1e-6,rtol=0):
        print(f'T08_NON256_CHANNEL={record};{channel["label"]};FS={fs:g};'
              f'UPSAMPLE={frac.numerator};DOWNSAMPLE={frac.denominator}',flush=True)
    signal=_read_calibrated_channel(hdr,channel['idx'])
    result=resample_poly(signal,frac.numerator,frac.denominator)
    if not np.isfinite(result).all(): raise ValueError(f'NONFINITE_SIGNAL={record}')
    return result


def _extract_record(psg: Path, ann: Path | None, ref: h5py.Group | None) -> dict:
    hdr, channels = _channel_metadata(psg)
    if any(ch not in channels for ch in CHANNELS):
        raise ValueError(f'RECORD_MISSING_REQUIRED_CHANNEL={psg.stem}')
    duration = float(hdr['n_records']*hdr['record_sec'])
    full_epochs=int(math.floor(duration/EPOCH_SEC+1e-10))
    if full_epochs <= 0: raise ValueError(f'RECORD_NO_COMPLETE_EPOCH={psg.stem}')
    arrays=[]
    for ch in CHANNELS:
        wav=_resample_wave(hdr,channels[ch],psg.stem)
        if len(wav)<full_epochs*3000:
            raise ValueError(f'RESAMPLE_TOO_SHORT={psg.stem}:{ch}')
        arrays.append(wav[:full_epochs*3000].reshape(full_epochs,3000).astype('f4'))
    f4_max_diff=None
    if ref is not None:
        # Frozen T04 reference preserves the original full-record epoch indices.
        indices=ref['epoch_indices'][:].astype('i4')
        if int(ref.attrs['total_epochs']) != full_epochs:
            raise ValueError(f'PSGIPA_EPOCH_COUNT_MISMATCH={psg.stem}')
        f4_max_diff=0.0
        for start in range(0,len(indices),256):
            i=indices[start:start+256]
            original=arrays[0][i].astype('f8')
            expected=ref['epochs'][start:start+256].astype('f8')
            if original.shape!=expected.shape:raise ValueError('PSGIPA_F4_SHAPE_MISMATCH')
            f4_max_diff=max(f4_max_diff,float(np.max(np.abs(original-expected))))
        if f4_max_diff>1e-6:
            raise ValueError(f'PSGIPA_F4_T04_MISMATCH={psg.stem}:{f4_max_diff}')
        labels=ref['labels_hard'][:].astype('i1')
    else:
        assert ann is not None
        events, ann_hdr = _manual_stage_events(ann)
        offset = _header_offset(ann_hdr,hdr)
        original = _epoch_stage_labels(full_epochs,EPOCH_SEC,events,offset)
        indices=np.flatnonzero(original>=0).astype('i4')
        labels=original[indices].astype('i1')
    if not len(indices): raise ValueError(f'NO_VALID_STAGES={psg.stem}')
    out=np.stack([arr[indices] for arr in arrays],axis=1)
    if out.shape != (len(labels),3,3000) or not np.isfinite(out).all():
        raise ValueError(f'INVALID_EXTRACTED_EPOCHS={psg.stem}')
    return {'epochs':out,'labels':labels,'epoch_indices':indices,
            'channel_metadata':{c:{'label':v['label'],'fs_hz':v['fs']} for c,v in channels.items()},
            'total_epochs':full_epochs,'f4_max_abs_diff':f4_max_diff}


def _publish(tmp: Path, dst: Path) -> None:
    if dst.exists(): raise FileExistsError(f'T08_OUTPUT_ALREADY_EXISTS={dst}')
    try: os.link(tmp,dst)
    except OSError:
        with tmp.open('rb') as r, dst.open('xb') as w:
            shutil.copyfileobj(r,w,8*1024*1024)
            w.flush();os.fsync(w.fileno())


def _extract_h5(pairs: list[tuple[Path,Path | None]], out: Path,
                ref_path: Path | None=None) -> dict:
    if out.exists(): raise FileExistsError(f'REFUSE_OVERWRITE={out}')
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_name(f'.{out.name}.partial.{os.getpid()}')
    if tmp.exists(): raise FileExistsError(f'EXISTING_PARTIAL={tmp}')
    counts=Counter(); skipped=[]; valid=0; meta=[];max_f4_diff=0.0
    try:
        refh5=h5py.File(ref_path,'r') if ref_path is not None else None
        try:
            with h5py.File(tmp,'x') as f:
                data=f.create_group('data'); m=f.create_group('meta')
                m.create_dataset('fs',data=100.0);m.create_dataset('epoch_sec',data=30.0)
                m.create_dataset('label_map',data='W:0,N1:1,N2:2,N3:3,REM:4',dtype=h5py.string_dtype('utf-8'))
                m.attrs['channel_order']='F4-M1,E1-M2,EMG chin'
                m.attrs['source']='PSG-IPA evaluation-only' if refh5 is not None else 'HMC 1.1 training dataset'
                for k,(psg,ann) in enumerate(pairs,1):
                    hdr, channels=_channel_metadata(psg)
                    miss=[c for c in CHANNELS if c not in channels]
                    if miss and refh5 is None:
                        skipped.append({'record':psg.stem,'reason':'MISSING_CHANNELS:'+','.join(miss)})
                        print(f'T08_HMC_SKIPPED={psg.stem};MISSING={miss}',flush=True)
                        continue
                    ref=refh5['data'][psg.stem] if refh5 is not None else None
                    rec=_extract_record(psg,ann,ref)
                    g=data.create_group(psg.stem)
                    x=rec['epochs'];n=len(x)
                    g.create_dataset('epochs',data=x,compression='lzf',chunks=(min(12,n),3,3000))
                    g.create_dataset('labels',data=rec['labels'],compression='lzf')
                    g.create_dataset('epoch_indices',data=rec['epoch_indices'],compression='lzf')
                    g.attrs['record_id']=psg.stem
                    g.attrs['total_epochs']=rec['total_epochs']
                    if rec['f4_max_abs_diff'] is not None:
                        g.attrs['f4_max_abs_diff']=rec['f4_max_abs_diff']
                        max_f4_diff=max(max_f4_diff,rec['f4_max_abs_diff'])
                    g.attrs['channel_metadata_json']=json.dumps(rec['channel_metadata'])
                    counts.update({str(i):int(np.count_nonzero(rec['labels']==i)) for i in range(5)})
                    valid+=n
                    meta.append({'record':psg.stem,'epochs':n,'channels':rec['channel_metadata'],
                                 'f4_max_abs_diff':rec['f4_max_abs_diff']})
                    print(f'T08_EXTRACT_PROGRESS={k}/{len(pairs)};RECORD={psg.stem};EPOCHS={n};'
                          f'SOURCE={"PSGIPA" if refh5 is not None else "HMC"}',flush=True)
                m.attrs['complete_records']=len(data)
                f.flush()
        finally:
            if refh5 is not None: refh5.close()
        if ref_path is not None and len(meta)!=5:
            raise RuntimeError('PSGIPA_RAW3_NOT_FIVE_GROUPS')
        if ref_path is None and len(meta)<3:
            raise RuntimeError('HMC_NOT_ENOUGH_VALID_RECORDINGS')
        _publish(tmp,out)
        with h5py.File(out,'r') as check:
            if len(check['data'])!=len(meta):raise RuntimeError('EXTRACT_READBACK_MISMATCH')
        print(f'T08_H5_CREATED={out};GROUPS={len(meta)};EPOCHS={valid};SKIPPED={len(skipped)};F4_MAX_DIFF={max_f4_diff:.9g}',flush=True)
        return {'groups':len(meta),'epochs':valid,'skipped':skipped,'records':meta,
                'class_counts':dict(counts),'f4_max_abs_diff':max_f4_diff}
    finally:
        if tmp.exists(): tmp.unlink()


def _verify_h5_for_reuse(path: Path, expected_keys: set[str],
                         ref_path: Path | None = None) -> dict:
    """Read-only validation of completed caches; permits recovery without overwriting."""
    total=0
    with h5py.File(path,'r') as f:
        if set(f['data']) != expected_keys or int(f['meta'].attrs['complete_records']) != len(expected_keys):
            raise ValueError(f'REUSED_T08_CACHE_RECORD_SET_INVALID={path}')
        if float(f['meta/fs'][()])!=100 or float(f['meta/epoch_sec'][()])!=30:
            raise ValueError('REUSED_T08_CACHE_META_INVALID')
        ref=h5py.File(ref_path,'r') if ref_path else None
        try:
            for key in sorted(expected_keys):
                g=f['data'][key];n=len(g['labels']);total+=n
                if n<1 or g['epochs'].shape!=(n,3,3000) or g['epoch_indices'].shape!=(n,):
                    raise ValueError(f'REUSED_T08_CACHE_SHAPE_INVALID={key}')
                if ref is not None:
                    r=ref['data'][key]
                    if not np.array_equal(g['labels'][:],r['labels_hard'][:]) or not np.array_equal(g['epoch_indices'][:],r['epoch_indices'][:]):
                        raise ValueError(f'REUSED_PSGIPA_EPOCH_ALIGNMENT_INVALID={key}')
                    for start in range(0,n,128):
                        x=g['epochs'][start:start+128,0,:]
                        y=r['epochs'][start:start+128]
                        if not np.allclose(x,y,atol=1e-6,rtol=0):
                            raise ValueError(f'REUSED_PSGIPA_F4_CHANGED={key}')
        finally:
            if ref is not None:ref.close()
    print(f'T08_H5_REUSED_VERIFIED={path};GROUPS={len(expected_keys)};EPOCHS={total}',flush=True)
    return {'groups':len(expected_keys),'epochs':total,'reused':True}


def extract_all(hmc_root: Path, psgipa_root: Path, frozen_psgipa: Path,
                hmc_out: Path, psg_out: Path) -> dict:
    pairs=hmc_pairs(hmc_root)
    ipa=[(psg,None) for psg,_ in _discover(psgipa_root)]
    print('T08_EXTRACTION_START=YES;TRAINING=NO;NO_T07_VOTES=YES',flush=True)
    h_keys={psg.stem for psg,_ in pairs}
    if hmc_out.is_file():
        with h5py.File(hmc_out,'r') as f:
            cached_keys=set(f['data'])
        # HMC recordings missing a required channel may be excluded as directed.
        allowed={k for k in h_keys if k not in cached_keys}
        if len(cached_keys)<20 or not cached_keys<=h_keys:
            raise ValueError('REUSED_HMC_CACHE_UNEXPECTED_RECORDS')
        h=_verify_h5_for_reuse(hmc_out,cached_keys)
        h['skipped_count']=len(allowed)
    else:
        h=_extract_h5(pairs,hmc_out)
    p_keys={psg.stem for psg,_ in ipa}
    if psg_out.is_file():
        p=_verify_h5_for_reuse(psg_out,p_keys,frozen_psgipa)
    else:
        p=_extract_h5(ipa,psg_out,ref_path=frozen_psgipa)
    return {'hmc':h,'psgipa':p}
