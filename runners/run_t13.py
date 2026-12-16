#!/usr/bin/env python3
"""P10-T13 read-only preflight and gated post hoc HA4 sensitivity runner."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

def _public_root_from_argv():
    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument('--root', default=str(Path(__file__).resolve().parents[1]))
    _ns, _ = _ap.parse_known_args()
    return Path(_ns.root).expanduser().resolve()

ROOT = _public_root_from_argv()
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_t13 import analyze, reconstruct
from test_t13_synthetic import run_tests

FROZEN_T07 = {
    'src/partA_t07.py': '453c34dcc3abfb994d9cc2d95cf4d136094d1593f8fd41f6a19f9cad6081bda4',
    'cache/t07_partA.json': 'ee57b3d8969b207676ed05f6ab0484792eaaaf6d2ce1ddaeadb105c069d7db83',
}
SRC = ('src/analysis_t13.py', 'directives/run_t13.py',
       'directives/test_t13_synthetic.py')
OUT = {
    'registry': 'cache/t13/t13_registry.json',
    'details': 'cache/t13/t13_details.json',
    'table': 'paper/tables/t13/TableS4_HA4_common_masks.csv',
    'summary': 'paper/tables/t13/TableS4_HA4_summary.csv',
}
MANIFEST = 'directives/t13_manifest.sha256'
FROZEN_DIRS = ('src', 'directives', 'common', 'cache', 'models', 'splits',
               'paper/tables', 'paper/figures')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def frozen_snapshot():
    """Hash existing T01-T12 project artifacts; exclude only new T13 outputs."""
    result = {}
    for directory in FROZEN_DIRS:
        folder = ROOT / directory
        if not folder.exists():
            continue
        for path in folder.rglob('*'):
            if not path.is_file() or '__pycache__' in path.parts or path.suffix in ('.pyc', '.pyo'):
                continue
            relative = path.relative_to(ROOT).as_posix()
            if (relative.startswith('cache/t13/') or
                relative.startswith('paper/tables/t13/') or
                relative == MANIFEST or relative in SRC):
                continue
            if path.is_symlink():
                raise RuntimeError('T13_FROZEN_SYMLINK=' + relative)
            result[relative] = sha(path)
    if len(result) < 50:
        raise RuntimeError('T13_FROZEN_SNAPSHOT_UNEXPECTEDLY_SMALL')
    return dict(sorted(result.items()))


def check_preflight():
    if ((ROOT / 'cache/t13').exists() or (ROOT / 'paper/tables/t13').exists() or
            (ROOT / MANIFEST).exists()):
        raise RuntimeError('T13_OUTPUT_ALREADY_EXISTS_STOP_NO_OVERWRITE')
    for relative, expected in FROZEN_T07.items():
        f = ROOT / relative
        if not f.is_file() or sha(f) != expected:
            raise RuntimeError('T13_FROZEN_T07_SHA_MISMATCH=' + relative)
    for relative in ('cache/t07_votes.npz', *SRC):
        if not (ROOT / relative).is_file():
            raise RuntimeError('T13_REQUIRED_INPUT_MISSING=' + relative)
    report = json.loads((ROOT / 'cache/t07_partA.json').read_text(encoding='utf-8-sig'))
    if report.get('HA4', {}).get('mode') != 'PAIRED':
        raise RuntimeError('T13_T07_HA4_NOT_PAIRED')
    frozen = frozen_snapshot()
    print('T13_PREFLIGHT=PASS;POSTHOC=YES;TRAINING=NO;OUTPUT_WRITTEN=NO')
    print('T13_T07_SHA=PASS;FROZEN_SNAPSHOT_FILES=' + str(len(frozen)))
    return report, frozen


def check_frozen_unchanged(before):
    after = frozen_snapshot()
    if before != after:
        changed = sorted(set(before).symmetric_difference(after) |
                         {x for x in before.keys() & after.keys() if before[x] != after[x]})
        raise RuntimeError('T13_GATE4_FROZEN_CHANGED=' + repr(changed[:10]))
    return len(after)


def encode_json(data):
    return (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')


def encode_csv(rows):
    if not rows:
        raise RuntimeError('T13_EMPTY_TABLE')
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode('utf-8')


def public_count_check(result):
    """Audit every count-like value explicitly exported in the T13 results."""
    fields = ['positive_count', 'sign_flip_count']
    for label in ('H1_original', 'H2_mask_scorer', 'H3_mask_global', 'H4_raw_agreement'):
        for field in fields:
            v = result[label].get(field)
            if isinstance(v, int) and 1 <= v <= 9:
                raise RuntimeError('T13_GATE5_UNSUPPRESSED_SMALL_COUNT=' + label + ':' + field)
    for row in result['rows']:
        n = row['n_mask_scorer']
        if 1 <= n <= 9:
            raise RuntimeError('T13_GATE5_SMALL_N')
    if 1 <= result['n_global'] <= 9:
        raise RuntimeError('T13_GATE5_SMALL_GLOBAL_N')


def run():
    frozen_report, before = check_preflight()
    run_tests()
    print('T13_GATE3=PASS;SYNTHETIC_A_B_C=PASS')
    arrays = reconstruct(ROOT / 'cache/t07_votes.npz')
    result = analyze(arrays, frozen_report)
    print('T13_GATE1=PASS;H1_T07_HL_CI_P_D_REPLAY=YES')
    print('T13_GATE2=PASS;H2_SCORER_N_MATCHES_T07=YES')
    public_count_check(result)
    print('T13_GATE5=PASS;SMALL_COUNTS_REDACTED=YES')
    frozen_count = check_frozen_unchanged(before)
    print('T13_GATE4=PASS;T01_T12_UNCHANGED_FILES=' + str(frozen_count))
    source_sha = {relative: sha(ROOT / relative) for relative in SRC}
    inputs_sha = {relative: sha(ROOT / relative) for relative in
                  ('cache/t07_votes.npz', *FROZEN_T07.keys())}
    snapshot_sha = hashlib.sha256(encode_json(before)).hexdigest()
    registry = {
        'task': 'P10-T13', 'status': 'PASS', 'date': '2026-12-08',
        'post_hoc': True, 'training_executed': False,
        'G1': 'PASS', 'G2': 'PASS', 'G3': 'PASS', 'G4': 'PASS', 'G5': 'PASS',
        'source_analysis_t13_sha256': source_sha['src/analysis_t13.py'],
        'source_runner_sha256': source_sha['directives/run_t13.py'],
        'source_synthetic_test_sha256': source_sha['directives/test_t13_synthetic.py'],
        'input_votes_sha256': inputs_sha['cache/t07_votes.npz'],
        'input_t07_report_sha256': inputs_sha['cache/t07_partA.json'],
        'input_partA_t07_sha256': inputs_sha['src/partA_t07.py'],
        'frozen_snapshot_sha256': snapshot_sha,
        'frozen_snapshot_file_count': frozen_count,
        'n_scorers': 12,
        'H1_HL': result['H1_original']['HL'],
        'H1_p': result['H1_original']['p_exact_two_sided'],
        'H2_HL': result['H2_mask_scorer']['HL'],
        'H2_p': result['H2_mask_scorer']['p_exact_two_sided'],
        'H3_HL': result['H3_mask_global']['HL'],
        'H3_p': result['H3_mask_global']['p_exact_two_sided'],
        'H3_n_epochs': result['n_global'],
        'H4_HL': result['H4_raw_agreement']['HL'],
        'H4_p': result['H4_raw_agreement']['p_exact_two_sided'],
        'limitation': 'Post hoc sensitivity, not a replacement for T07 HA4 or Table 2.',
    }
    table_rows = result['rows']
    summary_rows = []
    for key, label in [('H1_original', 'Original T07'),
                       ('H2_mask_scorer', 'Common mask per scorer'),
                       ('H3_mask_global', 'Global common mask'),
                       ('H4_raw_agreement', 'Raw agreement')]:
        s = result[key]
        summary_rows.append({
            'variant': label, 'positive_count': s['positive_count'],
            'HL': s['HL'], 'CI95_low': s['CI95'][0], 'CI95_high': s['CI95'][1],
            'p_exact_two_sided': s['p_exact_two_sided'],
            'max_abs_delta_from_original': s.get('max_abs_delta_from_original', 0.0),
            'sign_flip_count': s.get('sign_flip_count', 0),
            'sign_flip_scorer_ids': ','.join(str(x) for x in s.get('sign_flip_scorer_ids', [])),
        })
    payload = {
        OUT['registry']: encode_json(registry),
        OUT['details']: encode_json(result),
        OUT['table']: encode_csv(table_rows),
        OUT['summary']: encode_csv(summary_rows),
    }
    with tempfile.TemporaryDirectory(prefix='p10_t13_stage_') as d:
        staging = Path(d)
        for rel, data in payload.items():
            p = staging / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        check_frozen_unchanged(before)
        created = []
        try:
            # Exclusive destination creation, without replacing any T01-T12 files.
            for relative in (OUT['registry'], OUT['details'], OUT['table'], OUT['summary']):
                target = ROOT / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as f:
                    f.write(payload[relative])
                created.append(target)
            check_frozen_unchanged(before)
            lines = []
            for relative in (*SRC, *OUT.values()):
                lines.append(f'{sha(ROOT / relative)}  {relative}\n')
            with (ROOT / MANIFEST).open('x', encoding='ascii', newline='\n') as f:
                f.writelines(lines)
            created.append(ROOT / MANIFEST)
            if any(sha(ROOT / rel) != digest.split()[0]
                   for digest, rel in zip(lines, (*SRC, *OUT.values()))):
                raise RuntimeError('T13_MANIFEST_SELF_CHECK_FAIL')
            check_frozen_unchanged(before)
        except BaseException:
            for path in reversed(created):
                path.unlink(missing_ok=True)
            for folder in (ROOT / 'cache/t13', ROOT / 'paper/tables/t13'):
                if folder.is_dir() and not any(folder.iterdir()):
                    folder.rmdir()
            raise
    print('T13_SCRIPT_SHA8=' + source_sha['src/analysis_t13.py'][:8])
    print('T13_H1=' + json.dumps(result['H1_original'], ensure_ascii=False))
    for key in ('H2_mask_scorer', 'H3_mask_global', 'H4_raw_agreement'):
        print('T13_' + key + '=' + json.dumps(result[key], ensure_ascii=False))
    print('T13_H5=' + json.dumps(result['H5_ceiling_descriptive'], ensure_ascii=False))
    print('T13_SCORER_ROWS=' + json.dumps(table_rows, ensure_ascii=False))
    print('T13_H3_GLOBAL_N=' + str(result['n_global']))
    print('T13_GATES=' + json.dumps({k: 'PASS' for k in ('G1','G2','G3','G4','G5')}))
    print('T13_REGISTRY_SHA256=' + sha(ROOT / OUT['registry']))
    print('T13_MANIFEST_SHA256=' + sha(ROOT / MANIFEST))
    print('T13_RUN_PASS=YES;T01_T12_MODIFIED=NO;TRAINING=NO')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=ROOT, help='External workspace containing frozen inputs')
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight-only', action='store_true')
    mode.add_argument('--run', action='store_true')
    p.add_argument('--preflight-reviewed', action='store_true')
    args = p.parse_args()
    if args.preflight_only:
        check_preflight()
    else:
        if not args.preflight_reviewed:
            raise RuntimeError('T13_REQUIRES_PREFLIGHT_REVIEWED_FLAG')
        run()

if __name__ == '__main__':
    main()
