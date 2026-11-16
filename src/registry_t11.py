"""P10-T11 final technical registry; no refitting, inference, or frozen writes.

Director v0.4, 2026-11-16. Source is frozen Phase A HF1, B1 and B2D
reports, original inventory, and the aligned YASA probability NPZ. This module
only validates and summarizes; it does not compute new scientific estimates.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

SEED = 42
STAGES = ('W', 'N1', 'N2', 'N3', 'REM')
EXPECTED = {
    'cache/t11/t11_phaseA.json': '649cd7d5945b4ddfe0e55dc500e8ac06dee809dc215709d2583bcddce42fbab6',
    'paper/tables/t11/t11_E4_matrix.csv': 'de7e3733ce0c1af59a74d126eb3fed48b6d764401b420848cadfabc2dcc2cf30',
    'paper/tables/t11/t11_E2_scorers.csv': 'ada667c67f817ec988fa8e3f403bdcab85dbce965d960f2bb5386594dd0bd314',
    'paper/tables/t11/t11_E9_pairs.csv': 'f65a39515633146d9e6fc751bec0c8c598179e3176078cdb22fc07acf5c0382d',
    'cache/t11/t11_phaseB1.json': 'eb600c728903a7b66e43c10d72c79a64198d8bf77469771dbd3f7e4012eeab1b',
    'paper/tables/t11/TableE6_hypnogram.csv': '2a9855da36475c5f39cae7d72f7486b78193f50ad22cc07e348746d679e5e71c',
    'paper/tables/t11/TableE10_jackknife.csv': '1980eb6ce8a7412f4df8011c1e826250b3d56ec479efb9263dc3258b9a35074b',
    'paper/tables/t11/FigE11_data.csv': 'def967c43e2de59797ebe7b263fffa194ed276753c4e97074eff1bd961b76303',
    'cache/t11/t11_phaseB2_dual.json': '9d9fd9322f80c6474401b71a65328a70dcb0fa7d628d8e0ffbff9b122a83496a',
    'cache/t11/t11_yasa_m3_dual.npz': 'c0eb4279c0c80b5615c0ece54bfdfe65744acfcaf7e01f5afabe39ceec79a7e9',
}
# Augments the 57-source inventory with frozen NPZ, registry, and code hashes
# explicitly protected by the preceding B2D runner. This is a documented scope;
# it does not claim a historical SHA baseline for *every* file in T01--T10.
T11_RELEASE_MANIFESTS = {
    'directives/t11_hf1_manifest.sha256': 'f78bd6eaf576898be576362139f2b3c3f57f6213080a4e3d48a0be1adf392d09',
    'directives/t11_b1_manifest.sha256': 'a61cb74399b887a037949e3eb49ad754b74a6ce803bb18ffd66465108f8c2bef',
    'directives/t11_b2_manifest.sha256': 'c90fb3a17bc727f8b440574f51e975df9f3849e6a830199d9579ea1a99fca8a4',
    'directives/t11_b2_dual_manifest.sha256': 'eda38cde2a4cd0b1fff1542babcaa3e4fdb5136b246c131bf0780e3d361b933b',
}
OTHER_FROZEN = {
    'cache/t07_votes.npz': 'f66610b12ce0ef4613baccbac1c4161918b4de5f65910be3675b65fd694d0be4',
    'cache/t08_pred_psgipa.npz': 'f82ed8e020b3fa8a3c590e39403e31ef664bdf80522c424d9d186d573b79dc69',
    'cache/t09_hb1_oof.npz': 'e50aa051ef98f01a8921dfdde403aeed6cde03c8575b806f1682161d8ed2bc94',
    'cache/t10_registry.json': '684f7f6836d648d9337b3fd483fa8ead62e4aaf9fade1f914bfeb7e9adf213a3',
    'cache/t10_registry.md': '3478b593e15f06afa4f70f56e5aa1deb816e036264569e8fbd6547ac302a2697',
    'cache/t06_pred_psgipa.npz': '0adc93ac426f865150b178d042c72f905b4e92793c63c916fdff87a94f16ef51',
    'cache/t08_val_logits.npz': '2f64dbfc3bc018e49dc642241119582b79f0df747155f9f1ed299d0c427e6648',
    'src/audit_t06.py': 'fab9eea545db831d32bd320cf7e2963e14f345ab15eef0a13e3810848b38a3cf',
    'src/partA_t07.py': '453c34dcc3abfb994d9cc2d95cf4d136094d1593f8fd41f6a19f9cad6081bda4',
    'src/partB_t09.py': '15d8f91a1d09ae2071f96466e238a2ed286d9e9f1709a643d1f35c4f7a833a6a',
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def require(condition: bool, message: str) -> None:
    if not bool(condition):
        raise RuntimeError('T11_REGISTRY_' + message)


def near(x: Any, y: Any, tol: float = 1e-9) -> bool:
    return x is not None and y is not None and math.isfinite(float(x)) and math.isfinite(float(y)) and abs(float(x)-float(y)) <= tol


def verify_hashes(root: Path, inventory_path: Path) -> dict[str, str]:
    manifest = json.loads(inventory_path.read_text(encoding='utf-8'))
    require(manifest.get('task') == 'P10_T11_SOURCE_HANDOFF', 'INVENTORY_WRONG_PROJECT')
    items = manifest['included_files']
    require(len(items) == 57, 'INVENTORY_NOT_57')
    expected = {x['path']:x['sha256'] for x in items}
    require(len(expected) == 57, 'INVENTORY_DUPLICATES')
    for rel, h in OTHER_FROZEN.items():
        if rel in expected:
            require(expected[rel] == h, 'FROZEN_EXPECTED_HASH_CONFLICT=' + rel)
        else:
            expected[rel] = h
    for manifest_rel in T11_RELEASE_MANIFESTS:
        manifest_file = root / manifest_rel
        require(manifest_file.is_file(), 'T11_RELEASE_MANIFEST_MISSING=' + manifest_rel)
        require(sha256(manifest_file)==T11_RELEASE_MANIFESTS[manifest_rel],
                'T11_RELEASE_MANIFEST_HASH_CHANGED=' + manifest_rel)
        for raw in manifest_file.read_text(encoding='utf-8').splitlines():
            if not raw.strip():
                continue
            parts = raw.strip().split(maxsplit=1)
            require(len(parts) == 2 and len(parts[0]) == 64,
                    'T11_RELEASE_MANIFEST_BAD_ROW=' + manifest_rel)
            rel = parts[1].removeprefix('*').strip().replace('\\','/')
            require(rel.startswith(('src/','directives/')) and '../' not in rel,
                    'T11_RELEASE_MANIFEST_UNSAFE_PATH=' + rel)
            require(rel not in expected or expected[rel] == parts[0],
                    'T11_RELEASE_MANIFEST_HASH_CONFLICT=' + rel)
            expected[rel] = parts[0]
        expected[manifest_rel] = T11_RELEASE_MANIFESTS[manifest_rel]
    for rel, h in EXPECTED.items():
        require(rel not in expected, 'T11_OUTPUT_COLLIDES_WITH_FROZEN=' + rel)
        expected[rel] = h
    for rel, h in sorted(expected.items()):
        path = root / rel
        require(path.is_file(), 'INPUT_FILE_MISSING=' + rel)
        require(sha256(path) == h, 'INPUT_SHA_CHANGED=' + rel)
    return expected


def _json(path: Path) -> dict:
    obj = json.loads(path.read_text(encoding='utf-8'))
    require(isinstance(obj, dict), 'REPORT_NOT_OBJECT=' + path.name)
    return obj


def verify_baselines(a: dict, b: dict, d: dict) -> dict:
    base = [v['G1'] for v in (a,b,d)]
    require(all(v == base[0] for v in base[1:]), 'G1_BETWEEN_PHASES_MISMATCH')
    v = base[0]
    require(v['status'] == 'PASS' and v['n_psg'] == 5 and v['n_epochs'] == 5111,
            'G1_SIZE_MISMATCH')
    require(v['S7'] == 494 and v['S10'] == 146 and v['majority_ties'] == 120,
            'G1_SUBGROUP_MISMATCH')
    require(v['class_order'] == list(STAGES), 'G1_CLASS_ORDER')
    for key, target in [('delta_f_S7', .209), ('delta_g_S7', -.193),
                        ('pairwise_kappa_manual', .765), ('pairwise_kappa_semi', .815)]:
        require(abs(v[key]-target) <= .001, 'G1_METRIC_MISMATCH=' + key)
    return v


def validate_e2_partition(e2: dict) -> int:
    checks = 0
    # A conditional partition is defined only for nonempty scorer subsets.
    for label in ('all_manual_disagree', 'S7',
                  'unanimous_other11_same_as_manual',
                  'remaining_after_unanimous_other11'):
        val = e2[label]
        require(len(val['scorers']) == 12, 'G4_SCORER_COUNT=' + label)
        for row in val['scorers']:
            triples = [row[k] for k in ('acceptance','retention','third_label')]
            if any(x is None for x in triples):
                require(all(x is None for x in triples), 'G4_PARTIAL_UNDEFINED=' + label)
            else:
                require(near(sum(triples), 1, 1e-12), 'G4_SCORER_PARTITION=' + label)
                checks += 1
        pooled = val.get('pooled')
        if isinstance(pooled, dict):
            vals = [pooled.get(x) for x in ('acceptance','retention','third_label')]
            if all(z is not None for z in vals):
                require(near(sum(vals), 1, 1e-12), 'G4_POOLED_PARTITION=' + label)
    overall = e2['all_epochs_semi_auto_match']
    require(len(overall['scorers']) == 12, 'G4_ALL_EPOCHS_SCORER_COUNT')
    require(0 <= overall['pooled'] <= 1, 'G4_ALL_EPOCHS_PROB')
    return checks


def validate_reports(a: dict, b: dict, d: dict) -> tuple[dict, dict]:
    require(a['phase'] == 'A_POSTHOC_PARTIAL', 'A_WRONG_PHASE')
    require(b['phase'] == 'B1_POSTHOC_PARTIAL', 'B1_WRONG_PHASE')
    require(d['phase'] == 'B2_DUAL_MONTAGE_POSTHOC', 'B2_WRONG_PHASE')
    g1 = verify_baselines(a,b,d)
    e4 = a['E4']
    require(e4['n_S7'] == 494, 'G2_S7')
    require(float(e4['max_conservation_abs_error']) < 1e-9, 'G2_CONSERVATION')
    for name, target in [('df',g1['delta_f_S7']), ('dg',g1['delta_g_S7'])]:
        require(near(e4['effects'][name]['pooled'], target), 'G2_EFFECT=' + name)
    require(near(sum(e4['effects'][x]['pooled'] for x in ('df','dg','do')),0,1e-9),
            'G2_POOLED_SUM')
    for variant in ('empirical', 'dirichlet_sensitivity'):
        e1 = a['E1'][variant]
        require(e1['R'] == 2000 and e1['seed'] == SEED, 'G3_E1_R_OR_SEED=' + variant)
        for key in ('S7_delta_f','S7_delta_g','S10_delta_f','S10_delta_g'):
            q = e1[key]
            require(all(k in q for k in ('null_mean','q025','q975','q999','n_valid')),
                    'G3_NULL_QUANTILES=' + key)
        require(math.isfinite(e1['S7star_mean_n']), 'G3_S7STAR_NONFINITE')
    partition_checks = validate_e2_partition(a['E2'])
    require(a['E13']['status']=='DIRECTOR_E13_IMPLEMENTED', 'E13_NOT_IMPLEMENTED')
    require(a['E8_M2']['n_S7']==494 and a['E9']['n_S7']==494 and
            a['E12']['n_S7']==494, 'A_S7_CROSSCHECK')
    require(b['G5']=='G5_INTERNAL_CONSISTENCY_PASS' and
            b['E6']['epochs_vs_T07_verified'] is True, 'G5_E6_CONSERVATION')
    require(len(b['E6']['per_psg'])==5, 'E6_PSG_COUNT')
    require(b['E10']['status']=='FROZEN_REPLAY_PASS' and
            len(b['E10']['per_omitted_psg'])==5, 'E10_NOT_FIVE_LOPO')
    require(b['E11']['status']=='FROZEN_HA4_REPLAY_PASS' and
            b['E11']['B']==10000 and b['E11']['block']==10 and
            len(b['E11']['scorers'])==12, 'E11_CONFIG_OR_SCORERS')
    require(d['G6']=='YASA_BOTH_MODES_5111_EPOCHS_PROBABILITY_PASS', 'G6_FLAG')
    require(d['director_approval']=='APPROVED_WITH_MODIFICATION' and
            d['primary_variant']=='main' and d['sensitivity_variant']=='F4',
            'G6_DIRECTOR_AMENDMENT')
    require(d['metadata_argument'] is None and d['age_provided'] is False and
            d['sex_provided'] is False and d['inference_only'] is True,
            'G6_YASA_METADATA_OR_TRAINING')
    require(d.get('YASA_training_subject_overlap') == 'UNVERIFIED',
            'G6_TRAINING_OVERLAP_UNVERIFIED_MUST_BE_REPORTED')
    require(len(d['channel_metadata']) == 5, 'G6_CHANNEL_METADATA_COUNT')
    for mode in ('main','F4'):
        e3 = d['E3b_'+mode]
        require(e3['n_analytic_epochs']==5111 and len(e3['per_psg_kappa'])==5 and
                len(e3['kappa_LOO_per_scorer'])==12, 'G6_E3B_SHAPE='+mode)
        require(set(e3['class_f1'])==set(STAGES), 'G6_F1_CLASSES='+mode)
        comp = ('below' if e3['mean_kappa_LOO_12'] < .727 else
                'above' if e3['mean_kappa_LOO_12'] > .877 else 'human-level')
        require(e3['competence_gate']==comp, 'G6_COMPETENCE_GATE='+mode)
        require(set(d['E7_'+mode]) == {'M1','M2','M3'}, 'E7_MODEL_SET='+mode)
        require(d['E8_'+mode]['n_S7'] == 494, 'E8_S7='+mode)
    s4 = d['S4_montage_comparison']
    x = d['E3b_main']['S4']['pooled']['rho_pooled']
    y = d['E3b_F4']['S4']['pooled']['rho_pooled']
    status = ('ZERO_EFFECT_SIGN_UNDETERMINED' if x==0 or y==0 else
              'SAME_SIGN' if x*y>0 else 'OPPOSITE_SIGN')
    require(s4['status']==status and s4['primary_selected_in_advance']=='main',
            'S4_MONTAGE_SIGN')
    require(near(s4['S4_main_rho'],x) and near(s4['S4_F4_rho'],y), 'S4_MONTAGE_VALUES')
    for i,row in enumerate(d['preflight_channel_audit'],1):
        expected_eeg = 'Cz-M1' if i==1 else 'C4-M1'
        require(row['main']['channels']['eeg_montage']==expected_eeg and
                row['F4']['channels']['eeg_montage']=='F4-M1',
                'G6_EEG_MONTAGE_PSG_'+str(i))
    flags = {'G1':'PASS','G2':'PASS','G3':'PASS_REPORT_SEED_R;FIRST_REPLICATE_NEEDS_METHOD_REPLAY',
             'G4':'PASS','G5':'PASS','G6':'PASS_STRUCTURE;PRETRAINING_OVERLAP_UNVERIFIED',
             'G7':'PENDING_SHA_CROSSCHECK',
             'E10':'PASS','E11':'PASS','E7':'PRESENT_BOTH_MONTAGES',
             'E2_scorer_partitions_checked':partition_checks}
    return g1, flags


def verify_probabilities(root: Path) -> dict:
    with np.load(root/'cache/t11/t11_yasa_m3_dual.npz', allow_pickle=False) as z, \
         np.load(root/'cache/t07_votes.npz', allow_pickle=False) as v:
        require(set(z.files)=={'probs_main','probs_F4','psg_id','epoch_idx'},
                'G6_NPZ_FIELDS')
        require(np.array_equal(z['psg_id'],v['psg_id']) and
                np.array_equal(z['epoch_idx'],v['epoch_idx']), 'G6_EPOCH_ALIGNMENT')
        errors = {}
        for name in ('probs_main','probs_F4'):
            arr = z[name]
            require(arr.shape==(5111,5) and np.isfinite(arr).all() and
                    np.min(arr)>=0 and np.max(arr)<=1 and
                    np.max(np.abs(arr.sum(1)-1)) < 1e-5,
                    'G6_PROBABILITY_MATRIX='+name)
            errors[name] = float(np.max(np.abs(arr.sum(1)-1)))
    return {'n_epochs':5111,'n_psg':5, 'aligned_on_frozen_epoch_keys':True,
            'probability_normalization_max_error':errors}


def create_registry(a:dict,b:dict,d:dict,g1:dict,flags:dict,
                    sources:dict[str,str],prob_info:dict,script_hashes:dict) -> dict:
    source_by_phase = {
        'A': 'cache/t11/t11_phaseA.json',
        'B1': 'cache/t11/t11_phaseB1.json',
        'B2D': 'cache/t11/t11_phaseB2_dual.json'
    }
    values = {
        'T11.G1.baseline':(g1,'A'),
        'T11.E1':(a['E1'],'A'),
        'T11.E2':(a['E2'],'A'),
        'T11.E4':(a['E4'],'A'),
        'T11.E5':(a['E5'],'A'),
        'T11.E8.M2':(a['E8_M2'],'A'),
        'T11.E9':(a['E9'],'A'),
        'T11.E12':(a['E12'],'A'),
        'T11.E13':(a['E13'],'A'),
        'T11.Holm_sensitivity':(a['Holm_sensitivity'],'A'),
        'T11.E6':(b['E6'],'B1'),
        'T11.E10':(b['E10'],'B1'),
        'T11.E11':(b['E11'],'B1'),
        'T11.E3b.main':(d['E3b_main'],'B2D'),
        'T11.E3b.F4':(d['E3b_F4'],'B2D'),
        'T11.E7.main':(d['E7_main'],'B2D'),
        'T11.E7.F4':(d['E7_F4'],'B2D'),
        'T11.E8.M3.main':(d['E8_main'],'B2D'),
        'T11.E8.M3.F4':(d['E8_F4'],'B2D'),
        'T11.S4_montage_comparison':(d['S4_montage_comparison'],'B2D'),
    }
    entries = {
        key:{'value':v, 'source_file':source_by_phase[phase],
             'source_sha256':sources[source_by_phase[phase]]}
        for key,(v,phase) in values.items()
    }
    return {
        'task':'P10-T11',
        'analysis_classification':'POST_HOC_REVIEW',
        'scientific_decision':'DIRECTOR_PENDING',
        'registry_status':'TECHNICAL_SOURCE_VALIDATION_PASS_WITH_DECLARED_LIMITATIONS',
        'frozen_T01_T10_modified':'NOT_OBSERVED_IN_CHECKED_SHA_SCOPE',
        'bootstrap':{'seed':42,'B':10000,'block':10,'E1_null_R':2000},
        'channel_approval':'APPROVED_WITH_MODIFICATION_2026-11-16',
        'primary_model':'E3b-main',
        'sensitivity_model':'E3b-F4',
        'gates':flags,
        'source_inventory':{'frozen_reference_inventory_files':57,
                            'frozen_reference_additional_files':len(sources)-57-len(EXPECTED)-4*4,
                            'T11_RELEASE_MANIFESTS':4,
                            'hashed_source_and_output_files':len(sources),
                            'scope_note':'57 handoff files plus specified frozen NPZ and registry hashes; no exhaustive baseline for every T01–T10 file or raw EDF exists.'},
        'source_sha256':sources,
        'new_script_sha256':script_hashes,
        'npz_alignment_validation':prob_info,
        'limitations':[
            'YASA pretraining patient overlap with PSG-IPA is not independently verified.',
            'S4 sign differs between approved main and F4 montages; do not select by result.',
            'Five independent PSGs; epoch and scorer analyses are clustered.',
            'E7 PSG-by-quintile DL CI treats cells within a PSG as dependent; do not claim cluster-valid coverage.',
            'E6 clinical metrics use valid annotation-time denominator, not measured lights-off to lights-on time.',
            'E6 60 paired-scorer Wilcoxon p-values are descriptive, not independent observations.',
            'Analysis uses one model seed; all T11 analyses are post hoc.',
            'Full T01–T10 raw EDF/checkpoint SHA baseline not contained in handoff.'
        ],
        'entries':entries,
    }


def summary_rows(a:dict,b:dict,d:dict) -> list[tuple[str,str,str,str]]:
    rows = []
    def add(section,name,value,units=''):
        rows.append((section,name,str(value),units))
    e1=a['E1']
    for variant in ('empirical','dirichlet_sensitivity'):
        add('E1 '+variant,'S7star_mean_n',e1[variant]['S7star_mean_n'],'epochs')
        for contrast in ('S7_delta_f','S7_delta_g','S10_delta_f','S10_delta_g'):
            for metric in ('null_mean','q975','q999','p_one_sided_addone'):
                add('E1 '+variant,contrast+'.'+metric,e1[variant][contrast].get(metric),'')
    add('E4','delta_other_S7',a['E4']['effects']['do']['pooled'],'share')
    add('E4','delta_other_ci95',a['E4']['effects']['do']['bootstrap_block10']['ci95'],'share')
    for subgroup in ('all_manual_disagree','S7','unanimous_other11_same_as_manual',
                     'remaining_after_unanimous_other11'):
        entry=a['E2'][subgroup]
        for met in ('acceptance','retention','third_label'):
            add('E2 '+subgroup,met+'_pooled',entry['pooled'][met],'fraction')
    add('E2','semi_equals_auto_all_epochs',a['E2']['all_epochs_semi_auto_match']['pooled'],'fraction')
    for name in ('U_n','non_U_n','non_U_pairwise_manual','non_U_pairwise_semi',
                 'non_U_fleiss_manual','non_U_fleiss_semi'):
        add('E13',name,a['E13'][name])
    for metric,item in b['E6']['pooled'].items():
        add('E6',metric+'.mean_D',item['mean_D'])
        add('E6',metric+'.wilcoxon_p_descriptive',item['wilcoxon_p_descriptive'])
    for name,item in b['E10']['summary'].items():
        for field in ('full_estimate','jackknife_min','jackknife_max','sign_reversal_vs_full'):
            add('E10',name+'.'+field,item[field])
    for mode in ('main','F4'):
        e3=d['E3b_'+mode]
        for name,path in (
            ('kappa',e3['kappa_vs_manual_majority']),
            ('mean_kappa_LOO',e3['mean_kappa_LOO_12']),
            ('competence_gate',e3['competence_gate']),
            ('PSG1_kappa',e3['PSG_1_kappa']['kappa_vs_manual_majority']),
            ('PSG1_kappa_LOO',e3['PSG_1_kappa']['mean_kappa_LOO_12']),
            ('HB1_delta_AUROC',e3['HB1']['delta_auroc']),
            ('HB3_rho',e3['HB3']['pooled']['rho_pooled']),
            ('S4_rho',e3['S4']['pooled']['rho_pooled']),
            ('HB4_estimate',e3['HB4']['estimate']),
        ):
            add('E3b '+mode,name,path)
        for model in ('M1','M2','M3'):
            for sensitivity in ('Hman_positive','deltaH_over_Hman'):
                add('E7 '+mode,model+'.'+sensitivity+'.rho',
                    d['E7_'+mode][model][sensitivity]['pooled']['rho_pooled'])
    add('S4 montage','sign_status',d['S4_montage_comparison']['status'])
    for i,val in enumerate(a['Holm_sensitivity']['addone_Holm']):
        add('Holm add-one',a['Holm_sensitivity']['family'][i],val)
    return rows


def summary_csv(rows:list[tuple[str,str,str,str]]) -> bytes:
    stream=io.StringIO(newline='')
    writer=csv.writer(stream)
    writer.writerow(('section','metric','value','unit'))
    writer.writerows(rows)
    return stream.getvalue().encode('utf-8-sig')


def registry_markdown(registry:dict, a:dict,b:dict,d:dict) -> bytes:
    e1=a['E1']['empirical']
    txt=[
        '# P10-T11 Technical Registry and Director Handover', '',
        'Post hoc review analysis. Director v0.4 (2026-11-16). One seed; no YASA training.', '',
        '## Acceptance boundary', '',
        'All reported outputs validated by hashes and saved-report schema. '
        'YASA pretraining overlap remains UNVERIFIED. This does not assert scientific acceptance.', '',
        '| Gate | Status |', '|---|---|',
    ]
    for k,v in registry['gates'].items():
        if k.startswith('G'):
            txt.append(f'| {k} | {v} |')
    txt += ['', '## E3b two-montage comparison', '',
            '| Metric | E3b-main | E3b-F4 |','|---|---:|---:|']
    pairs=[('kappa_vs_manual_majority','κ vs majority'),('mean_kappa_LOO_12','Mean κ_LOO')]
    for name,label in pairs:
        txt.append(f'| {label} | {d["E3b_main"][name]:.9f} | {d["E3b_F4"][name]:.9f} |')
    txt.append('| S4 pooled rho | {:.9f} | {:.9f} |'.format(
        d['E3b_main']['S4']['pooled']['rho_pooled'],
        d['E3b_F4']['S4']['pooled']['rho_pooled']))
    txt.append('| PSG1 κ | {:.9f} | {:.9f} |'.format(
        d['E3b_main']['PSG_1_kappa']['kappa_vs_manual_majority'],
        d['E3b_F4']['PSG_1_kappa']['kappa_vs_manual_majority']))
    txt += ['', 'S4 sign status: **'+d['S4_montage_comparison']['status']+'**. '
            'E3b-main was selected before inference. Do not select by outcome.', '',
            '## E1 null-model check', '',
            '- Empirical S7* average size: '+str(e1['S7star_mean_n']),
            '- Empirical S7 Δf p_sim: '+str(e1['S7_delta_f']['p_one_sided_addone']), '',
            '## Source limitations', '']
    txt.extend('- '+s for s in registry['limitations'])
    txt += ['', 'Source registry keys: '+str(len(registry['entries'])),
            'Source hashes and complete aggregate results are in `cache/t11/t11_registry.json`.',
            'No raw EDF, scorer vote matrix or per-epoch model probabilities were copied.', '']
    return ('\n'.join(txt)).encode('utf-8')
