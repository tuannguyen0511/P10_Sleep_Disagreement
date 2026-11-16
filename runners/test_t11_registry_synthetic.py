"""Isolated schema/guard tests; does not read or change real research data."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys
import tempfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'directives'))
from registry_t11 import (validate_reports, validate_e2_partition, near, summary_csv,
                          summary_rows, verify_hashes, create_registry, registry_markdown,
                          EXPECTED, require)
from run_t11_registry import first_null_replay, manifest_text


def synthetic_reports():
    base={'status':'PASS','n_psg':5,'n_epochs':5111,'S7':494,'S10':146,
          'majority_ties':120,'class_order':['W','N1','N2','N3','REM'],
          'delta_f_S7':.209,'delta_g_S7':-.193,
          'pairwise_kappa_manual':.765,'pairwise_kappa_semi':.815}
    def partition():
        row={'acceptance':.6,'retention':.3,'third_label':.1}
        return {'scorers':[{'scorer':j+1,**row} for j in range(12)],
                'pooled':dict(row)}
    q={'null_mean':0.0,'q025':-.1,'q975':.1,'q999':.12,'n_valid':2000,
       'p_one_sided_addone':.001}
    e1={'R':2000,'seed':42,'S7star_mean_n':400.0,
        **{k:dict(q) for k in ('S7_delta_f','S7_delta_g','S10_delta_f','S10_delta_g')}}
    effect={'df':{'pooled':.209},'dg':{'pooled':-.193},'do':{'pooled':-.016,
          'bootstrap_block10':{'ci95':[-.04,.01]}}}
    e2={k:partition() for k in ('all_manual_disagree','S7',
            'unanimous_other11_same_as_manual','remaining_after_unanimous_other11')}
    e2['all_epochs_semi_auto_match']={'scorers':[{}]*12,'pooled':.5}
    a={'phase':'A_POSTHOC_PARTIAL','G1':base,'E4':{'n_S7':494,
       'max_conservation_abs_error':0.,'effects':effect},
       'E1':{'empirical':dict(e1),'dirichlet_sensitivity':dict(e1)},
       'E2':e2,'E13':{'status':'DIRECTOR_E13_IMPLEMENTED',
              'U_n':100,'non_U_n':5011,'non_U_pairwise_manual':.7,
              'non_U_pairwise_semi':.8,'non_U_fleiss_manual':.7,'non_U_fleiss_semi':.8},
       'E8_M2':{'n_S7':494},'E9':{'n_S7':494},'E12':{'n_S7':494},
       'Holm_sensitivity':{'family':['HA2','HA3','HA4','HB3'],'addone_Holm':[.0006,.0006,.0024,1e-8]}}
    b={'phase':'B1_POSTHOC_PARTIAL','G1':dict(base),
       'G5':'G5_INTERNAL_CONSISTENCY_PASS',
       'E6':{'epochs_vs_T07_verified':True,'per_psg':{f'PSG_{j}':{} for j in range(1,6)},
              'pooled':{'TST_min':{'mean_D':-5.,'wilcoxon_p_descriptive':.01}}},
       'E10':{'status':'FROZEN_REPLAY_PASS',
              'per_omitted_psg':[{} for _ in range(5)],
              'summary':{'HA1':{'full_estimate':-.08,'jackknife_min':-.1,
                               'jackknife_max':-.07,'sign_reversal_vs_full':False}}},
       'E11':{'status':'FROZEN_HA4_REPLAY_PASS','B':10000,
              'block':10,'scorers':[{} for _ in range(12)]}}
    def e3(rho):
        return {'n_analytic_epochs':5111,'per_psg_kappa':[{}]*5,'kappa_LOO_per_scorer':[.76]*12,
          'class_f1':{k:.7 for k in ('W','N1','N2','N3','REM')},
          'mean_kappa_LOO_12':.777,'competence_gate':'human-level',
          'kappa_vs_manual_majority':.784,
          'PSG_1_kappa':{'kappa_vs_manual_majority':.8,'mean_kappa_LOO_12':.798},
          'S4':{'pooled':{'rho_pooled':rho}},'HB3':{'pooled':{'rho_pooled':.2}},
          'HB1':{'delta_auroc':.04},'HB4':{'estimate':.36}}
    e7={m:{t:{'pooled':{'rho_pooled':.1}} for t in ('Hman_positive','deltaH_over_Hman')}
        for m in ('M1','M2','M3')}
    d={'phase':'B2_DUAL_MONTAGE_POSTHOC','G1':dict(base),
       'G6':'YASA_BOTH_MODES_5111_EPOCHS_PROBABILITY_PASS',
       'director_approval':'APPROVED_WITH_MODIFICATION',
       'primary_variant':'main','sensitivity_variant':'F4',
       'metadata_argument':None,'age_provided':False,'sex_provided':False,
       'inference_only':True,'YASA_training_subject_overlap':'UNVERIFIED',
       'channel_metadata':[{}]*5,
       'E3b_main':e3(.01),'E3b_F4':e3(-.002),
       'E7_main':e7,'E7_F4':e7,
       'E8_main':{'n_S7':494},'E8_F4':{'n_S7':494},
       'S4_montage_comparison':{'status':'OPPOSITE_SIGN',
          'primary_selected_in_advance':'main','S4_main_rho':.01,'S4_F4_rho':-.002},
       'preflight_channel_audit':[
           {'main':{'channels':{'eeg_montage':'Cz-M1' if i==1 else 'C4-M1'}},
            'F4':{'channels':{'eeg_montage':'F4-M1'}}} for i in range(1,6)]}
    a['E5'] = {'strata':{}}
    return a,b,d


def must_reject(fn,token):
    try: fn()
    except RuntimeError as exc:
        assert token in str(exc),str(exc)
    else: raise AssertionError('SHOULD_REJECT_'+token)


def main():
    a,b,d=synthetic_reports()
    _,flags=validate_reports(a,b,d)
    assert flags['G1']=='PASS' and flags['G2']=='PASS'
    print('T11_REGISTRY_TEST_G1_TO_G6_SCHEMA=PASS')
    a_bad=copy.deepcopy(a)
    a_bad['E4']['effects']['do']['pooled']=.01
    must_reject(lambda: validate_reports(a_bad,b,d),'G2_POOLED_SUM')
    a_bad=copy.deepcopy(a)
    a_bad['E2']['S7']['scorers'][0]['acceptance']=.7
    must_reject(lambda: validate_reports(a_bad,b,d),'G4_SCORER_PARTITION')
    d_bad=copy.deepcopy(d)
    d_bad['E3b_F4']['competence_gate']='below'
    must_reject(lambda: validate_reports(a,b,d_bad),'G6_COMPETENCE_GATE')
    print('T11_REGISTRY_TEST_G2_G4_G6_FAIL_CLOSED=PASS')
    n=np.array([10,12],dtype=int)
    c=np.array([[5,4,1,0,0],[0,0,7,5,0]],dtype=float)
    dummy={'cm':c,'nm':n}
    r=first_null_replay(dummy)
    assert r['status']=='PASS_FIRST_REPLICATE_METHOD_REPLAY'
    print('T11_REGISTRY_TEST_G3_SEED42_REPLAY=PASS')
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        (root/'one.bin').write_bytes(b'original')
        from registry_t11 import sha256
        inventory=root/'inventory.json'
        # A deliberately invalid inventory must stop before publishing any outputs.
        inventory.write_text(json.dumps({'task':'P10_T11_SOURCE_HANDOFF',
            'included_files':[{'path':'one.bin','sha256':sha256(root/'one.bin')}]}))
        must_reject(lambda:verify_hashes(root,inventory),'INVENTORY_NOT_57')
        csv_output=summary_csv(summary_rows(a,b,d))
        assert b'PSG1' in csv_output and b'S4' in csv_output
        fake_source={rel: 'a'*64 for rel in ('cache/t11/t11_phaseA.json',
                         'cache/t11/t11_phaseB1.json','cache/t11/t11_phaseB2_dual.json')}
        reg=create_registry(a,b,d,a['G1'],flags,fake_source,{'n_epochs':5111},{})
        assert len(reg['entries']) == 20 and reg['registry_status'].startswith('TECHNICAL')
        report=registry_markdown(reg,a,b,d)
        assert b'OPPOSITE_SIGN' in report and b'UNVERIFIED' in report
        data={'cache/t11/t11_registry.json':json.dumps(reg).encode(),
              'paper/tables/t11/TableT11_ReviewSummary.csv':csv_output}
        manifest=manifest_text(fake_source,data,{})
        assert b'cache/t11/t11_registry.json' in manifest
        print('T11_REGISTRY_TEST_REGISTRY_MD_CSV_MANIFEST=PASS')
    print('T11_REGISTRY_SYNTHETIC_PASS=YES;REAL_DATA_USED=NO;NO_INFERENCE=YES')

if __name__=='__main__':main()
