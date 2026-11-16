"""Read-only preflight and no-overwrite P10-T11 B1 E6/E10/E11 analysis."""
from __future__ import annotations
# Portable T11R release runner: --root is the local project workspace.
import sys as _t11r_sys
from pathlib import Path as _t11r_Path
if "--root" in _t11r_sys.argv:
    _t11r_i = _t11r_sys.argv.index("--root")
    if _t11r_i + 1 >= len(_t11r_sys.argv):
        raise SystemExit("--root requires a path")
    _T11R_ROOT = _t11r_Path(_t11r_sys.argv[_t11r_i + 1]).expanduser().resolve()
    del _t11r_sys.argv[_t11r_i:_t11r_i + 2]
else:
    _T11R_ROOT = _t11r_Path(__file__).resolve().parents[1]
if not _T11R_ROOT.is_dir():
    raise SystemExit("T11R_WORKSPACE_ROOT_NOT_FOUND")

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from analysis_t11_hf1 import (frozen_files, load_inputs, prepare, verify_baseline,
                               align_m2, sha256, redact_count)
from analysis_t11_b1 import (e6_clinical,e10_jackknife,e11_forest,METRICS,BOOT)
from partA_t07 import _file_inventory,_load_all

PHASEA_HASHES={
    'cache/t11/t11_phaseA.json':'649cd7d5945b4ddfe0e55dc500e8ac06dee809dc215709d2583bcddce42fbab6',
    'paper/tables/t11/t11_E4_matrix.csv':'de7e3733ce0c1af59a74d126eb3fed48b6d764401b420848cadfabc2dcc2cf30',
    'paper/tables/t11/t11_E2_scorers.csv':'ada667c67f817ec988fa8e3f403bdcab85dbce965d960f2bb5386594dd0bd314',
    'paper/tables/t11/t11_E9_pairs.csv':'f65a39515633146d9e6fc751bec0c8c598179e3176078cdb22fc07acf5c0382d',
}
OUTPUTS={
    'report':ROOT/'cache/t11/t11_phaseB1.json',
    'E6':ROOT/'paper/tables/t11/TableE6_hypnogram.csv',
    'E10':ROOT/'paper/tables/t11/TableE10_jackknife.csv',
    'E11':ROOT/'paper/tables/t11/FigE11_data.csv',
}


def check_phase_a() -> dict:
    d={}
    for rel,expected in PHASEA_HASHES.items():
        path=ROOT/rel
        if not path.is_file():
            raise FileNotFoundError('B1_PHASEA_MISSING='+rel)
        actual=sha256(path)
        if actual!=expected:
            raise RuntimeError('B1_PHASEA_SHA_CHANGED='+rel)
        d[rel]=actual
    with (ROOT/'cache/t11/t11_phaseA.json').open(encoding='utf8') as f:
        report=json.load(f)
    if report.get('G1',{}).get('status')!='PASS' or report.get('phase')!='A_POSTHOC_PARTIAL':
        raise RuntimeError('B1_PHASEA_ACCEPTANCE_UNVERIFIED')
    if not all(k in report for k in ('E1','E2','E4','E5','E8_M2','E9','E12','E13','Holm_sensitivity')):
        raise RuntimeError('B1_PHASEA_REQUIRED_RESULTS_MISSING')
    return d


def edf_root() -> Path:
    path=ROOT.parent/'data_raw'/'psg-ipa'/'1.0.0'/'Sleep_stages'
    if not path.is_dir():
        raise FileNotFoundError('B1_PSGIPA_DIR_MISSING='+str(path))
    return path


def _e6_public(e6:dict) -> dict:
    """Suppress small per-scorer invalid-label counts before JSON publication."""
    public=json.loads(json.dumps(e6))
    for rec in public["per_psg"].values():
        for one in rec["per_scorer"]:
            for session in ("manual", "semi"):
                value=one[session]["n_invalid_epochs"]
                one[session]["n_invalid_epochs"]=redact_count(value)
        for metric in rec["summary"].values():
            for key in ("n_scorers_manual", "n_scorers_semi", "n_paired"):
                metric[key]=redact_count(metric[key])
    return public

def _export_e6(path:Path,e6:dict):
    with path.open('x',newline='',encoding='utf-8-sig') as f:
        cols=['PSG','Metric','Manual_mean','Semi_mean','Auto','Manual_SD_12','Semi_SD_12',
              'Abs_manual_mean_minus_auto','Abs_semi_mean_minus_auto','Median_D','n_pairs',
              'Wilcoxon_p_pooled_descriptive','n_PSG_mean_closer_to_auto']
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
        for i,(name,info) in enumerate(sorted(e6['per_psg'].items())):
            for metric in METRICS:
                v=info['summary'][metric];overall=e6['pooled'][metric]
                w.writerow({'PSG':'PSG_'+str(i+1),'Metric':metric,'Manual_mean':v['mean_manual'],
                    'Semi_mean':v['mean_semi'],'Auto':v['auto'],
                    'Manual_SD_12':v['scorer_SD_manual'],'Semi_SD_12':v['scorer_SD_semi'],
                    'Abs_manual_mean_minus_auto':v['abs_mean_manual_minus_auto'],
                    'Abs_semi_mean_minus_auto':v['abs_mean_semi_minus_auto'],
                    'Median_D':v['median_D'],
                    'n_pairs':'<10' if 0<v['n_paired']<10 else v['n_paired'],
                    'Wilcoxon_p_pooled_descriptive':overall['wilcoxon_p_descriptive'],
                    'n_PSG_mean_closer_to_auto':overall['n_psg_mean_closer_to_auto']})


def _export_e10(path:Path,e10:dict):
    with path.open('x',newline='',encoding='utf-8-sig') as f:
        keys=list(e10['summary'])
        w=csv.writer(f);w.writerow(['Omitted_PSG',*keys])
        for j,(name,entry) in enumerate(sorted(e10['per_omitted_psg'].items())):
            w.writerow(['PSG_'+str(j+1),*(entry[key] for key in keys)])
        for name,v in [('FULL_ESTIMATE','full_estimate'),('LOPO_MIN','jackknife_min'),('LOPO_MAX','jackknife_max'),('SIGN_REVERSAL','sign_reversal_vs_full')]:
            w.writerow([name,*(e10['summary'][key][v] for key in keys)])


def _export_e11(path:Path,e11:dict):
    with path.open('x',newline='',encoding='utf-8-sig') as f:
        cols=['scorer','delta_kappa_auto','auto_CI_lo','auto_CI_hi',
              'delta_kappa_LOO','LOO_CI_lo','LOO_CI_hi',
              'D','D_CI_lo','D_CI_hi','B']
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
        for r in e11['scorers']:
            w.writerow({'scorer':r['scorer'],'delta_kappa_auto':r['delta_kappa_auto'],
                'auto_CI_lo':r['delta_kappa_auto_ci95'][0],
                'auto_CI_hi':r['delta_kappa_auto_ci95'][1],
                'delta_kappa_LOO':r['delta_kappa_LOO'],
                'LOO_CI_lo':r['delta_kappa_LOO_ci95'][0],
                'LOO_CI_hi':r['delta_kappa_LOO_ci95'][1],
                'D':r['D'],'D_CI_lo':r['D_ci95'][0],
                'D_CI_hi':r['D_ci95'][1],'B':e11['B']})


def main() -> int:
    cli=argparse.ArgumentParser()
    modes=cli.add_mutually_exclusive_group(required=True)
    modes.add_argument('--preflight-only',action='store_true')
    modes.add_argument('--run',action='store_true')
    cli.add_argument('--preflight-reviewed',action='store_true')
    args=cli.parse_args()
    if args.run!=args.preflight_reviewed:
        raise RuntimeError('B1_REQUIRES_--run_--preflight-reviewed_TOGETHER')
    started=time.perf_counter()
    print('T11_B1_START=YES;SEED=42;CPU_ONLY=YES;NO_TRAINING=YES;POSTHOC=YES',flush=True)
    frozen_before=frozen_files(ROOT)
    phase_a_before=check_phase_a()
    t07,t09,inputs=load_inputs(ROOT)
    totals={k:int(v['total']) for k,v in t07['sample']['per_psg'].items()}
    a=prepare(inputs['v'],totals)
    baseline=verify_baseline(a,t07,t09)
    m2=align_m2(a,inputs['m2'])
    source=edf_root()
    file_set=_file_inventory(source)
    if len(file_set)!=5:
        raise RuntimeError('B1_EXPECTED_FIVE_PSG_EDF')
    print('T11_B1_G1='+json.dumps(baseline,separators=(',',':')),flush=True)
    print('T11_B1_SOURCE_FILES=5_PSG+60_MANUAL+60_SEMI+5_AUTO;M2_ALIGNMENT=5111',flush=True)
    print('T11_B1_PHASEA_SHA=PASS;FROZEN_SHA=PASS',flush=True)
    if args.preflight_only:
        print('T11_B1_PREFLIGHT_PASS=YES;OUTPUT_WRITTEN=NO;ANALYSIS_EXECUTED=NO',flush=True)
        print(f'T11_B1_PREFLIGHT_WALL_S={time.perf_counter()-started:.2f}',flush=True)
        return 0
    for k,p in OUTPUTS.items():
        if p.exists():
            raise FileExistsError('B1_REFUSE_OVERWRITE='+k+':'+str(p))
    print('T11_B1_COMPUTE=E6_CLINICAL_FULL_PSG',flush=True)
    e6=e6_clinical(_load_all(source),a)
    print('T11_B1_COMPUTE=E10_JACKKNIFE',flush=True)
    e10=e10_jackknife(a,t07,t09,m2)
    print('T11_B1_COMPUTE=E11_FOREST_BOOTSTRAP_B10000',flush=True)
    e11=e11_forest(a,t07,n_boot=BOOT,seed=42)
    if frozen_before!=frozen_files(ROOT) or phase_a_before!=check_phase_a():
        raise RuntimeError('B1_INPUT_HASH_CHANGED_DURING_ANALYSIS')
    report={'task':'P10-T11','phase':'B1_POSTHOC_PARTIAL','analysis_status':'COMPLETE',
            'seed':42,'network_training':False,'n_psg':5,'n_analytic_epochs':5111,
            'G1':baseline,'G5':e6['status'],
            'E6':_e6_public(e6),'E10':e10,'E11':e11,
            'provenance':{'frozen_inputs_sha256':frozen_before,
                          'phaseA_sha256':phase_a_before,
                          'scripts_sha256':{
                             'src/analysis_t11_b1.py':sha256(ROOT/'src/analysis_t11_b1.py'),
                             'directives/run_t11_phaseB1.py':sha256(ROOT/'directives/run_t11_phaseB1.py')}},
            'limitations':['All analyses post hoc; 5 PSG clusters only',
                           'E6 uses full original EDF epoch grid; missing stage labels excluded',
                           'SE denominator: valid annotated epochs (not lights-off time in bed)',
                           'WASO operational: valid wake after first sleep through recording end, including terminal wake',
                           'E6 Wilcoxon 60 scorer/PSG pairs not independent',
                           'E3b/YASA, E7, E8-M3 remain NOT_RUN']}
    for path in OUTPUTS.values():
        path.parent.mkdir(parents=True,exist_ok=True)
    staging=None;made=[]
    try:
        staging=Path(tempfile.mkdtemp(prefix='.t11-b1-stage-',dir=ROOT/'cache'/'t11'))
        staged={k:staging/(k+'.json' if k=='report' else k+'.csv') for k in OUTPUTS}
        staged['report'].write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
        _export_e6(staged['E6'],e6)
        _export_e10(staged['E10'],e10)
        _export_e11(staged['E11'],e11)
        if frozen_before!=frozen_files(ROOT) or phase_a_before!=check_phase_a():
            raise RuntimeError('B1_FROZEN_INPUT_HASH_CHANGED_BEFORE_PUBLICATION')
        for k,p in OUTPUTS.items():
            with staged[k].open('rb') as source_file,p.open('xb') as final_file:
                made.append(p)
                shutil.copyfileobj(source_file,final_file,length=1024*1024)
                final_file.flush();os.fsync(final_file.fileno())
        if frozen_before!=frozen_files(ROOT) or phase_a_before!=check_phase_a():
            raise RuntimeError('B1_FROZEN_INPUT_HASH_CHANGED_AFTER_PUBLICATION')
    except BaseException:
        for p in made:
            p.unlink(missing_ok=True)
        raise
    finally:
        if staging is not None:shutil.rmtree(staging,ignore_errors=True)
    print('T11_B1_G5_E6_CONSERVATION=PASS;ORIGINAL_PSG_TIMELINE=YES',flush=True)
    print('T11_B1_E10_FROZEN_REPLAY=PASS;LOPO=5',flush=True)
    print('T11_B1_E11_BOOTSTRAP=PASS;B=10000;BLOCK=10',flush=True)
    for k,p in OUTPUTS.items():print(f'T11_B1_OUTPUT_{k.upper()}={p};SHA256={sha256(p)}',flush=True)
    print('T11_B1_ANALYSIS_PASS=YES;T11_OVERALL=NOT_YET_PASS',flush=True)
    print(f'T11_B1_WALL_S={time.perf_counter()-started:.2f}',flush=True)
    return 0

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as exc:
        print(f'T11_B1_ERROR={type(exc).__name__}:{exc}',flush=True)
        raise SystemExit(1)
