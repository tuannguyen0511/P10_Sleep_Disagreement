"""P10-T10: registry -> figures -> tables -> G7, no prompt, no inference."""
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
import re
import sys

PRJ=Path(str(_T11R_ROOT))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from registry_t10 import (build_registry,load_registry,validate_registry,
                          MISSING,sha, get)
from figures_t10 import render_figures
from tables_t10 import write_tables

CACHE=PRJ/'cache'
REG=CACHE/'t10_registry.json'
FIG=PRJ/'paper'/'figures'
TAB=PRJ/'paper'/'tables'
SCRIPT_DIR=PRJ/'src'

# A decimal with three or more significant explicit decimal digits; regex also
# catches user-supplied planted constant (e.g. 0.146) in synthetic source.
DECIMAL_RE=re.compile(r'(?<![A-Za-z0-9_.])\d+\.\d{3,}(?!\d)')


def audit_decimal_literals(paths:list[Path])->list[dict]:
    violations=[]
    for path in paths:
        for lineno,line in enumerate(path.read_text(encoding='utf8').splitlines(),1):
            if DECIMAL_RE.search(line):
                violations.append({'file':path.name,'line':lineno,'text':line.strip()[:180]})
    return violations


def _check_traces(reg:dict,manifests:list[Path],outdirs:list[Path])->tuple[list[str],int]:
    violations=[];missing_refs=0
    for path,output in zip(manifests,outdirs):
        if not path.is_file():raise FileNotFoundError('G7_MANIFEST_MISSING='+str(path))
        m=json.loads(path.read_text(encoding='utf8'))
        for name,record in m.items():
            for key in record['source_keys']:
                if key not in reg['entries']:
                    # Intentional and explicit MISSING is permitted, but only if
                    # the corresponding data input genuinely lacks that path.
                    missing_refs+=1
                    if get(reg,key)!=MISSING:violations.append('UNTRACKED_KEY:'+key)
            for extension in ('pdf','png') if output==FIG else ('csv','md'):
                artifact=output/(name+'.'+extension)
                hname=(extension+'_sha256')
                if not artifact.is_file() or sha(artifact)!=record[hname]:
                    violations.append('HASH_MISMATCH:'+str(artifact))
    return violations,missing_refs


def _check_small_counts(path:Path)->list[str]:
    errors=[]
    count_cols={'Total epochs','Included T07','Excluded T07','PSGs same direction'}
    with (path/'Table1_PSG_Descriptives.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            for col in count_cols.intersection(row):
                val=row[col].strip()
                if val.isdigit() and 1<=int(val)<=9:errors.append('SMALL_COUNT_TABLE1:'+row['PSG']+':'+col)
    with (path/'Table2_Preregistered_Hypotheses.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            val=row['PSGs same direction'].strip()
            if val.isdigit() and 1<=int(val)<=9:errors.append('SMALL_COUNT_TABLE2:'+row['Analysis'])
    return errors


def check_g7(reg:dict)->dict:
    validate_registry(reg)
    source_errors=[]
    for kind in ('sources','assets'):
        for label,item in reg[kind].items():
            if item.get('status')!='AVAILABLE':continue
            p=CACHE/item['source_file']
            if not p.is_file() or sha(p)!=item['sha256']:
                source_errors.append(f'{kind}/{label}')
    if source_errors:raise RuntimeError('G7_1_SOURCE_HASH_FAILURE='+str(source_errors))
    violations=audit_decimal_literals([SCRIPT_DIR/'figures_t10.py',SCRIPT_DIR/'tables_t10.py'])
    trace_fail,missing_keys=_check_traces(reg,[FIG/'t10_figure_trace.json', TAB/'t10_table_trace.json'],[FIG,TAB])
    cell_errors=_check_small_counts(TAB)
    print('G7_1_SOURCE_SHA256=PASS',flush=True)
    print('G7_2_HARDCODED_NUMBERS='+('PASS' if not violations else 'FAIL')+';VIOLATIONS='+json.dumps(violations),flush=True)
    print('G7_3_REGISTRY_TRACED='+('PASS' if not trace_fail else 'FAIL')+
          f';INTENTIONAL_MISSING_REFERENCES={missing_keys};VIOLATIONS='+json.dumps(trace_fail),flush=True)
    print('G7_4_SMALL_COUNTS='+('PASS' if not cell_errors else 'FAIL')+
          ';VIOLATIONS='+json.dumps(cell_errors),flush=True)
    missing=reg.get('missing',[])
    print('G7_MISSING_ITEMS='+json.dumps(missing,ensure_ascii=False),flush=True)
    checks_pass=not (violations or trace_fail or cell_errors or source_errors)
    gate='INCOMPLETE_MISSING_FIELDS' if checks_pass and missing else 'PASS' if checks_pass else 'FAIL'
    result={'G7_1':'PASS','G7_2':'PASS' if not violations else 'FAIL',
            'G7_3':'PASS' if not trace_fail else 'FAIL',
            'G7_4':'PASS' if not cell_errors else 'FAIL',
            'G7_overall':gate,'missing_count':len(missing),
            'missing_keys':[m['key'] for m in missing],
            'trace_missing_reference_count':missing_keys}
    print('G7_OVERALL='+gate,flush=True)
    if not checks_pass:raise RuntimeError('T10_G7_TECHNICAL_CHECK_FAILED')
    return result


def main():
    pa=argparse.ArgumentParser(description='P10 T10 frozen registry, figures, tables, G7')
    group=pa.add_mutually_exclusive_group(required=True)
    for switch in ('registry','figures','tables','check'):
        group.add_argument('--'+switch,action='store_true')
    args=pa.parse_args()
    print('P10_T10_START=YES;TRAINING=NO;INFERENCE=NO;RECALIBRATION=NO;'
          'FROZEN_FILES_MODIFIED=NO;INTERACTIVE_PROMPTS=NO',flush=True)
    if args.registry:
        r=build_registry(CACHE,REG)
        print(f'T10_REGISTRY=PASS;ENTRIES={len(r["entries"])};MISSING={len(r["missing"])};'
              f'SHA256={sha(REG)}',flush=True)
        print('T10_REGISTRY_MD='+str(REG.with_suffix('.md')),flush=True)
    else:
        if not REG.is_file():raise FileNotFoundError('T10_RUN_REGISTRY_FIRST')
        reg=load_registry(REG,CACHE,verify=True)
        if args.figures:
            x=render_figures(reg,FIG)
            print('T10_FIGURES=PASS;PDF_AND_PNG_600DPI='+str(len(x))+';FILES='+json.dumps(list(x)),flush=True)
        elif args.tables:
            x=write_tables(reg,TAB)
            print('T10_TABLES=PASS;CSV_AND_MARKDOWN='+str(len(x))+';FILES='+json.dumps(list(x)),flush=True)
        else:check_g7(reg)
    print('T10_STAGE_COMPLETED=YES',flush=True)
    return 0

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as exc:
        print('T10_ERROR='+type(exc).__name__+':'+str(exc),flush=True)
        raise SystemExit(1)
