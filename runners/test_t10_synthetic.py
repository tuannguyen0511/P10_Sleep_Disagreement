"""P10-T10 synthetic tests, no EDF/H5, no real patient data."""
from __future__ import annotations
from pathlib import Path
import json
import tempfile
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from registry_t10 import build_registry,get,MISSING,validate_registry
from tables_t10 import display
from run_t10 import audit_decimal_literals


def main():
    with tempfile.TemporaryDirectory(prefix='p10_t10_') as tmp:
        base=Path(tmp);cache=base/'cache';cache.mkdir()
        (cache/'t07_partA.json').write_text(json.dumps({'HA1':{'estimate':-0.1},
                               'sample':{'included_epochs':10}}),encoding='utf8')
        reg=build_registry(cache,cache/'t10_registry.json')
        assert get(reg,'T07.HA1.estimate')==-0.1
        assert any(x['key']=='T07.S1_subgroup_tertile_means' for x in reg['missing'])
        assert get(reg,'T07.S1.tertile_subgroup_means')==MISSING
        validate_registry(reg)
        print('SYNTHETIC_T10_1_MISSING_WITH_PROVENANCE=PASS')
        script=base/'fake_figures.py';script.write_text('k = 0.146\n',encoding='utf8')
        assert len(audit_decimal_literals([script]))==1
        script.write_text('k = 0.14\n',encoding='utf8')
        assert not audit_decimal_literals([script])
        print('SYNTHETIC_T10_2_DECIMAL_REGEXP_PLANTED_VALUE=PASS')
        assert display(7,count=True)=='<10' and display(10,count=True)=='10'
        assert display(0.7)=='0.7'
        print('SYNTHETIC_T10_3_COUNT_REDACTION=PASS')
        try:build_registry(cache,cache/'t10_registry.json')
        except FileExistsError:pass
        else:raise AssertionError('T10 must not overwrite registry')
        print('SYNTHETIC_T10_4_NO_OVERWRITE=PASS')
    print('SYNTHETIC_T10_ALL_REQUIRED_THREE_AND_EXTRA_ONE=PASS')

if __name__=='__main__':main()
