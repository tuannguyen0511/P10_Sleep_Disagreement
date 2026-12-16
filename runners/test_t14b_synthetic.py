#!/usr/bin/env python3
"""P10-T14b synthetic gates; no real PSG-IPA data and no writes to project."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from analysis_t14b import detect_identical_pairs, omit_pair, signed_rank_any


def run_tests():
    names=[f'SN{i}_SleepStages' for i in range(1,6)]
    with tempfile.TemporaryDirectory(prefix='p10_t14b_y1_synthetic_') as tmp:
        root=Path(tmp)
        (root/'Annotations/auto').mkdir(parents=True)
        (root/'Annotations/semiauto').mkdir(parents=True)
        recs=[];all_names=[];all_auto=[];all_semi=[]
        for p in names:
            a=np.array([1,2],dtype=np.int8)
            rec={'psg':p,'auto':a,'semi':[]}
            auto_file=root/'Annotations/auto'/(p+'_auto.txt')
            auto_file.write_bytes(b'FAKE_ANNOTATION_STAGE_SEQUENCE_1_2\n')
            for k in range(1,13):
                identical=p=='SN1_SleepStages' and k==4
                s=a.copy() if identical else np.array([0,2],dtype=np.int8)
                rec['semi'].append(s)
                file=root/'Annotations/semiauto'/(p+'_semiauto_scorer'+str(k)+'.txt')
                file.write_bytes(auto_file.read_bytes() if identical else
                                 (f'OTHER_{p}_SCORER{k}\n').encode())
            recs.append(rec)
            all_names.extend([p,p]);all_auto.extend(a.tolist())
            all_semi.extend(np.column_stack(rec['semi']).tolist())
        v={'V_man':np.full((10,12),2,dtype=np.int8),
           'V_semi':np.array(all_semi,dtype=np.int8),
           'a':np.array(all_auto,dtype=np.int8),
           'psg_id':np.array(all_names),
           'epoch_idx':np.tile(np.arange(2),5)}
        original={k:v[k] for k in ('V_semi','a','psg_id')}
        y1=detect_identical_pairs(recs,root,original)
        matches=[(r['PSG'],r['scorer']) for r in y1 if r['identical_bytes']]
        assert len(y1)==60 and matches==[('SN1_SleepStages',4)]
        assert next(r for r in y1 if r['identical_bytes'])['identical_decoded_full_stage']
        assert next(r for r in y1 if r['identical_bytes'])['semi_auto_agreement']==1.
        print('T14B_SYNTHETIC_1_IDENTICAL_PAIR_DETECTED=PASS',flush=True)
        before_man=v['V_man'].copy();before_semi=v['V_semi'].copy()
        vm,vs=omit_pair(v,matches)
        mask=v['psg_id']=='SN1_SleepStages'
        assert np.all(vm[mask,3]==-1) and np.all(vs[mask,3]==-1)
        assert np.array_equal(vm[~mask,3],before_man[~mask,3])
        assert np.array_equal(vs[~mask,3],before_semi[~mask,3])
        assert np.array_equal(v['V_man'],before_man) and np.array_equal(v['V_semi'],before_semi)
        vm3,vs3=omit_pair(v,matches,all_scorer=4)
        assert vm3.shape==(10,11) and vs3.shape==(10,11)
        assert np.array_equal(vm3,np.delete(before_man,3,axis=1))
        assert np.array_equal(vs3,np.delete(before_semi,3,axis=1))
        print('T14B_SYNTHETIC_2_PAIRED_EXCLUSION_AND_11_SCORERS=PASS',flush=True)
        r=signed_rank_any(np.linspace(-.02,.12,11))
        assert r['hodges_lehmann']>0 and 0<r['p_raw_two_sided']<=1.
        print('T14B_SYNTHETIC_3_EXACT_11_SCORER_HL=PASS',flush=True)
    print('T14B_SYNTHETIC_PASS=YES;POST_HOC=YES;TRAINING=NO;INFERENCE=NO',flush=True)


if __name__=='__main__':run_tests()
