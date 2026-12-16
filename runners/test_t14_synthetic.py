#!/usr/bin/env python3
"""Three mandatory P10-T14 synthetic tests, no real data or model inference."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import analysis_t14 as t14


def fixture(shift=False):
    n=50;vm=np.full((n,12),-1,dtype=np.int8)
    vm[:,:7]=1  # clear manual majority
    vm[:,7:9]=0 # displayed automatic label
    vm[:,9]=2   # placebo label
    vs=vm.copy()
    if shift:vs[:,5:7]=0  # two of ten valid scorer votes (delta f = +0.2)
    au=np.zeros(n,dtype=np.int8)
    names=np.repeat([f'SN{k}_SleepStages' for k in range(1,6)],10)
    m=np.ones(n,dtype=np.int8)
    cm=np.stack([(vm==k).sum(1) for k in range(5)],axis=1)
    cs=np.stack([(vs==k).sum(1) for k in range(5)],axis=1)
    nm=cm.sum(1);ns=cs.sum(1)
    ar=np.arange(n)
    fman=cm[ar,au]/nm;fsemi=cs[ar,au]/ns
    gman=cm[ar,m]/nm;gsemi=cs[ar,m]/ns
    return {'vm':vm,'vs':vs,'auto':au,'psg':names,
            'epoch':np.tile(np.arange(10),5),'cm':cm,'cs':cs,'nm':nm,'ns':ns,
            'majority':m,'top':cm.max(1),'s7':np.ones(n,bool),
            'df':fsemi-fman,'dg':gsemi-gman,
            'fman':fman,'fsemi':fsemi}


def run_tests():
    a=fixture(False)
    label=np.full(len(a['auto']),2,int)
    fm,fs=t14.per_epoch_share(a,label)
    assert abs(float(np.mean(fs-fm)))<1e-15
    flow,_=t14.transitions(a,require_frozen=False)
    cnt=np.asarray(flow['pooled']['counts'],int)
    assert np.all(cnt==np.diag(np.diag(cnt)))
    print('T14_SYNTHETIC_1_UNCHANGED_PLACEBO_ZERO_TRANSITIONS_DIAGONAL=PASS',flush=True)

    a=fixture(True)
    fm,fs=t14.per_epoch_share(a,label)
    assert abs(float(np.mean(fs-fm)))<1e-15
    assert abs(float(a['df'].mean())-.2)<1e-15
    flow,_=t14.transitions(a,require_frozen=False)
    assert abs(flow['pooled']['pair_weighted']['df']-.2)<1e-15
    assert abs(flow['pooled']['epoch_weighted_frozen_denominators']['df']-.2)<1e-15
    print('T14_SYNTHETIC_2_DISPLAYED_LABEL_SHIFT_0P2_PLACEBO_ZERO=PASS',flush=True)

    annotation='''\
0\t30\tSleep stage W
30\t30\tSleep stage N1
60\t30\tSleep stage R
83.21\t0\tLights off
26980.5\t0\tLights on
'''
    # Multiple EDF+ annotation channels can repeat the same marker.
    annotation += '83.21\t0\tLights off\n26980.5\t0\tLights on\n'
    parsed=t14.parse_annotation_text(annotation)
    assert abs(parsed['off']-83.21)<1e-12
    assert abs(parsed['on']-26980.5)<1e-12
    assert len(parsed['events'])==3
    y=t14.labels_from_events(parsed['events'],3)
    assert y.tolist()==[0,1,4]
    tib=t14.tib_metrics(y,0,90)
    assert tib['TST_min']==1 and abs(tib['SE_percent']-2/3*100)<1e-12
    # Regression for the real PSG-IPA six-column CSV format.
    # The date and wall-clock time are deliberately different from onset.
    csv_annotation=('Date, Time, Recording onset, Duration, Annotation, Linked channel\n'
        '01.01.01, 22.27.30, 0, 30, Sleep stage ?,\n'
        '01.01.01, 22.28.00, 30, 30, Sleep stage ?,\n'
        '01.01.01, 22.28.30, 60, 30, Sleep stage W,\n'
        '01.01.01, 22.28.53.210, 83.21, 0, Lights off, EMG RAT\n'
        '01.01.01, 22.29.00, 90, 30, Sleepstage N2,\n'
        '01.01.01, 05.57.10.500, 26980.5, 0, Lights on, EMG RAT\n')
    csv_parsed=t14.parse_annotation_text(csv_annotation)
    assert csv_parsed['off']==83.21 and csv_parsed['on']==26980.5
    assert csv_parsed['events']==[(0.,30.,-1),(30.,30.,-1),(60.,30.,0),(90.,30.,2)]
    print('T14_HF1_PSGIPA_CSV_ONSET_COLUMN=PASS',flush=True)
    print('T14_SYNTHETIC_3_TIB_LIGHTS_PARSER_AND_STAGE_GRID=PASS',flush=True)
    print('T14_SYNTHETIC_PASS=YES;POST_HOC=YES;REAL_DATA_USED=NO;TRAINING=NO',flush=True)


if __name__=='__main__':
    run_tests()
