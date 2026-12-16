"""P10-T14b, POST HOC: sensitivity to an unedited semi-automatic score.

Read-only frozen T07/T11/T12/T14 methods and PSG-IPA annotation text.
No new model inference or training. Public returns contain aggregate values only.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, rankdata, t as student_t

from partA_t07 import (_compute_arrays, _ha4, _stats_subset, _kappa,
                       _majority, _exact_signed_rank)
from analysis_t11_hf1 import e2 as t11_e2, sample_indices
from analysis_t12 import scorer_resample_null as t12_scorer_resample_null
import analysis_t14 as t14

SEED=42
B=10_000
R=2_000
ESTIMANDS=('HA1','HA2','S1_auto_agrees','S1_auto_disagrees','HA3',
           'S2_delta_g_S7','S10')


def red(n):
    n=int(n)
    return '<10' if 0<n<10 else n


def matrix_recs(v,vm=None,vs=None):
    vm=np.asarray(v['V_man'] if vm is None else vm)
    vs=np.asarray(v['V_semi'] if vs is None else vs)
    a=np.asarray(v['a'])
    names=np.asarray(v['psg_id']).astype(str)
    ep=np.asarray(v['epoch_idx']).astype(int)
    assert vm.shape==vs.shape and vm.shape[0]==len(a)==len(names)==len(ep)
    records=[]
    for p in sorted(set(names)):
        ix=np.flatnonzero(names==p)
        if not np.array_equal(np.sort(ep[ix]),ep[ix]):
            raise RuntimeError('T14B_UNSORTED_EPOCHS='+p)
        records.append({'name':p,'V_man':vm[ix].copy(), 'V_semi':vs[ix].copy(),
                        'a':a[ix].copy(), 'epoch_idx':ep[ix].copy()})
    return records


def compute_t07_arrays(v,vm=None,vs=None):
    """Use T07 _compute_arrays unchanged, so eligibility/tertiles are reselected."""
    recs=matrix_recs(v,vm,vs)
    a=_compute_arrays(recs)
    if len(a['a'])!=5111:
        raise RuntimeError('T14B_ORIGINAL_COHORT_CHANGED')
    return a


def make_t14_dict(a,totals):
    """Adapter for T14's cached-probability placebo + timeline bootstrap."""
    vm,vs=np.asarray(a['V_man']),np.asarray(a['V_semi'])
    cm=np.column_stack([(vm==k).sum(1) for k in range(5)])
    cs=np.column_stack([(vs==k).sum(1) for k in range(5)])
    nm,ns=cm.sum(1),cs.sum(1)
    m=np.asarray(a['m']);safe=np.maximum(m,0);auto=np.asarray(a['a'])
    ind=np.arange(len(auto))
    return dict(vm=vm,vs=vs,auto=auto,psg=np.asarray(a['psg_id']),
        epoch=np.asarray(a['epoch_idx']),full_total=totals,
        cm=cm,cs=cs,nm=nm,ns=ns,majority=m,tie=a['tie'],top=a['man_top_votes'],
        s7=a['s7'],s10=a['s10'],included=a['included'],
        fman=np.divide(cm[ind,auto],nm,out=np.zeros(len(auto)),where=nm>0),
        fsemi=np.divide(cs[ind,auto],ns,out=np.zeros(len(auto)),where=ns>0),
        df=a['df'],dg=a['dg'])


def derive_timeline(a,totals):
    names=sorted(set(a['psg_id']))
    grids=[]
    for name in names:
        loc=np.flatnonzero(a['psg_id']==name)
        g=np.full(int(totals[name]),-1,dtype=np.int64)
        epochs=np.asarray(a['epoch_idx'][loc],int)
        if (len(set(epochs.tolist()))!=len(loc) or np.any(epochs<0)
                or np.any(epochs>=len(g))):
            raise RuntimeError('T14B_TIMELINE_INVALID='+name)
        g[epochs]=loc
        grids.append(g)
    return dict(timelines=grids,names=names)


def estimand_points(a):
    stats=_stats_subset(a,np.arange(len(a['a'])))
    ren={'HA1':'HA1','HA2':'HA2','S1_auto_agrees':'S1_auto_agrees',
         'S1_auto_disagrees':'S1_auto_disagrees','HA3':'HA3',
         'S2_delta_g_S7':'S2_delta_g_S7','S10':'HA3_S10'}
    return {name:stats[src] for name,src in ren.items()}


def boot_t07(a,totals, b=B):
    """Exact T07 estimands; 5-PSG two-stage circular blocks of original timeline."""
    timeline=derive_timeline(a,totals)
    rng=np.random.default_rng(SEED)
    draw={k:np.full(b,np.nan) for k in ESTIMANDS}
    lookup={'HA1':'HA1','HA2':'HA2','S1_auto_agrees':'S1_auto_agrees',
            'S1_auto_disagrees':'S1_auto_disagrees','HA3':'HA3',
            'S2_delta_g_S7':'S2_delta_g_S7','S10':'HA3_S10'}
    for j in range(b):
        ix=sample_indices(timeline,rng,block=10)
        s=_stats_subset(a,ix)
        for key,source in lookup.items():
            z=s[source]
            if z is not None:draw[key][j]=z
    return {k:{'CI95':[float(t) for t in np.quantile(v[np.isfinite(v)],[.025,.975])]
              if np.isfinite(v).sum()>=.95*b else [None,None],
              'valid_replicates':int(np.isfinite(v).sum()),'B':b,'seed':SEED,
              'p_raw_block10':float(min(1.,2*min(np.mean(v[np.isfinite(v)]<=0),
                                                 np.mean(v[np.isfinite(v)]>=0))))
                   if np.isfinite(v).any() else None,
              'method':'T07_frozen_estimator_two_stage_PSG_circular_block10'}
            for k,v in draw.items()}


def per_recording(a):
    result={}
    for name in sorted(set(a['psg_id'])):
        ix=np.flatnonzero(a['psg_id']==name)
        result[name]=_stats_subset(a,ix)
        result[name]['n_included']=red(a['included'][ix].sum())
        result[name]['n_S7']=red(a['s7'][ix].sum())
        result[name]['n_S10']=red(a['s10'][ix].sum())
    return result


def signed_rank_any(d):
    """T07 exact sign-flip/Walsh procedure extended only to 11 scorers."""
    values=np.asarray(d,dtype=float)
    n=len(values)
    if n==12:return _exact_signed_rank(values)
    if n!=11 or not np.isfinite(values).all():
        raise ValueError('T14B_HA4_EXACT_EXPECTS_11_OR_12')
    nz=values[values!=0]
    if len(nz):
        ranks=rankdata(np.abs(nz),method='average')
        obs=float(ranks[nz>0].sum())
        signs=np.arange(1<<len(nz),dtype=np.uint16)
        refs=((signs[:,None]>>np.arange(len(nz)))&1)@ranks
        p=float(min(1.,2*min(np.mean(refs<=obs+1e-10),np.mean(refs>=obs-1e-10))))
    else:p=1.0
    w=np.sort([(values[i]+values[j])/2 for i in range(n) for j in range(i,n)])
    ranksum=n*(n+1)//2
    s=np.arange(1<<n,dtype=np.uint16)
    distribution=((s[:,None]>>np.arange(n))&1)@np.arange(1,n+1)
    eligible=[k for k in range(ranksum+1) if np.mean(distribution<=k)<=.025]
    c=max(eligible) if eligible else 0
    return {'p_raw_two_sided':p,'hodges_lehmann':float(np.median(w)),
        'hodges_lehmann_ci95':[float(w[c]),float(w[len(w)-c-1])],
        'ci_method':'exact_signed_rank_Walsh_inversion_n11',
        'p_method':'exhaustive_sign_flips_of_absolute_rank_ties',
        'ci_warning':'Nominal Walsh interval assumes continuous symmetric differences; ties/zeros require caution.'}


def ha4(a):
    vm,vs,auto=a['V_man'],a['V_semi'],a['a']
    if vm.shape[1]==12:
        return _ha4(a,unpaired=False)
    if vm.shape[1]!=11:raise RuntimeError('T14B_HA4_SCORER_COUNT')
    vals=[];rows=[]
    for j in range(vm.shape[1]):
        man,semi=vm[:,j],vs[:,j]
        paired=a['included']&(man>=0)&(semi>=0)
        loo,tied,_=_majority(np.delete(vm,j,axis=1).T)
        use=paired&(~tied)
        if paired.sum()<20 or use.sum()<20:
            raise RuntimeError('T14B_HA4_TOO_FEW_PAIRED_EPOCHS')
        ka_m=_kappa(man[paired],auto[paired]);ka_s=_kappa(semi[paired],auto[paired]);
        kl_m=_kappa(man[use],loo[use]);kl_s=_kappa(semi[use],loo[use]);
        if any(x is None or not np.isfinite(x) for x in (ka_m,ka_s,kl_m,kl_s)):
            raise RuntimeError('T14B_HA4_KAPPA_UNDEFINED')
        d=float((ka_s-ka_m)-(kl_s-kl_m))
        original_id=j+1 if j<3 else j+2
        rows.append({'scorer':original_id,'D':d,'n_auto':int(paired.sum()),'n_loo':int(use.sum())})
        vals.append(d)
    out=signed_rank_any(vals)
    out['scorers']=rows;out['d_values']=vals;out['n_scorers']=11
    return out


def exact_sign(values):
    from scipy.stats import binomtest
    z=np.asarray(values,dtype=float)
    nz=z[z!=0];n=len(nz)
    if n==0:return {'p_two_sided':1.,'p_positive':1.,'p_negative':1.,'positive':0,'negative':0,'zero':int(len(z))}
    positives=int((nz>0).sum())
    return {'p_two_sided':float(binomtest(positives,n,.5).pvalue),
        'p_positive':float(binomtest(positives,n,.5,alternative='greater').pvalue),
        'p_negative':float(binomtest(positives,n,.5,alternative='less').pvalue),
        'positive':red(positives),'negative':red(n-positives),'zero':red(len(z)-n)}


def x2_rec(a):
    out={}
    for p in sorted(set(a['psg_id'])):
        take=a['s7']&(a['psg_id']==p)
        if not take.any():raise RuntimeError('T14B_X2_RECORDING_EMPTY='+p)
        out[p]=float(a['df'][take].mean())
    z=np.array(list(out.values()));mean=float(z.mean())
    half=float(student_t.ppf(.975,df=4)*z.std(ddof=1)/np.sqrt(5))
    return {'per_recording':out,'mean':mean,'CI95_t_df4':[mean-half,mean+half],
            'sign_test':exact_sign(z)}


def x2_scorer(a,original_ids):
    scores=[]
    for j,scorer in enumerate(original_ids):
        mask=a['s7']&(a['V_man'][:,j]>=0)&(a['V_semi'][:,j]>=0)
        if not np.any(mask):raise RuntimeError('T14B_X2_SCORER_EMPTY='+str(scorer))
        delta=(a['V_semi'][:,j]==a['a'][:,None].ravel()).astype(float)-(a['V_man'][:,j]==a['a'][:,None].ravel()).astype(float)
        scores.append({'scorer':int(scorer),'n':red(mask.sum()),'delta_f':float(delta[mask].mean())})
    d=[v['delta_f'] for v in scores]
    r=signed_rank_any(d)
    return {'per_scorer':scores,'median':float(np.median(d)),
            'HL':r['hodges_lehmann'],'CI95':r['hodges_lehmann_ci95'],
            'p_exact_two_sided':r['p_raw_two_sided'],'sign_test':exact_sign(d)}


def edit_stats(a):
    """T11 E2 definitions, dynamically generalized from 12 to 11 raters."""
    vm,vs,auto=a['V_man'],a['V_semi'],a['a']
    s=vm.shape[1];inc=a['included']
    valid=(vm>=0)&(vs>=0)&(vm!=auto[:,None])&inc[:,None]
    unanimous=np.zeros_like(valid)
    for j in range(s):
        oth=np.delete(vm,j,axis=1)
        unanimous[:,j]=(oth>=0).all(axis=1)&np.all(oth==oth[:,:1],axis=1)&(oth[:,0]==vm[:,j])
    cond={'All':valid,'S7':valid&a['s7'][:,None],
          'Unanimous':valid&unanimous}
    out={}
    for key,sel in cond.items():
        acc=np.sum(sel&(vs==auto[:,None]));ret=np.sum(sel&(vs==vm))
        other=np.sum(sel&(vs!=auto[:,None])&(vs!=vm));n=int(sel.sum())
        if n==0 or acc+ret+other!=n:raise RuntimeError('T14B_EDIT_CONSERVATION='+key)
        out[key]={'n_pairs':red(n),'acceptance':float(acc/n),'retention':float(ret/n),
                  'third_label':float(other/n)}
    ok=(vs>=0)&inc[:,None]
    total=int(ok.sum());hits=int(np.sum(ok&(vs==auto[:,None])))
    mask=inc & np.all((vs<0)|(vs==auto[:,None]),axis=1)
    out['semi_auto_match']={'n_valid_votes':red(total),'share':float(hits/total)}
    out['all_semi_equal_auto_epochs']={'n_epochs':red(mask.sum())}
    return out


def detect_identical_pairs(records, raw, original):
    """Y1: compare file bytes, decoded full-stage series, analytic agreement."""
    root=Path(raw)/'Annotations';rows=[]
    for rec in records:
        name=rec['psg']
        select=np.asarray(original['psg_id'])==name
        n_analytic=int(select.sum())
        automatic=root/'auto'/(name+'_auto.txt')
        if not automatic.is_file():raise FileNotFoundError('T14B_AUTO_TXT='+str(automatic))
        h_auto=t14.sha(automatic)
        for scorer in range(1,13):
            sem=root/'semiauto'/(name+'_semiauto_scorer'+str(scorer)+'.txt')
            if not sem.is_file():raise FileNotFoundError('T14B_SEMI_TXT='+str(sem))
            eq_bytes=t14.sha(sem)==h_auto
            full=np.array_equal(rec['semi'][scorer-1],rec['auto'])
            # Original T07 eligible epochs and the corresponding single scorer's valid votes.
            agree=(original['V_semi'][select,scorer-1]==original['a'][select]);
            rate=float(np.mean(agree))
            rows.append({'post_hoc':True,'PSG':name,'scorer':scorer,
                'identical_bytes':eq_bytes,'identical_decoded_full_stage':bool(full),
                'n_analytic_epochs':n_analytic,'semi_auto_agreement':rate,
                'sha256_semi':t14.sha(sem),'sha256_auto':h_auto})
    if len(rows)!=60:raise RuntimeError('T14B_Y1_EXPECTS_60_PAIRS')
    return rows


def omit_pair(v,excluded,all_scorer=None):
    """Invalidate BOTH manual and semi votes in a copy, never mutate frozen data."""
    vm=np.asarray(v['V_man']).copy();vs=np.asarray(v['V_semi']).copy()
    names=np.asarray(v['psg_id']).astype(str)
    if all_scorer is not None:
        vm[:,all_scorer-1]=-1;vs[:,all_scorer-1]=-1
        vm=np.delete(vm,all_scorer-1,axis=1)
        vs=np.delete(vs,all_scorer-1,axis=1)
    else:
        for psg,j in excluded:
            mask=names==psg
            vm[mask,j-1]=-1;vs[mask,j-1]=-1
    return vm,vs


def placebo_primary(a,models,totals,b=B):
    t=make_t14_dict(a,totals)
    sets=t14.placebo_sets(t,{'M3_main':models['M3_main']})
    mask,label=sets['M3_main_P7']
    if not mask.any():raise RuntimeError('T14B_Y2_PLACEBO_EMPTY')
    f0,f1=t14.per_epoch_share(t,label)
    delta=f1-f0
    ci=t14.bootstrap_ci(t,{'placebo':(mask,delta)},blocks=(10,),b=b)['placebo']['block10']
    return {'n_epochs':red(mask.sum()),'f_man_label':float(f0[mask].mean()),
      'delta_placebo':float(delta[mask].mean()),'CI95':ci['CI95'],
      'delta_auto':float(a['df'][mask].mean()),
      'per_recording':{p:float(delta[mask&(a['psg_id']==p)].mean())
           if (mask&(a['psg_id']==p)).any() else None for p in sorted(set(a['psg_id']))}}


def null_s7(a,r=R):
    """Frozen T12 scorer-resampling for 12; exact column-count extension for 11."""
    vm=a['V_man'];ncol=vm.shape[1]
    data={'vm':vm,'auto':a['a'],'s7':a['s7'],'s10':a['s10'],
          'df':a['df'],'dg':a['dg']}
    if ncol==12:
        result,_=t12_scorer_resample_null(data,n_rep=r,seed=SEED)
        return result['S7']['delta_f']
    if ncol!=11:raise RuntimeError('T14B_NULL_INVALID_PANEL')
    rng=np.random.default_rng(SEED);values=[];auto=a['a'];n=len(auto);ix=np.arange(n)
    for _ in range(r):
        s1=vm[:,rng.integers(0,ncol,ncol)]
        s2=vm[:,rng.integers(0,ncol,ncol)]
        c1=np.column_stack([(s1==stage).sum(1) for stage in range(5)])
        c2=np.column_stack([(s2==stage).sum(1) for stage in range(5)])
        n1,n2=c1.sum(1),c2.sum(1);top=c1.max(1);m=c1.argmax(1)
        uniq=(c1==top[:,None]).sum(1)==1
        keep=(n1>=10)&(n2>=10)&uniq&(m!=auto)&(top>=7)
        if not keep.any():values.append(np.nan);continue
        f=c2[ix,auto]/np.maximum(n2,1)-c1[ix,auto]/np.maximum(n1,1)
        values.append(float(f[keep].mean()))
    vals=np.asarray(values);good=vals[np.isfinite(vals)]
    if len(good)<.95*r:raise RuntimeError('T14B_Y3_NULL_INSUFFICIENT_VALID')
    observed=float(a['df'][a['s7']].mean())
    return {'observed':observed,'mean':float(good.mean()),
       'q975':float(np.quantile(good,.975)),'q999':float(np.quantile(good,.999)),
       'p_sim_greater':float((np.sum(good>=observed)+1)/(len(good)+1)),
       'n_valid_replicates':len(good),'R':r,'seed':SEED,
       'method':'T12_independent_scorer_column_resampling_extended_to_11'}


def flips_for_exclusions(flips,excluded,all_scorer=None):
    rows=[]
    for x in flips:
        if all_scorer is not None and x['scorer']==all_scorer:continue
        if (x['PSG'],x['scorer']) in excluded:continue
        rows.append(x)
    expected=55 if all_scorer is not None else 60-len(excluded)
    if len(rows)!=expected*2:raise RuntimeError('T14B_Y2_Y3_FLIPS_ROW_COUNT')
    return {key:{'changed':red(sum(z['changed'] for z in rows if z['criterion']==key)),
                 'moved_to_auto':red(sum(z['moved_to_auto'] for z in rows if z['criterion']==key)),
                 'n_pairs':len([z for z in rows if z['criterion']==key])}
            for key in ('SOREMP_REM_LT15','SE_LT85')}


def run_scenario(a,models,totals,flips,excluded,ids,b=B,r=R,all_scorer=None):
    points=estimand_points(a)
    if any(points[k] is None for k in ESTIMANDS):raise RuntimeError('T14B_NULL_ESTIMAND')
    if not a['s7'].any():raise RuntimeError('T14B_NO_S7')
    boot=boot_t07(a,totals,b=b)
    has=ha4(a)
    rec=per_recording(a)
    return {'post_hoc':True,'n_included':int(a['included'].sum()),
       'n_S7':int(a['s7'].sum()),'n_S10':int(a['s10'].sum()),
       'estimands':{k:{'estimate':float(points[k]),'CI95':boot[k]['CI95'],
                    'p':boot[k]['p_raw_block10'],
                    'valid_bootstrap':boot[k]['valid_replicates']} for k in ESTIMANDS},
       'HA4':{'HL':has['hodges_lehmann'],'CI95':has['hodges_lehmann_ci95'],
              'p_exact_two_sided':has['p_raw_two_sided'],'n_scorers':len(ids),
              'positive':red(sum(z>0 for z in has['d_values']))},
       'HA4_per_scorer':[{'scorer':scorer,'D':float(d)} for scorer,d in zip(ids,has['d_values'])],
       'recordings':rec,'X2_recording':x2_rec(a),'X2_scorer':x2_scorer(a,ids),
       'X1_placebo':placebo_primary(a,models,totals,b=b),
       'edit':edit_stats(a), 'null':null_s7(a,r=r),
       'flips':flips_for_exclusions(flips,excluded,all_scorer)}
