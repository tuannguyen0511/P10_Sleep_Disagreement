"""P10-T12 review-round-2 post hoc analyses. Frozen T07/T09/T11 methods reused.

T12 is a separate analysis. Do not modify T01--T11 files or rerun training.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import math

import numpy as np
from scipy.stats import rankdata

from analysis_t11_hf1 import (SEED, R, B, redact_count, ci_for_mask)
from analysis_t11_b1 import METRICS
from analysis_t11_b2 import e7_sensitivity
from partA_t07 import _ha4, _random_effects_fisher
from partB_t09 import fisher_results
from compute_calibration import compute_model_entropy


def public_count(n: int):
    return redact_count(int(n))


def _finite(x):
    return x is not None and np.isfinite(x)


def x1(source: dict, t09: dict, t11d: dict, models: dict[str, np.ndarray], *, tol=1e-6):
    """Exact replay of T11 E7 point estimators, append T07's analytic DL CI/p/I2.

    E7's two variants use frozen T11 partial_spearman and _aggregate_dl,
    rather than writing a new adjusted correlation estimator.
    """
    if set(models) != {'M1','M2','M3-main','M3-F4'}:
        raise ValueError('X1_MODELS_MISSING')
    replay = {}
    checks = []
    for name, p in models.items():
        old = (t11d['E7_main']['M3'] if name=='M3-main' else
               t11d['E7_F4']['M3'] if name=='M3-F4' else
               t11d['E7_main'][name])
        computed = e7_sensitivity(source, {'model':p})['model']
        variants={}
        for key in ('Hman_positive','deltaH_over_Hman'):
            new=computed[key]
            old_r=old[key]['pooled']['rho_pooled']
            new_r=new['pooled']['rho_pooled']
            if not (_finite(old_r) and _finite(new_r) and abs(old_r-new_r)<=tol):
                raise RuntimeError(f'T12_GATE1_E7_POINT_REPLAY_FAILED={name}/{key}:{new_r}/{old_r}')
            valid=[r for r in new['per_psg'] if _finite(r['rho'])]
            if len(valid)!=5:
                raise RuntimeError('T12_X1_NEEDS_FIVE_PSG_FOR_FROZEN_DL='+name+'/'+key)
            analytic = _random_effects_fisher(valid)
            if abs(analytic['rho_pooled']-new_r)>tol:
                raise RuntimeError('T12_X1_DL_POINT_REPLAY_FAIL='+name+'/'+key)
            analytic['I2_percent']=(float(max(0.,(analytic['Q']-4)/analytic['Q'])*100)
                                    if analytic['Q']>0 else 0.)
            variants[key]={'per_psg':new['per_psg'],'pooled':analytic,
                           't11_point_replay_absolute_error':abs(old_r-new_r)}
            checks.append((name,key,float(new_r)))
        replay[name]={'variants':variants}

    primary={}
    for name,p in models.items():
        hm=compute_model_entropy(p)
        hb3=fisher_results(source, source['deltaH'], hm)
        s4=fisher_results(source, source['deltaH'], hm, partial_control=source['hman'])
        stored_hb3=(t09['HB3'][name] if name in ('M1','M2') else
                     t11d['E3b_main']['HB3'] if name=='M3-main' else t11d['E3b_F4']['HB3'])
        stored_s4=(t09['S4'][name] if name in ('M1','M2') else
                    t11d['E3b_main']['S4'] if name=='M3-main' else t11d['E3b_F4']['S4'])
        for metric,result,old in [('HB3',hb3,stored_hb3),('S4',s4,stored_s4)]:
            diff=abs(result['pooled']['rho_pooled']-old['pooled']['rho_pooled'])
            if diff>tol:
                raise RuntimeError(f'T12_GATE1_{metric}_REPLAY_FAIL={name}:{diff}')
        primary[name]={'HB3':hb3,'S4':s4}
    return {'status':'PASS','point_replay':checks,'E7':replay,'HB3_S4_analytic':primary,
            'uncertainty_warning':'Five independent PSGs; DL CI descriptive, not proof of model mechanism.'}


def scorer_resample_null(a: dict, *, n_rep=R, seed=SEED):
    """Two independent 12-column bootstrap samples from frozen manual scorer panel.

    Both sessions must have >=10 valid votes at selected epoch. Session 1
    defines unique majority/S7/S10; session 2 does NOT redefine majority.
    """
    vm=np.asarray(a['vm']); au=np.asarray(a['auto']); n=len(au)
    if vm.shape!=(n,12):
        raise ValueError('T12_X2_VOTES_SHAPE')
    rng=np.random.default_rng(seed)
    names=['S7','S10']
    draws={key:{'delta_f':np.full(n_rep,np.nan), 'delta_g':np.full(n_rep,np.nan),
                'n':np.zeros(n_rep,dtype=int)} for key in names}
    ar=np.arange(n)
    for r in range(n_rep):
        ai=rng.integers(0,12,size=12)
        bi=rng.integers(0,12,size=12)
        s1=vm[:,ai];s2=vm[:,bi]
        cnt1=np.stack([(s1==stage).sum(1) for stage in range(5)],axis=1)
        cnt2=np.stack([(s2==stage).sum(1) for stage in range(5)],axis=1)
        n1=cnt1.sum(1);n2=cnt2.sum(1)
        top=cnt1.max(1);maj=cnt1.argmax(1)
        unique=(cnt1==top[:,None]).sum(1)==1
        eligible=(n1>=10)&(n2>=10)&unique&(maj!=au)
        f=cnt2[ar,au]/np.maximum(n2,1)-cnt1[ar,au]/np.maximum(n1,1)
        g=cnt2[ar,maj]/np.maximum(n2,1)-cnt1[ar,maj]/np.maximum(n1,1)
        for threshold,label in [(7,'S7'),(10,'S10')]:
            mask=eligible&(top>=threshold)
            q=draws[label]
            q['n'][r]=int(mask.sum())
            if mask.any():
                q['delta_f'][r]=float(f[mask].mean())
                q['delta_g'][r]=float(g[mask].mean())
    result={'method':'independent_with_replacement_scorer_columns_A_and_B',
            'seed':seed,'R':n_rep,
            'eligibility':'both pseudo-sessions have >=10 valid votes; session1 defines S7* or S10*',
            'observed_cohort':n,'n_scorers':12}
    for key,mask in [('S7',a['s7']),('S10',a['s10'])]:
        q=draws[key];valid=np.isfinite(q['delta_f'])&np.isfinite(q['delta_g'])
        if valid.sum()<.95*n_rep:
            raise RuntimeError('T12_X2_INSUFFICIENT_VALID_REPLICATES='+key)
        obsf=float(a['df'][mask].mean());obsg=float(a['dg'][mask].mean())
        fs=q['delta_f'][valid];gs=q['delta_g'][valid]
        nvalid=len(fs)
        result[key]={'n_observed':public_count(int(mask.sum())),
                     'mean_n_null':float(q['n'].mean()),
                     'delta_f':{'observed':obsf,'mean':float(fs.mean()),
                                'q975':float(np.quantile(fs,.975)), 'q999':float(np.quantile(fs,.999)),
                                'p_sim_greater':float((np.sum(fs>=obsf)+1)/(nvalid+1))},
                     'delta_g':{'observed':obsg,'mean':float(gs.mean()),
                                'q025':float(np.quantile(gs,.025)), 'q001':float(np.quantile(gs,.001)),
                                'q975':float(np.quantile(gs,.975)), 'q999':float(np.quantile(gs,.999)),
                                'p_sim_less':float((np.sum(gs<=obsg)+1)/(nvalid+1))},
                     'n_valid_replicates':nvalid}
    return result,draws


def robust_spread(values):
    arr=np.asarray([float(v) for v in values if _finite(v)],float)
    if len(arr)<2:
        return {'n':public_count(len(arr)), 'SD':None, 'IQR':None, 'MAD':None}
    med=np.median(arr)
    return {'n':public_count(len(arr)), 'SD':float(np.std(arr,ddof=1)),
            'IQR':float(np.quantile(arr,.75)-np.quantile(arr,.25)),
            'MAD':float(np.median(np.abs(arr-med)))}


def x3(e6:dict, *, tol=1e-6):
    """Use exact stored T11 E6 full-timeline sleep metrics, no EDF replay or change."""
    raw=e6['per_psg']
    if len(raw)!=5:raise RuntimeError('T12_X3_EXPECT_FIVE_PSG')
    detail=[];summary=[];latency={}
    for j,(psg,rec) in enumerate(sorted(raw.items()),start=1):
        if len(rec['per_scorer'])!=12:
            raise RuntimeError('T12_X3_EXPECT_12_SCORERS_PER_PSG')
        for metric in METRICS:
            man=[row['manual'][metric] for row in rec['per_scorer']]
            semi=[row['semi'][metric] for row in rec['per_scorer']]
            ma,sa=robust_spread(man),robust_spread(semi)
            old=rec['summary'][metric]
            if (not _finite(old['scorer_SD_manual']) or not _finite(old['scorer_SD_semi']) or
                abs(ma['SD']-old['scorer_SD_manual'])>tol or
                abs(sa['SD']-old['scorer_SD_semi'])>tol):
                raise RuntimeError('T12_GATE3_E6_SD_NOT_REPLAYED='+psg+'/'+metric)
            medDs=[row['D'][metric] for row in rec['per_scorer'] if _finite(row['D'][metric])]
            medianD=float(np.median(medDs)) if medDs else None
            if _finite(old['median_D']) and abs(medianD-old['median_D'])>tol:
                raise RuntimeError('T12_X3_MEDIAN_D_NOT_REPLAYED='+psg+'/'+metric)
            detail.append({'PSG':f'PSG_{j}','Metric':metric,'Mean_manual':old['mean_manual'],
                           'Mean_semi':old['mean_semi'],'Auto':old['auto'],
                           'SD_manual':ma['SD'],'SD_semi':sa['SD'],
                           'IQR_manual':ma['IQR'],'IQR_semi':sa['IQR'],
                           'MAD_manual':ma['MAD'],'MAD_semi':sa['MAD'],'Median_D':medianD})
    for metric in METRICS:
        sel=[row for row in detail if row['Metric']==metric]
        def cnt(kind):return int(sum(q[kind+'_semi']<q[kind+'_manual'] for q in sel))
        def ratios(kind):
            return [q[kind+'_semi']/q[kind+'_manual'] for q in sel if q[kind+'_manual']!=0]
        sd_ratio=ratios('SD');iqr_ratio=ratios('IQR')
        row={'Metric':metric,
             'PSG_SD_down':public_count(cnt('SD')),
             'PSG_IQR_down':public_count(cnt('IQR')),
             'PSG_MAD_down':public_count(cnt('MAD')),
             'Median_SD_ratio':float(np.median(sd_ratio)) if sd_ratio else None,
             'Median_IQR_ratio':float(np.median(iqr_ratio)) if iqr_ratio else None,
             'n_PSG_IQR_ratio_evaluable':public_count(len(iqr_ratio)),
             'n_PSG_IQR_zero_denominator':public_count(len(sel)-len(iqr_ratio)),
             'PSG_median_D_negative':public_count(int(sum(q['Median_D']<0 for q in sel if q['Median_D'] is not None)))}
        summary.append(row)
        if metric in ('REM_latency_min','sleep_latency_min'):
            latency[metric]=[{'PSG':r['PSG'],'SD_manual':r['SD_manual'],'SD_semi':r['SD_semi']} for r in sel]
    rem_median_man=float(np.median([r['SD_manual'] for r in detail if r['Metric']=='REM_latency_min']))
    rem_median_semi=float(np.median([r['SD_semi'] for r in detail if r['Metric']=='REM_latency_min']))
    return {'status':'PASS','metrics':len(METRICS),'n_PSG':5,
            'latency_SD_pairs':latency,
            'REM_latency_median_SD_manual':rem_median_man,
            'REM_latency_median_SD_semi':rem_median_semi,
            'reported_3p9_to_19p4_median_verified':
                abs(rem_median_man-3.9)<.051 and abs(rem_median_semi-19.4)<.051,
            'warning':'E6 valid-annotation denominator; 5 PSG only; SD IQR MAD are descriptive'},detail,summary


def _scorer_ha4(a:dict, t07:dict, tol=1e-8):
    """Replay frozen paired T07 HA4 κ definitions, including scorer-valid masks."""
    z={'included':np.ones(a['n'],bool),'V_man':a['vm'],'V_semi':a['vs'],'a':a['auto']}
    got=_ha4(z)['scorers']
    original=t07['HA4']['scorers']
    if len(got)!=12 or len(original)!=12:
        raise RuntimeError('T12_HA4_SCORER_COUNT')
    for g,o in zip(got,original):
        for key in ('kappa_auto_man','kappa_auto_semi','kappa_loo_man','kappa_loo_semi'):
            if abs(g[key]-o[key])>tol:
                raise RuntimeError('T12_HA4_REPLAY_CHANGED='+str(g['scorer'])+'/'+key)
    return got


def exact_spearman_permutation(x,y):
    """Exhaustive *distribution* via exact integer DP over permutation assignments.

    Computes all 12! assignments without Monte Carlo or asymptotic p-values.
    Rank2-centered scores are integers even with average-rank ties. Counts all
    permutations of distinct scorer labels, including permutations of ties.
    """
    x=np.asarray(x,float);y=np.asarray(y,float)
    n=len(x)
    if len(y)!=n or n!=12 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('T12_X4_EXPECT_12_FINITE')
    rx=np.rint(rankdata(x)*2-(n+1)).astype(int)
    ry=np.rint(rankdata(y)*2-(n+1)).astype(int)
    if np.linalg.norm(rx)==0 or np.linalg.norm(ry)==0:
        return {'rho':None,'p_exact':None,'status':'CONSTANT_INPUT'}
    obs=int(rx@ry)
    # Number of ways to assign each unused y column. DP keyed by used bitmask.
    # For tied y values, combine states by multiplicity without approximation.
    counter=Counter(map(int,ry))
    vals=tuple(sorted(counter)); mult=tuple(counter[v] for v in vals)
    @lru_cache(None)
    def counts(state):
        # returns the exact distribution of remaining scores for remaining x rows
        i=sum(state)
        if i==n:return {0:1}
        dist=defaultdict(int)
        for k,v in enumerate(vals):
            remaining=mult[k]-state[k]
            if remaining<=0:continue
            nxt=list(state);nxt[k]+=1
            for sub,ways in counts(tuple(nxt)).items():
                dist[sub+int(rx[i])*v]+=ways*remaining
        return dict(dist)
    dist=counts(tuple(0 for _ in vals))
    denominator=math.factorial(n)
    if sum(dist.values())!=denominator:
        raise RuntimeError('T12_X4_PERMUTATION_CONSERVATION')
    tail=sum(v for score,v in dist.items() if abs(score)>=abs(obs))
    return {'rho':float(np.corrcoef(rankdata(x),rankdata(y))[0,1]),
            'p_exact':tail/denominator,'permutations':denominator,
            'tail_permutations':public_count(tail),'status':'EXACT_TWO_SIDED_ABSOLUTE_RANK_COVARIANCE'}


def x4(a:dict, t07:dict, e2:dict):
    kappas=_scorer_ha4(a,t07)
    acceptance=e2['all_manual_disagree']['scorers']
    if len(acceptance)!=12:
        raise RuntimeError('T12_X4_E2_SCORERS_MISSING')
    rows=[]
    for k,(ha,e) in enumerate(zip(kappas,acceptance),1):
        if ha['scorer']!=k or e['scorer']!=k:
            raise RuntimeError('T12_X4_SCORER_ORDER_MISMATCH')
        accept=e['acceptance']
        vm=a['vm'][:,k-1];vs=a['vs'][:,k-1]
        mask=(vm>=0)&(vs>=0)&(vm!=a['auto'])
        observed=np.mean(vs[mask]==a['auto'][mask])
        if not _finite(accept) or abs(accept-observed)>1e-10:
            raise RuntimeError('T12_X4_E2_ACCEPTANCE_REPLAY_FAIL')
        rows.append({'Scorer':k,'Acceptance':float(accept),
                     'Kappa_man_auto':ha['kappa_auto_man'],
                     'Kappa_man_LOO':ha['kappa_loo_man']})
    a_rate=np.array([r['Acceptance'] for r in rows]);
    stats={label:exact_spearman_permutation(a_rate,[row[field] for row in rows])
           for label,field in [('man_auto','Kappa_man_auto'),('man_LOO','Kappa_man_LOO')]}
    return {'n_scorers':12,'method':'exact 12! scorer-label permutations, midrank ties',
            'spearman':stats},rows


def x5(a:dict,t07:dict, *, n_boot=B):
    rows=[]
    if int(a['s7'].sum())!=494 or int(a['s10'].sum())!=146:
        raise RuntimeError('T12_X5_BASELINE_MASK_DRIFT')
    for k in range(7,13):
        mask=(~a['tie'])&(a['majority']!=a['auto'])&(a['top']>=k)
        n=int(mask.sum())
        if not n:
            entry={'threshold':k,'n':0,'delta_f':None,'delta_g':None,
                   'ci_delta_f':[None,None],'ci_delta_g':[None,None],
                   'n_psg_delta_f_positive':0,'n_psg_delta_g_negative':0,
                   'status':'NOT_ESTIMABLE'}
        else:
            df=float(a['df'][mask].mean());dg=float(a['dg'][mask].mean())
            if k==7 and (n!=494 or abs(df-t07['HA3']['estimate'])>1e-9):
                raise RuntimeError('T12_GATE4_S7_MISMATCH')
            if k==10 and (n!=146 or abs(df-t07['HA3']['S10_effect']['estimate'])>1e-9):
                raise RuntimeError('T12_GATE4_S10_MISMATCH')
            if n_boot:
                cf=ci_for_mask(a,mask,a['df'],n_boot=n_boot,seed=SEED)
                cg=ci_for_mask(a,mask,a['dg'],n_boot=n_boot,seed=SEED)
            else:cf=cg={'ci95':[None,None],'status':'SYNTHETIC_NO_BOOTSTRAP'}
            signs=[]
            for name in a['names']:
                m=mask&a['ids'].__eq__(name)
                if m.any():signs.append((float(a['df'][m].mean()),float(a['dg'][m].mean())))
            entry={'threshold':k,'n':public_count(n),'delta_f':df,'delta_g':dg,
                   'ci_delta_f':cf['ci95'],'ci_delta_g':cg['ci95'],
                   'ci_f_valid_replicates':public_count(cf.get('valid_replicates',0)),
                   'ci_g_valid_replicates':public_count(cg.get('valid_replicates',0)),
                   'n_psg_delta_f_positive':public_count(sum(v[0]>0 for v in signs)),
                   'n_psg_delta_g_negative':public_count(sum(v[1]<0 for v in signs)),
                   'n_psg_evaluable':public_count(len(signs)),
                   'status':'ESTIMABLE' if n_boot else 'SYNTHETIC_NO_BOOTSTRAP'}
        rows.append(entry)
    return {'B':n_boot,'block':10,'seed':SEED,
            'CI_method':'Frozen T11 ci_for_mask two-stage PSG/circular block, B10000',
            'thresholds':rows},rows


def x6(a:dict,t07:dict):
    from sklearn.metrics import cohen_kappa_score
    kappas=_scorer_ha4(a,t07)
    rows=[]
    for j,ha in enumerate(kappas):
        vm=a['vm'][:,j];vs=a['vs'][:,j]
        paired=(vm>=0)&(vs>=0)
        ks=float(cohen_kappa_score(vm[paired],vs[paired],labels=list(range(5))))
        rows.append({'scorer':j+1,'kappa_manual_semi':ks,
                     'kappa_manual_auto':ha['kappa_auto_man'],
                     'kappa_semi_auto':ha['kappa_auto_semi']})
    summary={}
    for metric in ('kappa_manual_semi','kappa_manual_auto','kappa_semi_auto'):
        x=np.array([r[metric] for r in rows])
        summary[metric]={'median':float(np.median(x)),'min':float(x.min()),'max':float(x.max())}
    return {'summary':summary,'scorers':rows,'n_scorers':12,
            'kappa_reference':'T07 paired scorer-mask for auto κ; manual-vs-semi same paired epochs'}
