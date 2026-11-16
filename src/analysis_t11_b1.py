"""P10-T11 Phase B1: E6 clinical, E10 LOO-PSG, E11 scorer forest data.

Post hoc. Reuses frozen T07/T09 statistical helpers and T07 EDF loader.
Does not modify frozen artifacts or train/infer models.
"""
from __future__ import annotations

from collections import Counter
import math
import numpy as np
from scipy.stats import spearmanr, wilcoxon, norm

from analysis_t11_hf1 import SEED, STAGES, redact_count, sample_indices
from audit_t06 import _majority
from compute_calibration import compute_model_entropy
from partA_t07 import _ha4, _random_effects_fisher, _exact_signed_rank
from partB_t09 import partial_spearman

METRICS = ('TST_min','SE_percent','sleep_latency_min','WASO_min','REM_latency_min',
           'W_min','N1_min','N2_min','N3_min','REM_min',
           'N1_pct_TST','N2_pct_TST','N3_pct_TST','REM_pct_TST')
EPOCH_MIN = 0.5
BOOT = 10_000
BLOCK = 10


def sleep_metrics(y: np.ndarray) -> dict:
    """Full original 30-s timeline. Invalid (-1) epochs are excluded from durations.

    Sleep/REM latency retain the original PSG clock; invalid epochs are not
    collapsed. WASO is valid wake after the first sleep epoch to recording end.
    SE denominator is observed valid scoring duration (not time in bed).
    """
    z = np.asarray(y)
    if z.ndim != 1 or z.size == 0 or not np.isin(z, [-1,0,1,2,3,4]).all():
        raise ValueError('E6_INVALID_LABEL_VECTOR')
    valid = z >= 0
    n = int(valid.sum())
    if n == 0:
        raise ValueError('E6_NO_VALID_EPOCHS')
    counts = np.bincount(z[valid].astype(int),minlength=5)
    sleep_idx = np.flatnonzero(z>0)
    first = int(sleep_idx[0]) if len(sleep_idx) else None
    rem = np.flatnonzero(z==4)
    first_rem = int(rem[0]) if len(rem) else None
    tst = float(counts[1:].sum()*EPOCH_MIN)
    stage_minutes = counts.astype(float)*EPOCH_MIN
    out = {
        'n_total_epochs':int(len(z)), 'n_valid_epochs':n,
        'n_invalid_epochs':int((~valid).sum()),
        'valid_duration_min':n*EPOCH_MIN,
        'TST_min':tst,
        'SE_percent':float(100.0*counts[1:].sum()/n),
        'sleep_latency_min':float(first*EPOCH_MIN) if first is not None else None,
        'WASO_min':float(np.sum(z[first+1:]==0)*EPOCH_MIN) if first is not None else None,
        'REM_latency_min':float((first_rem-first)*EPOCH_MIN)
                          if (first is not None and first_rem is not None) else None,
    }
    for k,label in enumerate(STAGES):
        out[label+'_min']=float(stage_minutes[k])
        if k:
            out[label+'_pct_TST']=float(100.0*stage_minutes[k]/tst) if tst>0 else None
    if abs(sum(out[stage+'_min'] for stage in STAGES)-out['valid_duration_min'])>1e-9:
        raise RuntimeError('G5_E6_STAGE_DURATION_CONSERVATION_FAILED')
    if abs(sum(out[stage+'_min'] for stage in STAGES[1:])-tst)>1e-9:
        raise RuntimeError('G5_E6_TST_RECONSTRUCTION_FAILED')
    if abs(out['SE_percent'] - 100*tst/out['valid_duration_min'])>1e-9:
        raise RuntimeError('G5_E6_SE_RECONSTRUCTION_FAILED')
    return out


def _masked_mean(vals):
    arr=np.asarray([x for x in vals if x is not None and np.isfinite(x)],float)
    return float(np.mean(arr)) if arr.size else None


def _masked_sd(vals):
    arr=np.asarray([x for x in vals if x is not None and np.isfinite(x)],float)
    return float(np.std(arr,ddof=1)) if len(arr)>=2 else None


def e6_clinical(records: list[dict], analytic: dict) -> dict:
    """Full EDF epochs, validated against every retained T07 analytic epoch."""
    if len(records)!=5:
        raise ValueError('E6_EXPECTED_FIVE_PSG')
    by_psg={}
    all_d={k:[] for k in METRICS}
    max_replay_difference=0
    total_invalid=Counter()
    for r in records:
        name=str(r['name'])
        if name not in analytic['lookup']:
            raise RuntimeError('E6_PSG_NAME_MISMATCH='+name)
        vm=np.asarray(r['V_man'])
        vs=np.asarray(r['V_semi'])
        auto=np.asarray(r['a'])
        if vm.ndim!=2 or vs.shape!=vm.shape or vm.shape[1]!=12 or auto.shape!=(len(vm),):
            raise ValueError('E6_FULL_EDF_SHAPES_BAD='+name)
        loc=analytic['lookup'][name]
        epoch=analytic['epoch'][loc].astype(int)
        if (len(epoch)!=len(set(epoch.tolist())) or np.any(epoch<0) or
                np.any(epoch>=len(auto)) or not np.array_equal(r['epoch_idx'],np.arange(len(auto)))):
            raise RuntimeError('E6_ORIGINAL_GRID_MISMATCH='+name)
        if (not np.array_equal(vm[epoch],analytic['vm'][loc]) or
                not np.array_equal(vs[epoch],analytic['vs'][loc]) or
                not np.array_equal(auto[epoch],analytic['auto'][loc])):
            raise RuntimeError('E6_FROZEN_T07_LABEL_REPLAY_MISMATCH='+name)
        man=[sleep_metrics(vm[:,j]) for j in range(12)]
        semi=[sleep_metrics(vs[:,j]) for j in range(12)]
        automatic=sleep_metrics(auto)
        auto_tst_second=float(np.sum(np.isin(auto,[1,2,3,4]))*EPOCH_MIN)
        if abs(automatic['TST_min']-auto_tst_second)>1e-9:
            raise RuntimeError('G5_AUTO_TST_SECOND_CALCULATION_FAILED')
        total_invalid.update({'manual':sum(m['n_invalid_epochs'] for m in man),
                              'semi':sum(m['n_invalid_epochs'] for m in semi),
                              'auto':automatic['n_invalid_epochs']})
        summaries={}
        for metric in METRICS:
            manvals=[x[metric] for x in man]
            semivals=[x[metric] for x in semi]
            ma=_masked_mean(manvals);sa=_masked_mean(semivals);ref=automatic[metric]
            paired=[]
            for m,s in zip(manvals,semivals):
                if m is not None and s is not None and ref is not None:
                    paired.append(float(abs(s-ref)-abs(m-ref)))
            all_d[metric].extend(paired)
            md=float(np.median(paired)) if paired else None
            summaries[metric]={
                'scorer_SD_manual':_masked_sd(manvals),
                'scorer_SD_semi':_masked_sd(semivals),
                'n_scorers_manual':sum(x is not None for x in manvals),
                'n_scorers_semi':sum(x is not None for x in semivals),
                'mean_manual':ma,'mean_semi':sa,'auto':ref,
                'abs_mean_manual_minus_auto':abs(ma-ref) if ma is not None and ref is not None else None,
                'abs_mean_semi_minus_auto':abs(sa-ref) if sa is not None and ref is not None else None,
                'median_D':md,'n_paired':len(paired)}
        by_psg[name]={
            'n_original_epochs':int(len(auto)),
            'n_analytic_epochs':int(len(loc)),
            'invalid_counts':{'manual_12_scorers_total':redact_count(sum(m['n_invalid_epochs'] for m in man)),
                              'semi_12_scorers_total':redact_count(sum(m['n_invalid_epochs'] for m in semi)),
                              'auto':redact_count(automatic['n_invalid_epochs'])},
            'summary':summaries,
            'per_scorer':[
                {'scorer':j+1,'manual':man[j],'semi':semi[j],
                 'D':{key:(abs(semi[j][key]-automatic[key])-abs(man[j][key]-automatic[key])
                           if all(val is not None for val in (semi[j][key],man[j][key],automatic[key])) else None)
                      for key in METRICS}}
                 for j in range(12)],
            'auto':automatic}
    overall={}
    for metric,ds in all_d.items():
        vals=np.asarray(ds,dtype=float)
        if len(vals) and not np.isfinite(vals).all():
            raise RuntimeError('E6_NONFINITE_PAIRED_D='+metric)
        if vals.size and np.any(vals!=0):
            stat=wilcoxon(vals,zero_method='wilcox',method='auto',alternative='two-sided')
            p=float(stat.pvalue)
        else:
            p=1.0 if vals.size else None
        count_improved=0;count_available=0
        for record in by_psg.values():
            e=record['summary'][metric]
            if e['abs_mean_manual_minus_auto'] is not None and e['abs_mean_semi_minus_auto'] is not None:
                count_available+=1
                count_improved += int(e['abs_mean_semi_minus_auto'] < e['abs_mean_manual_minus_auto'])
        med_psg=[record['summary'][metric]['median_D'] for record in by_psg.values()]
        overall[metric]={'n_pairs':int(len(vals)),
                         'mean_D':float(np.mean(vals)) if len(vals) else None,
                         'median_D':float(np.median(vals)) if len(vals) else None,
                         'wilcoxon_p_descriptive':p,
                         'n_psg_mean_closer_to_auto':count_improved,
                         'n_psg_evaluable_mean':count_available,
                         'n_psg_median_D_negative':sum(d is not None and d<0 for d in med_psg),
                         'n_psg_evaluable_median':sum(d is not None for d in med_psg)}
    if any(record['n_analytic_epochs']<1 for record in by_psg.values()):
        raise RuntimeError('E6_MISSING_PSG_ANALYTIC_LABELS')
    return {'status':'G5_INTERNAL_CONSISTENCY_PASS','n_psg':5,'expected_scorer_pairs':60,
            'n_analytic_epochs':analytic['n'],
            'original_epoch_count':int(sum(r['n_original_epochs'] for r in by_psg.values())),
            'epochs_vs_T07_verified':True,
            'epoch_sec':30,
            'latency_reference':'original PSG start (not compressed after invalid exclusion)',
            'WASO_definition':'valid W epochs strictly after first sleep through recording end',
            'sleep_efficiency_denominator':'valid annotated duration (not lights-off time-in-bed)',
            'REM_latency_reference':'first sleep epoch to first REM epoch',
            'pairwise_test_warning':'Wilcoxon scorer-by-PSG pairs are NOT independent; 5 PSG clusters only',
            'per_psg':by_psg,'pooled':overall,
            'small_cell_counts_redacted_in_reports':True}


def _ha4_from_subset(a:dict, select:np.ndarray) -> dict:
    sub={'included':np.ones(int(select.sum()),bool),
         'V_man':a['vm'][select], 'V_semi':a['vs'][select], 'a':a['auto'][select]}
    return _ha4(sub)


def dl_fisher(rows:list[dict]) -> dict:
    """The frozen T07 DerSimonian-Laird/Fisher-z formula, generalized to 4 PSG."""
    rho=np.array([r['rho'] for r in rows],float)
    ns=np.array([r['n'] for r in rows],float)
    k=len(rows)
    if k<2 or not np.isfinite(rho).all() or np.any(ns<=3):
        raise ValueError('E10_FISHER_INPUT_INVALID')
    z=np.arctanh(np.clip(rho,-0.9999999,0.9999999))
    vi=1.0/(ns-3)
    wi=1/vi
    m=np.sum(wi*z)/wi.sum()
    Q=float(np.sum(wi*(z-m)**2))
    C=float(wi.sum()-np.sum(wi*wi)/wi.sum())
    tau2=float(max(0.0,(Q-(k-1))/C)) if C>0 else 0.0
    wre=1/(vi+tau2)
    est=float(np.sum(wre*z)/sum(wre))
    se=float(np.sqrt(1/sum(wre)))
    return {'rho_pooled':float(np.tanh(est)),
            'ci95':[float(np.tanh(est-1.96*se)),float(np.tanh(est+1.96*se))],
            'p_raw':float(min(1,2*norm.sf(abs(est/se)))),
            'Q':Q,'tau2':tau2,'n_psg':k,'method':'DerSimonian-Laird_Fisher_z'}


def correlation_rows(a:dict, hm:np.ndarray, partial=False, exclude:str|None=None) -> list[dict]:
    x=a['hman']-a['hsemi']
    rows=[]
    for name in a['names']:
        if name==exclude:
            continue
        ix=a['lookup'][name]
        rho=(partial_spearman(x[ix],hm[ix],a['hman'][ix]) if partial else
             float(spearmanr(x[ix],hm[ix]).statistic))
        if not np.isfinite(rho):
            raise RuntimeError('E10_UNDEFINED_CORRELATION='+name)
        rows.append({'psg':name,'rho':float(rho),'n':int(len(ix))})
    return rows


def e10_jackknife(a:dict,t07:dict,t09:dict,p_m2:np.ndarray) -> dict:
    hm=compute_model_entropy(p_m2)
    if hm.shape!=(a['n'],):
        raise RuntimeError('E10_MODEL_ENTROPY_SHAPE_BAD')
    # Replay frozen T09 full-sample HB3 and S4 before jackknife.
    baseline={}
    for key,partial in [('HB3_M2',False),('S4_M2',True)]:
        rows=correlation_rows(a,hm,partial)
        replay=_random_effects_fisher(rows)['rho_pooled']
        frozen=float(t09['S4' if partial else 'HB3']['M2']['pooled']['rho_pooled'])
        if abs(replay-frozen)>1e-9:
            raise RuntimeError('E10_T09_FROZEN_REPLAY_MISMATCH='+key+':'+str(abs(replay-frozen)))
        baseline[key]={'replayed':float(replay),'frozen':frozen}
    ha4_base=_ha4_from_subset(a,np.ones(a['n'],bool))['hodges_lehmann']
    frozen_ha4=float(t07['HA4']['hodges_lehmann'])
    if abs(ha4_base-frozen_ha4)>1e-9:
        raise RuntimeError('E10_T07_HA4_FROZEN_REPLAY_MISMATCH')
    baseline['HA4_HL']={'replayed':ha4_base,'frozen':frozen_ha4}
    observed={
        'HA1':float(np.mean(a['hsemi']-a['hman'])),
        'HA2':None,
        'HA3':float(np.mean(a['df'][a['s7']])),
        'S2':float(np.mean(a['dg'][a['s7']])),
        'HA4_HL':ha4_base,
        'HB3_M2':baseline['HB3_M2']['replayed'],
        'S4_M2':baseline['S4_M2']['replayed']}
    thr=np.asarray(t07['HA2']['thresholds'],float)
    if not np.allclose(a['thresholds'],thr,atol=1e-9,rtol=0):
        raise RuntimeError('E10_FROZEN_TERTILE_THRESHOLDS_DRIFT')
    observed['HA2']=float(a['df'][a['tert']==2].mean()-a['df'][a['tert']==0].mean())
    references={'HA1':t07['HA1']['estimate'],'HA2':t07['HA2']['estimate'],
                'HA3':t07['HA3']['estimate'],'S2':t07['S2']['mean_delta_g_S7']['estimate']}
    for key,expected in references.items():
        if abs(observed[key]-float(expected))>1e-9:
            raise RuntimeError('E10_T07_FROZEN_REPLAY_MISMATCH='+key)
    entries={}
    for missing in a['names']:
        use=a['ids']!=missing
        if not np.any(use & a['s7']):
            raise RuntimeError('E10_JACKKNIFE_S7_EMPTY='+missing)
        low=use&(a['tert']==0)
        high=use&(a['tert']==2)
        if not low.any() or not high.any():
            raise RuntimeError('E10_JACKKNIFE_TERTILE_EMPTY='+missing)
        ha4=_ha4_from_subset(a,use)
        entries[missing]={
            'n_epochs':int(use.sum()),'S7':int(np.sum(use&a['s7'])),
            'HA1':float(np.mean((a['hsemi']-a['hman'])[use])),
            'HA2':float(np.mean(a['df'][high])-np.mean(a['df'][low])),
            'HA3':float(np.mean(a['df'][use&a['s7']])),
            'S2':float(np.mean(a['dg'][use&a['s7']])),
            'HA4_HL':float(ha4['hodges_lehmann']),
            'HB3_M2':float(dl_fisher(correlation_rows(a,hm,False,missing))['rho_pooled']),
            'S4_M2':float(dl_fisher(correlation_rows(a,hm,True,missing))['rho_pooled'])}
    summary={}
    for key,value in observed.items():
        vals=np.array([entries[n][key] for n in a['names']],float)
        sign_changes=bool(np.any(vals*value<0)) if value != 0 else bool(np.any(vals!=0))
        summary[key]={'full_estimate':value,'jackknife_min':float(vals.min()),
                      'jackknife_max':float(vals.max()),
                      'sign_reversal_vs_full':sign_changes,
                      'n_leave_one_psg_out':5}
    return {'status':'FROZEN_REPLAY_PASS','baseline_replay':baseline,'per_omitted_psg':entries,
            'summary':summary,'fixed_tertile_thresholds':thr.tolist(),
            'statistical_warning':'Only 5 PSG; jackknife is descriptive stability, not independent validation'}


def kappa_count(c:np.ndarray) -> np.ndarray:
    """Kappa for count matrices of shape (...,5,5), labels frozen 0:4."""
    x=np.asarray(c,dtype=float)
    if x.shape[-2:]!=(5,5):
        raise ValueError('E11_KAPPA_COUNT_SHAPE')
    den=x.sum(axis=(-2,-1))
    po=np.trace(x,axis1=-2,axis2=-1)/np.maximum(den,1)
    pe=np.sum(x.sum(axis=-1)*x.sum(axis=-2),axis=-1)/np.maximum(den*den,1)
    out=np.divide(po-pe,1-pe,out=np.full_like(po,np.nan),where=(den>0)&(1-pe>1e-14))
    return out


def e11_codes(a:dict) -> np.ndarray:
    """One integer per epoch, metric and scorer, indexing 4*12*5*5 cells."""
    n=a['n']; vm=a['vm']; vs=a['vs']; auto=a['auto']
    coded=np.full((n,4,12),-1,dtype=np.int16)
    for scorer in range(12):
        paired=(vm[:,scorer]>=0)&(vs[:,scorer]>=0)
        loo,tie,_=_majority(np.delete(vm,scorer,axis=1).T)
        valid_loo=paired & (~tie)
        candidates=((auto,vm[:,scorer],paired),
                    (auto,vs[:,scorer],paired),
                    (loo,vm[:,scorer],valid_loo),
                    (loo,vs[:,scorer],valid_loo))
        for k,(truth,pred,valid) in enumerate(candidates):
            coded[valid,k,scorer]=(k*12+scorer)*25+truth[valid].astype(np.int16)*5+pred[valid].astype(np.int16)
    return coded


def block_tensors(a:dict,coded:np.ndarray,block:int=BLOCK) -> list[tuple[np.ndarray,np.ndarray]]:
    """Precompute circular block sufficient statistics on original PSG epoch grids."""
    if coded.shape!=(a['n'],4,12) or block<1:
        raise ValueError('E11_BLOCK_CODES_SHAPE')
    out=[]
    for grid in a['timelines']:
        N=len(grid)
        dense=np.zeros((N,4*12*25),dtype=np.uint8)
        valid=grid>=0
        rows=np.flatnonzero(valid)
        for row,epoch in zip(rows,grid[valid]):
            indices=coded[int(epoch)].ravel()
            dense[row,indices[indices>=0]]=1
        extended=np.concatenate([dense,dense[:block-1]],axis=0).astype(np.int32)
        pre=np.concatenate([np.zeros((1,1200),np.int32),np.cumsum(extended,axis=0,dtype=np.int32)],axis=0)
        full=(pre[block:]-pre[:-block]).astype(np.uint16,copy=False)
        if full.shape!=(N,1200):
            raise RuntimeError('E11_BLOCK_MATRIX_BAD')
        out.append((full,dense))
    return out


def sample_e11_counts(tensors:list[tuple[np.ndarray,np.ndarray]],rng:np.random.Generator,block:int=BLOCK) -> np.ndarray:
    counts=np.zeros(1200,dtype=np.int64)
    for j in rng.integers(0,len(tensors),size=len(tensors)):
        full,dense=tensors[int(j)];n=len(full)
        starts=rng.integers(0,n,size=math.ceil(n/block))
        if len(starts)>1:
            counts+=full[starts[:-1]].sum(axis=0,dtype=np.int64)
        last_len=n-(len(starts)-1)*block
        remaining=(np.arange(last_len)+int(starts[-1]))%n
        counts+=dense[remaining].sum(axis=0,dtype=np.int64)
    return counts.reshape(4,12,5,5)


def e11_forest(a:dict,t07:dict,*,n_boot:int=BOOT,seed:int=SEED) -> dict:
    if n_boot<1:
        raise ValueError('E11_B_INVALID')
    base=_ha4_from_subset(a,np.ones(a['n'],bool))
    expected=np.asarray(t07['HA4']['d_values'],float)
    observed=np.asarray(base['d_values'],float)
    if np.max(np.abs(expected-observed))>1e-9:
        raise RuntimeError('E11_FROZEN_HA4_SCORER_DELTAS_MISMATCH')
    point=np.array([
        [row['kappa_auto_semi']-row['kappa_auto_man'] for row in base['scorers']],
        [row['kappa_loo_semi']-row['kappa_loo_man'] for row in base['scorers']]
    ],dtype=float)
    draws=np.full((n_boot,3,12),np.nan,dtype=np.float64)
    coded=e11_codes(a)
    tensors=block_tensors(a,coded,BLOCK)
    rng=np.random.default_rng(seed)
    for b in range(n_boot):
        conf=sample_e11_counts(tensors,rng,BLOCK)
        kappas=kappa_count(conf)
        da=kappas[1]-kappas[0]
        dl=kappas[3]-kappas[2]
        draws[b,0]=da
        draws[b,1]=dl
        draws[b,2]=da-dl
    rows=[]
    for j in range(12):
        row={'scorer':j+1}
        for i,key in enumerate(('delta_kappa_auto','delta_kappa_LOO','D')):
            val=(point[0,j] if i==0 else point[1,j] if i==1 else observed[j])
            valid=draws[:,i,j];valid=valid[np.isfinite(valid)]
            if len(valid)<int(0.95*n_boot):
                raise RuntimeError(f'E11_LOW_VALID_BOOTSTRAP={j+1}:{key}:{len(valid)}/{n_boot}')
            row[key]=float(val)
            row[key+'_ci95']=[float(v) for v in np.quantile(valid,[.025,.975])]
            row[key+'_valid_replicates']=int(len(valid))
        rows.append(row)
    if max(abs(row['D']-(row['delta_kappa_auto']-row['delta_kappa_LOO'])) for row in rows)>1e-10:
        raise RuntimeError('E11_D_CONSERVATION_FAILED')
    return {'status':'FROZEN_HA4_REPLAY_PASS',
            'method':'two-stage PSG bootstrap with circular original 30-s epoch blocks; 10 epochs',
            'seed':seed,'B':n_boot,'block':BLOCK,
            'n_scorers':12,'scorers':rows,
            'warning':'PSG cluster resampling with only 5 PSG; CI is exploratory'}
