"""P10-T11 B2 post hoc YASA M3 and E7/E8-M3. No training and no source writes."""
from __future__ import annotations
import math
import re
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score
from analysis_t11_hf1 import B, SEED, STAGES, ci_for_mask, redact_count
from audit_t06 import _majority
from compute_calibration import compute_model_entropy
from partA_t07 import _random_effects_fisher
from partB_t09 import (fisher_results, partial_spearman, baseline_features,
                       _logistic_unpenalized, _bootstrap_ci_stat)

YASA_VERSION = '0.8.1'
HUMAN_KAPPA_RANGE = (0.727, 0.877)


def _canon(label: str) -> str:
    return re.sub(r'[^a-z0-9]', '', label.casefold())


def resolve_channels(labels: list[str]) -> dict:
    """Strict Director montage priority. Never silently substitute different montages."""
    normalized = [_canon(x) for x in labels]
    if len(set(labels)) != len(labels):
        raise ValueError('B2_DUPLICATE_CHANNEL_NAMES')
    def matched(pattern):
        return [labels[i] for i,k in enumerate(normalized) if re.fullmatch(pattern,k)]
    eeg = matched(r'(?:eeg)?c4m1')
    eeg_source = 'C4-M1'
    if not eeg:
        eeg = matched(r'(?:eeg)?c3m2')
        eeg_source = 'C3-M2'
    eog = matched(r'(?:eog)?e1m2')
    emg = [labels[i] for i,k in enumerate(normalized)
           if ('chin' in k and ('emg' in k or k.startswith('chin')))]
    if len(eeg)!=1 or len(eog)!=1 or len(emg)!=1:
        raise ValueError('B2_REQUIRED_MONTAGE_MISSING_OR_AMBIGUOUS;'
                         f'EEG={eeg};EOG={eog};CHIN_EMG={emg};'
                         'REPORT_CHANNEL_LABELS_TO_DIRECTOR')
    if len({eeg[0],eog[0],emg[0]})!=3:
        raise ValueError('B2_CHANNEL_DUPLICATE_MODALITIES')
    return {'eeg':eeg[0], 'eog':eog[0], 'emg':emg[0], 'eeg_montage':eeg_source}


def map_yasa_probabilities(hypno, n_full: int) -> np.ndarray:
    """YASA 0.8.1: Hypnogram.proba; column R is mapped to internal REM."""
    frame = getattr(hypno, 'proba', None)
    if frame is None or not hasattr(frame,'columns'):
        raise ValueError('B2_YASA_HYPNOGRAM_PROBA_UNAVAILABLE')
    columns = [str(v) for v in frame.columns]
    candidate = [('W','N1','N2','N3','R'), ('W','N1','N2','N3','REM'),
                 ('WAKE','N1','N2','N3','REM'), ('WAKE','N1','N2','N3','R')]
    chosen = next((c for c in candidate if len(columns)==5 and set(columns)==set(c)), None)
    if chosen is None:
        raise ValueError(f'B2_YASA_UNSUPPORTED_PROBA_COLUMNS={columns}')
    p = np.asarray(frame.loc[:,list(chosen)],dtype=np.float64)
    if (p.shape!=(n_full,5) or not np.isfinite(p).all() or
        np.min(p)<-1e-7 or np.max(p)>1+1e-7 or
        np.max(np.abs(p.sum(axis=1)-1))>1e-5):
        raise ValueError('B2_YASA_PROBABILITIES_BAD_SHAPE_OR_NORMALIZATION')
    if np.any(p<0):
        raise ValueError('B2_YASA_NEGATIVE_PROBABILITY_NOT_ALLOWED')
    return p


def inference_yasa(psg_paths: dict[str,Path], a:dict) -> tuple[np.ndarray,list[dict]]:
    import mne
    import yasa
    if str(yasa.__version__)!=YASA_VERSION:
        raise RuntimeError(f'B2_YASA_VERSION_NOT_PINNED={yasa.__version__}')
    collected=np.empty((a['n'],5),np.float64)
    info=[]
    for name in a['names']:
        src=psg_paths[name]
        raw=mne.io.read_raw_edf(str(src), preload=False, verbose='ERROR', infer_types=False,
                                 stim_channel=None)
        channels=resolve_channels(list(raw.ch_names))
        n_full=int(math.floor(raw.n_times/float(raw.info['sfreq'])/30.0+1e-9))
        expected=int(len(a['timelines'][a['names'].index(name)]))
        if n_full!=expected:
            raise RuntimeError(f'B2_MNE_T07_ORIGINAL_GRID_MISMATCH={name};MNE={n_full};T07={expected}')
        selected=[channels['eeg'],channels['eog'],channels['emg']]
        raw.pick(selected).load_data(verbose='ERROR')
        raw.set_channel_types({selected[0]:'eeg',selected[1]:'eog',selected[2]:'emg'},verbose='ERROR')
        scoring=yasa.SleepStaging(raw,eeg_name=selected[0],eog_name=selected[1],emg_name=selected[2])
        hyp=scoring.predict()
        allp=map_yasa_probabilities(hyp,n_full)
        position=a['lookup'][name]
        orig_indices=a['epoch'][position].astype(int)
        if (np.any(orig_indices<0) or np.any(orig_indices>=n_full) or
                len(set(orig_indices.tolist()))!=len(orig_indices)):
            raise RuntimeError('B2_ORIGINAL_EPOCH_INDICES_INVALID='+name)
        collected[position]=allp[orig_indices]
        info.append({'psg_id': 'PSG_'+str(a['names'].index(name)+1),
                     'channels': channels,'n_original_epochs':n_full,
                     'n_analytic_epochs':int(len(position)),
                     'epoch_alignment_error_s':0.0,
                     'mne_input_rate_hz':float(raw.info['sfreq']),
                     'preprocessing':'MNE EDF physical scaling only; YASA internal processing'})
        del raw,scoring,hyp,allp
    if not np.isfinite(collected).all() or np.max(np.abs(collected.sum(1)-1))>1e-5:
        raise RuntimeError('B2_G6_PROBABILITY_SUM_OR_FINITE_FAIL')
    return collected,info


def _adapter(a:dict,source:dict) -> dict:
    """Expose T09 frozen statistical-helper input schema without altering its code."""
    assert source['n']==a['n']
    if not np.array_equal(source['v']['epoch_idx'],a['epoch']) or not np.array_equal(source['v']['psg_id'].astype(str),a['ids']):
        raise RuntimeError('B2_T09_ALIGNMENT_DIFFERENT')
    if not np.array_equal(source['majority'],a['majority']) or not np.array_equal(source['s7'],a['s7']):
        raise RuntimeError('B2_T09_S7_OR_MAJORITY_MISMATCH')
    return source


def _model_corr(source:dict,p:np.ndarray) -> dict:
    h=compute_model_entropy(p)
    return {
        'HB3':fisher_results(source,source['deltaH'],h),
        'S4':fisher_results(source,source['deltaH'],h,partial_control=source['hman']),
        'rho_Hmodel_Hman':fisher_results(source,source['hman'],h),
    }


def m3_hb1(source:dict,p:np.ndarray,baseline_scores:np.ndarray,frozen_auroc:float,
           *,n_boot:int=B) -> dict:
    y=np.asarray(source['ambiguous']).astype(np.int8)
    h=compute_model_entropy(p)
    base=baseline_features(source['majority'],source['transition'])
    if baseline_scores.shape!=(len(y),):
        raise ValueError('B2_BASELINE_OOF_SHAPE_BAD')
    auc_base=float(roc_auc_score(y,baseline_scores))
    if abs(auc_base-frozen_auroc)>1e-9:
        raise RuntimeError('B2_T09_FROZEN_HB1_BASELINE_AUROC_MISMATCH')
    out=np.full(len(y),np.nan)
    folds=[]
    groups=[np.flatnonzero(source['v']['psg_id']==name) for name in source['psg_names']]
    for j,hold in enumerate(groups):
        tr=np.concatenate([idx for k,idx in enumerate(groups) if k!=j])
        if np.intersect1d(tr,hold).size or len(set(y[tr]))<2:
            raise RuntimeError('B2_HB1_LOPO_DISJOINT_OR_CLASS_FAIL')
        feats=np.column_stack([base,h])
        model=_logistic_unpenalized()
        model.fit(feats[tr],y[tr]);out[hold]=model.predict_proba(feats[hold])[:,1]
        folds.append({'heldout_psg':'PSG_'+str(j+1),'n_test':int(len(hold)), 'no_overlap':True})
    if not np.isfinite(out).all():
        raise RuntimeError('B2_HB1_OOF_UNDEFINED')
    ext=float(roc_auc_score(y,out))
    def stat(ix):
        if len(np.unique(y[ix]))<2:
            return float('nan')
        return float(roc_auc_score(y[ix],out[ix])-roc_auc_score(y[ix],baseline_scores[ix]))
    return {'baseline_auroc':auc_base,'extended_auroc':ext,
            'delta_auroc':ext-auc_base,'entropy_only_auroc':float(roc_auc_score(y,h)),
            'bootstrap_block10':_bootstrap_ci_stat(source,stat,n_boot=n_boot,block=10,seed=SEED),
            'method':'Frozen T09 feature definition; 5-PSG LOPO; fixed OOF bootstrap',
            'folds':folds}


def m3_hb4(source:dict,p:np.ndarray,*,n_boot:int=B) -> dict:
    s7=source['s7'];m=source['majority'];auto=source['v']['a']
    yp=p.argmax(axis=1)
    d=(yp==m).astype(float)-(yp==auto).astype(float)
    def stat(ix):
        chosen=s7[ix]
        return float(d[ix][chosen].mean()) if chosen.any() else float('nan')
    return {'n_S7':int(s7.sum()), 'estimate':float(d[s7].mean()),
            'p_argmax_manual':float(np.mean(yp[s7]==m[s7])),
            'p_argmax_auto':float(np.mean(yp[s7]==auto[s7])),
            'p_neither':float(np.mean((yp[s7]!=m[s7])&(yp[s7]!=auto[s7]))),
            'bootstrap_block10':_bootstrap_ci_stat(source,stat,n_boot=n_boot,block=10,seed=SEED),
            'method':'Frozen T09 HB4 contrast and two-stage bootstrap'}


def _aggregate_dl(rows:list[dict]) -> dict:
    """Generalized frozen Fisher-z DL formula for E7 PSG×quintile cells."""
    valid=[r for r in rows if r.get('rho') is not None and np.isfinite(r['rho']) and r['n']>3]
    if len(valid)<2:
        return {'rho_pooled':None,'ci95':[None,None],'n_valid_cells':redact_count(len(valid)),
                'status':'NOT_ESTIMABLE'}
    z=np.arctanh(np.clip([r['rho'] for r in valid],-.9999999,.9999999))
    v=1/(np.asarray([r['n'] for r in valid],float)-3)
    w=1/v
    mu=np.sum(w*z)/w.sum()
    Q=float(np.sum(w*(z-mu)**2))
    C=float(w.sum()-(w*w).sum()/w.sum())
    tau=max(0.,(Q-(len(valid)-1))/C) if C>0 else 0.
    wr=1/(v+tau)
    mz=float(np.sum(wr*z)/sum(wr));se=float(np.sqrt(1/wr.sum()))
    return {'rho_pooled':float(np.tanh(mz)),
            'ci95':[float(np.tanh(mz-1.96*se)),float(np.tanh(mz+1.96*se))],
            'tau2':float(tau),'Q':Q,'n_valid_cells':len(valid),'status':'ESTIMABLE',
            'method':'DerSimonian-Laird_Fisher_z; 5-PSG inference caveat'}


def _restricted_partial(source:dict, x:np.ndarray,y:np.ndarray,mask:np.ndarray) -> dict:
    rows=[]
    for j,name in enumerate(source['psg_names']):
        indices=np.flatnonzero((source['v']['psg_id']==name)&mask)
        if len(indices)<5:
            rows.append({'psg':'PSG_'+str(j+1),'n':redact_count(len(indices)),'rho':None});continue
        rho=partial_spearman(x[indices],y[indices],source['hman'][indices])
        rows.append({'psg':'PSG_'+str(j+1),'n':int(len(indices)),'rho':float(rho) if np.isfinite(rho) else None})
    return {'per_psg':rows,'pooled':_aggregate_dl([r for r in rows if r['rho'] is not None])}


def e7_sensitivity(source:dict,p_models:dict[str,np.ndarray]) -> dict:
    hm=np.asarray(source['hman'],float)
    dh=np.asarray(source['deltaH'],float)
    nonzero=hm>0
    frac=np.divide(dh,hm,out=np.zeros(len(hm),float),where=nonzero)
    result={}
    for model,p in p_models.items():
        h=compute_model_entropy(p)
        restricted=_restricted_partial(source,dh,h,nonzero)
        fractional=_restricted_partial(source,frac,h,nonzero)
        quintiles=[]; all_rows=[]
        bybin={str(k):[] for k in range(5)}
        for j,name in enumerate(source['psg_names']):
            loc=np.flatnonzero(source['v']['psg_id']==name)
            breaks=np.quantile(hm[loc],[.2,.4,.6,.8])
            ranks=np.searchsorted(breaks,hm[loc],side='left')
            for k in range(5):
                idx=loc[ranks==k]
                rho=float(spearmanr(dh[idx],h[idx]).statistic) if len(idx)>=5 else float('nan')
                row={'psg':'PSG_'+str(j+1),'quintile':k+1,
                     'n':redact_count(len(idx)),
                     'rho':float(rho) if np.isfinite(rho) else None}
                quintiles.append(row)
                if row['rho'] is not None:
                    true={'rho':float(rho),'n':len(idx),'psg':str(j)}
                    all_rows.append(true);bybin[str(k)].append(true)
        result[model]={'Hman_positive':restricted,'deltaH_over_Hman':fractional,
                       'quintiles':{'cells':quintiles,
                                    'pooled_all_25_cells':{**_aggregate_dl(all_rows),
                                       'ci_warning':'Cells within PSG are dependent; this is a descriptive naive DL interval, NOT PSG-cluster-valid inference',
                                       'n_independent_psg':5},
                                    'pooled_by_quintile':{str(k+1):_aggregate_dl(bybin[str(k)]) for k in range(5)},
                                    'tie_rule':'Identical Hman values assigned to lower quintile; empty bins remain empty'},
                       'interpretation':'Post hoc sensitivity only; clusters not independent across quintiles'}
    return result


def e8_m3(a:dict,p:np.ndarray,*,n_boot:int=B) -> dict:
    pred=p.argmax(axis=1)
    cases={'manual_majority':a['s7']&(pred==a['majority']),
           'auto':a['s7']&(pred==a['auto']),
           'neither':a['s7']&(pred!=a['auto'])&(pred!=a['majority'])}
    if sum(int(v.sum()) for v in cases.values())!=int(a['s7'].sum()):
        raise RuntimeError('B2_E8_PARTITION_CONSERVATION_FAIL')
    out={}
    for key,mask in cases.items():
        n=int(mask.sum())
        entry={'n':redact_count(n),'delta_f':float(a['df'][mask].mean()) if n else None,
               'delta_g':float(a['dg'][mask].mean()) if n else None}
        if n>=20:
            entry['ci_delta_f']=ci_for_mask(a,mask,a['df'],n_boot=n_boot)
            entry['ci_delta_g']=ci_for_mask(a,mask,a['dg'],n_boot=n_boot)
        out[key]=entry
    return {'model':'M3','n_S7':int(a['s7'].sum()),'groups':out,
            'small_cell_suppression':'1-9 shown as <10'}


def e3b_summary(source:dict,p:np.ndarray,t09:dict,base_score:np.ndarray,
                 *,n_boot:int=B) -> dict:
    pred=p.argmax(axis=1)
    majority=source['majority'];tie=source['tie'];vote=source['v']['V_man']
    valid=~tie
    if not np.any(valid): raise RuntimeError('B2_NO_UNTIED_MAJORITY')
    k=float(cohen_kappa_score(majority[valid],pred[valid],labels=list(range(5))))
    f=f1_score(majority[valid],pred[valid],labels=list(range(5)),zero_division=0,average=None)
    loo=[]
    for j in range(12):
        loo_m,loo_t,_=_majority(np.delete(vote,j,axis=1).T)
        keep=(vote[:,j]>=0)&(~loo_t)
        if not np.any(keep):raise RuntimeError('B2_SCORER_LOO_EMPTY')
        v=float(cohen_kappa_score(loo_m[keep],pred[keep],labels=list(range(5))))
        if not np.isfinite(v):raise RuntimeError('B2_LOO_NONFINITE')
        loo.append(v)
    avg=float(np.mean(loo))
    competence='below' if avg<HUMAN_KAPPA_RANGE[0] else ('above' if avg>HUMAN_KAPPA_RANGE[1] else 'inside')
    c=_model_corr(source,p)
    return {'n_analytic_epochs':int(len(p)), 'model':'M3_YASA',
            'kappa_vs_manual_majority':k,'mean_kappa_LOO_12':avg,
            'kappa_LOO_per_scorer':list(map(float,loo)),
            'human_LOO_reference_range':list(HUMAN_KAPPA_RANGE),'competence':competence,
            'class_f1':{str(s):float(x) for s,x in zip(STAGES,f)},
            'HB1':m3_hb1(source,p,base_score,float(t09['HB1']['baseline_auroc']),n_boot=n_boot),
            'HB3':c['HB3'],'S4':c['S4'],'HB4':m3_hb4(source,p,n_boot=n_boot),
            'rho_Hmodel_Hman':c['rho_Hmodel_Hman'],
            'training_on_PSGIPA':'NOT_PERFORMED',
            'YASA_training_PSGIPA_overlap':'UNVERIFIED; NSRR-trained reported by YASA, individual patient overlap not proven'}
