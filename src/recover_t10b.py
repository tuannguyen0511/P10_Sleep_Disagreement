"""P10-T10b: recover DIRECTOR-authorized C/D/R/I evidence; no new inference.

Consumes frozen T06--T10 results.  Preserves all pre-existing registry entries,
and updates only T10 display artifacts after staging and checks.  No training,
new hypotheses, new p values or neural-network inference.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from matplotlib import pyplot as plt
from scipy.stats import rankdata

from audit_t06 import _kappa, _majority
from partA_t07 import _cohen_pairwise, entropy_from_counts, _contrast
from partB_t09 import load_aligned, baseline_features, _per_psg_indices, _logistic_unpenalized
from compute_calibration import compute_model_entropy
from extract_hmc import hmc_pairs, _raw_patient_hash, _header_signature, _channel_metadata
from extract_psgipa import _discover
from registry_t10 import sha, add_entry, get, MISSING, validate_registry
from figures_t10 import COLORS, MANUAL, SEMI, AUTO, STAGES, SINGLE, DOUBLE, style, label
from tables_t10 import display

SEED = 42
B = 10000
BLOCK = 10
EXPECTED_PSG = 5
EXPECTED_EPOCHS = 5111
ALLOWED_SOURCE_KEYS = (
    'T07.S1.tertile_subgroup_means', 'T07.S1.tertile_subgroup_ci',
    'T07.D.per_psg_pairwise_kappa', 'T07.D.per_psg_12_agreement',
    'T07.D.per_psg_auto_kappa', 'T09.HB1.oof_predictions',
    'T08.preflight.extended_patient_header_overlap', 'T06.L.fulltext_review',
)


def _load_json(path: Path) -> dict:
    if not path.is_file(): raise FileNotFoundError('T10B_FROZEN_INPUT_MISSING='+str(path))
    return json.loads(path.read_text(encoding='utf-8'))


def _load_npz(path: Path, fields:tuple[str,...]) -> dict:
    with np.load(path,allow_pickle=False) as z:
        if not all(key in z for key in fields): raise KeyError('T10B_MISSING_NPZ_FIELDS='+path.name)
        return {k:z[k].copy() for k in fields}


def _full_vote_arrays(cache:Path, t07:dict) -> dict:
    """Rebuild only prespecified T07 components; restore original 30-s grid."""
    v=_load_npz(cache/'t07_votes.npz',('V_man','V_semi','a','psg_id','epoch_idx'))
    n=len(v['a'])
    if n!=EXPECTED_EPOCHS or v['V_man'].shape!=(n,12) or v['V_semi'].shape!=(n,12):
        raise RuntimeError('T10B_T07_SAMPLE_MISMATCH')
    if not np.isin(v['V_man'],[-1,0,1,2,3,4]).all() or not np.isin(v['V_semi'],[-1,0,1,2,3,4]).all():
        raise ValueError('T10B_BAD_MANUAL_VOTES')
    names=sorted(t07['sample']['per_psg'])
    if len(names)!=EXPECTED_PSG:raise RuntimeError('T10B_NOT_5_PSG')
    full={'V_man':[],'V_semi':[],'a':[],'psg_id':[],'epoch_idx':[],'included':[]}
    for name in names:
        subset=np.flatnonzero(v['psg_id'].astype(str)==name)
        orig=np.asarray(v['epoch_idx'][subset],int)
        total=int(t07['sample']['per_psg'][name]['total'])
        if len(subset)!=int(t07['sample']['per_psg'][name]['included']) or len(set(orig.tolist()))!=len(orig) or np.any(orig<0) or np.any(orig>=total):
            raise RuntimeError('T10B_ORIGINAL_INDEX_MISMATCH='+name)
        mx=np.full((total,12),-1,np.int8);sx=np.full((total,12),-1,np.int8);ax=np.full(total,-1,np.int8)
        mx[orig]=v['V_man'][subset]; sx[orig]=v['V_semi'][subset];ax[orig]=v['a'][subset]
        inc=np.zeros(total,dtype=bool);inc[orig]=True
        for k,val in [('V_man',mx),('V_semi',sx),('a',ax),('psg_id',np.full(total,name,dtype='U32')),
                      ('epoch_idx',np.arange(total,dtype=int)),('included',inc)]:
            full[k].append(val)
    full={k:np.concatenate(vals) for k,vals in full.items()}
    vm,vs=full['V_man'],full['V_semi']
    cm=np.stack([(vm==k).sum(1) for k in range(5)],axis=1)
    cs=np.stack([(vs==k).sum(1) for k in range(5)],axis=1)
    nm=cm.sum(1);ns=cs.sum(1)
    inc=full['included']
    if np.any(nm[inc]<10) or np.any(ns[inc]<10) or np.any(full['a'][inc]<0):
        raise ValueError('T10B_T07_ELIGIBILITY_MISMATCH')
    hm=entropy_from_counts(cm)
    q1,q2=np.quantile(hm[inc],[1/3,2/3])
    frozen=np.array(t07['HA2']['thresholds'],dtype=float)
    if not np.allclose([q1,q2],frozen,atol=1e-9,rtol=0):
        raise RuntimeError('T10B_T07_FROZEN_TERTILES_DIFFER')
    tert=np.where(hm<=q1,0,np.where(hm<=q2,1,2)).astype(np.int8)
    majority,_,_= _majority(vm.T)
    auto=np.maximum(full['a'],0)
    fman=np.divide(cm[np.arange(len(cm)),auto],nm,out=np.zeros(len(cm),float),where=nm>0)
    fsemi=np.divide(cs[np.arange(len(cs)),auto],ns,out=np.zeros(len(cs),float),where=ns>0)
    full.update({'counts_m':cm,'counts_s':cs,'n_man':nm,'n_semi':ns,'majority':majority,
                 'tert':tert,'df':fsemi-fman,'agree':inc&(majority>=0)&(full['a']==majority),
                 'disagree':inc&(majority>=0)&(full['a']!=majority)})
    return full


def _one_s1_component(a:dict, indices:np.ndarray, subgroup:str, tert:int) -> float:
    mask=a['agree'][indices] if subgroup=='auto_agrees_manual_majority' else a['disagree'][indices]
    v=a['df'][indices][mask & (a['tert'][indices]==tert)]
    return float(v.mean()) if len(v) else float('nan')


def s1_components(a:dict, t07:dict, *,n_boot:int=B) -> dict:
    subgroups=('auto_agrees_manual_majority','auto_disagrees_manual_majority')
    included=np.flatnonzero(a['included'])
    mean={group:[_one_s1_component(a,included,group,i) for i in range(3)] for group in subgroups}
    if not all(np.isfinite(z) for m in mean.values() for z in m):
        raise RuntimeError('T10B_S1_EMPTY_TERTILE_CELL')
    contrast_checks={}
    for group in subgroups:
        direct=_contrast(a['df'],a['agree'] if group=='auto_agrees_manual_majority' else a['disagree'],a['tert'])
        frozen=t07['S1'][group]['estimate']
        err=max(abs(direct-frozen),abs(mean[group][2]-mean[group][0]-frozen))
        if err>1e-9:raise RuntimeError(f'T10B_S1_CONTRAST_MISMATCH={group};ERR={err:.12g}')
        contrast_checks[group]={'recovered':direct,'frozen':frozen,'max_abs_diff':err}
    if n_boot<=0:return {'tertile_subgroup_means':mean,'tertile_subgroup_ci':{},'contrast_checks':contrast_checks}
    groups=[np.flatnonzero(a['psg_id']==name) for name in sorted(np.unique(a['psg_id']))]
    for g in groups:
        if not np.array_equal(a['epoch_idx'][g],np.arange(len(g))):
            raise RuntimeError('T10B_BOOTSTRAP_NOT_ORIGINAL_GRID')
    rng=np.random.default_rng(SEED)
    draws={group:np.full((n_boot,3),np.nan,dtype=float) for group in subgroups}
    for iteration in range(n_boot):
        group_ids=rng.integers(0,len(groups),size=len(groups))
        parts=[]
        for j in group_ids:
            z=groups[int(j)];length=len(z)
            starts=rng.integers(0,length,size=math.ceil(length/BLOCK))
            offs=np.arange(BLOCK,dtype=np.int64)
            local=((starts[:,None]+offs[None,:])%length).ravel()[:length]
            parts.append(z[local])
        sample=np.concatenate(parts)
        for group in subgroups:
            for tert in range(3):draws[group][iteration,tert]=_one_s1_component(a,sample,group,tert)
    ci={};valid={}
    for group in subgroups:
        ci[group]=[];valid[group]=[]
        for j in range(3):
            vals=draws[group][:,j];vals=vals[np.isfinite(vals)]
            if not len(vals): raise RuntimeError('T10B_S1_BOOTSTRAP_NO_VALID_DRAWS='+group)
            ci[group].append([float(x) for x in np.quantile(vals,[1/40,39/40])]);valid[group].append(len(vals))
        # Replay the frozen bootstrap of the prespecified HIGH-LOW contrast.
        both=np.isfinite(draws[group][:,0]) & np.isfinite(draws[group][:,2])
        contraste=draws[group][both,2]-draws[group][both,0]
        frozen_ci=np.array(t07['S1'][group]['ci95_block10'],dtype=float)
        replay_ci=np.quantile(contraste,[1/40,39/40])
        diff=float(np.max(np.abs(replay_ci-frozen_ci)))
        contrast_checks[group]['bootstrap_ci_replay_max_abs_diff']=diff
        # The percentile contrast is a DIFFERENT functional from the two component CIs.
        if diff>1e-9:raise RuntimeError(f'T10B_S1_BOOTSTRAP_REPLAY_MISMATCH={group};ERR={diff:.12g}')
    return {'tertile_subgroup_means':mean,'tertile_subgroup_ci':ci,
            'tertile_subgroup_boot_valid':valid,'contrast_checks':contrast_checks,
            'bootstrap':{'iterations':n_boot,'seed':SEED,'block':BLOCK,'grid':'original 30-second indices'}}


def per_psg_descriptives(a:dict,t07:dict) -> dict:
    inc=a['included'];vm=a['V_man'];vs=a['V_semi'];majority=a['majority'];auto=a['a']
    pairman,_=_cohen_pairwise(vm[inc]);pairsemi,_=_cohen_pairwise(vs[inc])
    pctman=float(100*np.mean((a['n_man'][inc]==12)&np.all(vm[inc]==vm[inc,:1],axis=1)))
    pctsemi=float(100*np.mean((a['n_semi'][inc]==12)&np.all(vs[inc]==vs[inc,:1],axis=1)))
    elig=inc&(majority>=0)
    kappaa=_kappa(majority[elig],auto[elig])
    expected=[(pairman,t07['R']['mean_66_pairwise_cohen_manual']),
              (pairsemi,t07['R']['mean_66_pairwise_cohen_semi']),
              (pctman,t07['D']['percent_all_12_agree_manual']),
              (pctsemi,t07['D']['percent_all_12_agree_semi']),
              (kappaa,t07['D']['kappa_auto_vs_manual_majority'])]
    maxerr=max(abs(x-y) for x,y in expected)
    if maxerr>1e-9:raise RuntimeError('T10B_D_AGGREGATE_MISMATCH='+str(maxerr))
    keys=sorted(np.unique(a['psg_id']))
    pairwise={};agreement={};auto_kappa={}
    for name in keys:
        ix=np.flatnonzero(inc&(a['psg_id']==name))
        x,y=_cohen_pairwise(vm[ix])[0],_cohen_pairwise(vs[ix])[0]
        pm=float(100*np.mean((a['n_man'][ix]==12)&np.all(vm[ix]==vm[ix,:1],axis=1)))
        ps=float(100*np.mean((a['n_semi'][ix]==12)&np.all(vs[ix]==vs[ix,:1],axis=1)))
        active=ix[majority[ix]>=0]
        ka=_kappa(majority[active],auto[active])
        pairwise[name]={'manual':x,'semi':y}
        agreement[name]={'manual':pm,'semi':ps}
        auto_kappa[name]=ka
    return {'per_psg_pairwise_kappa':pairwise,'per_psg_12_agreement':agreement,
            'per_psg_auto_kappa':auto_kappa,'pooled_replay_max_abs_diff':maxerr}


def hb1_recovery(paths:dict[str,Path], frozen:dict, *,assert_auc=True) -> tuple[dict,dict]:
    """Replay deterministic T09 LOPO logistic only, no new statistics."""
    a=load_aligned(paths)
    y=a['ambiguous'].astype(np.int8);base=baseline_features(a['majority'],a['transition'])
    groups=_per_psg_indices(a)
    entropy={m:compute_model_entropy(a['probs'][m]) for m in ('M1','M2')}
    baseline=np.empty(len(y),float);ext={k:np.empty(len(y),float) for k in ('M1','M2')}
    folds=[]
    for k,held in enumerate(groups):
        train=np.concatenate([z for j,z in enumerate(groups) if j!=k])
        if np.intersect1d(train,held).size or len(np.unique(y[train]))<2:
            raise RuntimeError('T10B_HB1_LOPO_LEAKAGE')
        baseline_model=_logistic_unpenalized();baseline_model.fit(base[train],y[train]);baseline[held]=baseline_model.predict_proba(base[held])[:,1]
        for m in ('M1','M2'):
            feat=np.column_stack([base,entropy[m]])
            fitted=_logistic_unpenalized();fitted.fit(feat[train],y[train]);ext[m][held]=fitted.predict_proba(feat[held])[:,1]
        folds.append({'heldout':a['psg_names'][k],'n_train':int(len(train)),'n_test':int(len(held)),'disjoint':True})
    aucbase=float(roc_auc_score(y,baseline))
    check={'baseline':{'replayed':aucbase,'frozen':frozen['HB1']['baseline_auroc'],
                       'abs_diff':abs(aucbase-frozen['HB1']['baseline_auroc'])}}
    for model in ('M1','M2'):
        value=float(roc_auc_score(y,ext[model]));old=float(frozen['HB1']['models'][model]['extended_auroc'])
        check[model]={'replayed':value,'frozen':old,'abs_diff':abs(value-old)}
    if assert_auc and max(z['abs_diff'] for z in check.values())>1e-9:
        raise RuntimeError('T10B_HB1_AUROC_MISMATCH='+str(check))
    curves={}
    for key,score in [('baseline',baseline),('M2',ext['M2'])]:
        fpr,tpr,_=roc_curve(y,score)
        curves[key]={'fpr':fpr.tolist(),'tpr':tpr.tolist()}
    report={'check':check,'folds':folds,'roc':curves,'n_epochs':len(y),
            'method':'frozen T09 LOPO logits/labels, deterministic sklearn LogisticRegression; ROC coordinates descriptive'}
    npz={'psg_id':a['v']['psg_id'],'epoch_idx':a['v']['epoch_idx'],
         'ambiguous':y,'baseline_score':baseline,'M1_score':ext['M1'],'M2_score':ext['M2']}
    return report,npz


def header_integrity(hmc_root:Path,ipa_root:Path) -> dict:
    hmc=hmc_pairs(hmc_root)
    ipa=[p for p,_ in _discover(ipa_root)]
    if len(ipa)!=5:raise RuntimeError('T10B_IPA_PSG_COUNT_NOT_5')
    patient_hashes=set();header_hashes=set();blank=0
    for p,_ in hmc:
        hdr,_=_channel_metadata(p)
        ph=_raw_patient_hash(p)
        if ph is None:blank+=1
        else:patient_hashes.add(ph)
        header_hashes.add(_header_signature(hdr))
    patients=signatures=0
    for p in ipa:
        hdr,_=_channel_metadata(p)
        ph=_raw_patient_hash(p)
        patients+=int(ph is not None and ph in patient_hashes)
        signatures+=int(_header_signature(hdr) in header_hashes)
    return {'hmc_psg_files':len(hmc),'psgipa_psg_files':len(ipa),
            'patient_field_hash_matches':patients,'record_header_tuple_hash_matches':signatures,
            'unknown_hmc_patient_fields':blank,
            'signature_fields':['n_records','record_sec','n_signals'],
            'limitation':'No patient identifiers exposed; header matching cannot prove or exclude patient overlap.'}


def director_literature() -> dict:
    return {'status':'DIRECTOR_FULLTEXT_REVIEW_COMPLETED','citation':'Alvarez-Estevez and Rijsman, PLOS ONE 2022, e0275530',
            'doi':'10.1371/journal.pone.0275530',
            'source':'Director-provided full-text review, T10b directive 15 Nov 2026',
            'scorer_agreement_with_initial_auto':'not reported (paper pages 4 and 9)',
            'epoch_or_stagewise_ambiguity_reduction':'not reported in main paper (pages 6 and 9); supplement S2 not reviewed',
            'initial_auto_model':'Alvarez-Estevez and Rijsman 2021 deep learning model, reference [26]',
            'sequence':'manual before semi, at least 4 months separation, not counterbalanced (pages 4 and 14)',
            'anchoring_analysis':'not reported in main article',
            'independence_note':'330 paired scorer pairs share raters and are not independent'}


def recovered_payload(s1:dict,desc:dict,hb:dict,header:dict)->dict:
    return {'task':'P10-T10b','status':'RECOVERED_NO_NEW_INFERENCE','seed':SEED,
            'T07':{'S1':s1,'D':desc},
            'T09':{'HB1':{'oof_predictions':hb}},
            'T08':{'preflight':{'extended_patient_header_overlap':header}},
            'T06':{'L':{'fulltext_review':director_literature()}},
            'recovery_classification':{'T07.S1':'C','T07.D':'D','T09.HB1':'R','T08.preflight':'I','T06.L':'DIRECTOR'},
            'no_new_p_values':True,'no_model_training':True}


def add_recovery_to_registry(reg:dict,recovery:dict,source_file:str,digest:str)->dict:
    """Keep every original value untouched; populate only explicit MISSING keys."""
    rootmap={
        'T07.S1.tertile_subgroup_means': recovery['T07']['S1']['tertile_subgroup_means'],
        'T07.S1.tertile_subgroup_ci': recovery['T07']['S1']['tertile_subgroup_ci'],
        'T07.D.per_psg_pairwise_kappa': recovery['T07']['D']['per_psg_pairwise_kappa'],
        'T07.D.per_psg_12_agreement': recovery['T07']['D']['per_psg_12_agreement'],
        'T07.D.per_psg_auto_kappa': recovery['T07']['D']['per_psg_auto_kappa'],
        'T09.HB1.oof_predictions': recovery['T09']['HB1']['oof_predictions'],
        'T08.preflight.extended_patient_header_overlap':recovery['T08']['preflight']['extended_patient_header_overlap'],
        'T06.L.fulltext_review':recovery['T06']['L']['fulltext_review'],
    }
    if set(rootmap)!=set(ALLOWED_SOURCE_KEYS):raise RuntimeError('T10B_UNEXPECTED_REGISTRY_KEYS')
    for key,value in rootmap.items():
        if key in reg['entries']:raise RuntimeError('T10B_OLD_REGISTRY_ALREADY_HAS_RECOVERY_KEY='+key)
        objpath='$.'+key
        add_entry(reg['entries'],key,value,source_file,objpath,digest)
    reg['sources']['T10B']={'source_file':source_file,'sha256':digest,'status':'AVAILABLE'}
    reg['missing']=[m for m in reg['missing'] if m['expected_registry_path'] not in rootmap]
    reg['registry_status']='COMPLETE' if not reg['missing'] else 'AVAILABLE_WITH_MISSING'
    reg['t10b_status']='SOURCE_RECOVERY_AUTHORIZED_C_D_R_I'
    validate_registry(reg)
    return reg


def write_registry_md(reg:dict,out:Path):
    with out.open('x',encoding='utf8') as f:
        f.write('# P10-T10b Single-Source Registry (recovered)\n\n')
        f.write('Original T10 entries are preserved. New data come from t10b_recovered.json.\n\n')
        f.write('| Key | Value | Source | SHA256 |\n|---|---|---|---|\n')
        for key,entry in sorted(reg['entries'].items()):
            val=json.dumps(entry['value'],ensure_ascii=False,default=str)
            if len(val)>120:val=val[:117]+'...'
            val=val.replace('|','\\|').replace('\n',' ')
            f.write(f'| `{key}` | {val} | `{entry["source_file"]}` | `{entry["source_sha256"][:12]}` |\n')
        f.write('\n## MISSING\n\n')
        if not reg['missing']:f.write('None.\n')
        for item in reg['missing']:f.write('- '+str(item['key'])+'\n')
        f.write('\n## Sources\n\n')
        for name,item in sorted(reg['sources'].items()):
            f.write('- '+name+': '+item.get('sha256','MISSING')+'\n')


def save_plot(fig:plt.Figure,output_base:Path):
    fig.savefig(output_base.with_suffix('.pdf'),bbox_inches='tight',pad_inches=.09)
    fig.savefig(output_base.with_suffix('.png'),dpi=600,bbox_inches='tight',pad_inches=.09)
    plt.close(fig)


def plot_s1(reg:dict,prefix:Path):
    means=get(reg,'T07.S1.tertile_subgroup_means')
    intervals=get(reg,'T07.S1.tertile_subgroup_ci')
    if means==MISSING or intervals==MISSING:raise RuntimeError('T10B_FIG3_NO_S1_COMPONENTS')
    style()
    fig,ax=plt.subplots(figsize=(SINGLE,2.65))
    label(ax,'a')
    for group,mark,color,lab in (
        ('auto_agrees_manual_majority','o',SEMI,'Auto = majority'),
        ('auto_disagrees_manual_majority','s',AUTO,'Auto ≠ majority')):
        y=np.asarray(means[group],float);bounds=np.asarray(intervals[group],float)
        if bounds.shape!=(3,2) or y.shape!=(3,):raise RuntimeError('T10B_BAD_S1_FIGURE_SHAPE')
        errs=np.stack([y-bounds[:,0],bounds[:,1]-y])
        # Percentile intervals may not contain a skewed point estimate; draw bars
        # with endpoints directly, then overlay the estimate independently.
        ax.vlines(np.arange(3),bounds[:,0],bounds[:,1],color=color,alpha=.8,lw=1.2)
        ax.scatter(np.arange(3),y,label=lab,marker=mark,facecolors='none',edgecolors=color,zorder=3)
        ax.plot(np.arange(3),y,color=color,linewidth=.8)
    ax.axhline(0,color='#888888',lw=.7)
    ax.set_xticks([0,1,2],['Low','Middle','High'])
    ax.set_xlabel('Manual entropy tertile')
    ax.set_ylabel('Mean Δf (semi − manual)')
    ax.legend(frameon=False,fontsize=6,loc='best')
    save_plot(fig,prefix)
    return ['T07.S1.tertile_subgroup_means','T07.S1.tertile_subgroup_ci']


def plot_partb(reg:dict,prefix:Path):
    style()
    fig,axs=plt.subplots(1,2,figsize=(DOUBLE,3.35),gridspec_kw={'wspace':.45})
    ax=axs[0];label(ax,'a')
    keys=[]
    rows=[]
    for model in ('M2','M1'):
        for name in ('HB3','S4'):
            pkey=f'T09.{name}.{model}.per_psg'
            pooledkey=f'T09.{name}.{model}.pooled'
            per=get(reg,pkey);mean=get(reg,pooledkey)
            if per==MISSING or mean==MISSING:raise RuntimeError('T10B_FIG4_MISSING_FROZEN_HB3_OR_S4')
            rows.append((model,name,per,mean));keys.extend((pkey,pooledkey))
    for i,(model,name,per,pooled) in enumerate(rows):
        y=i*1.4;values=np.asarray([z['rho'] for z in per],float)
        ax.scatter(values,np.linspace(y-.3,y+.3,len(values)),s=15,
                   facecolors='none',edgecolors=SEMI if name=='HB3' else AUTO)
        v=float(pooled['rho_pooled']);ci=pooled['ci95']
        ax.errorbar(v,y,xerr=[[v-ci[0]],[ci[1]-v]],fmt='D',color='#000000',capsize=2,markersize=3)
    ax.axvline(0,color='#999999',linewidth=.7)
    ax.set_yticks([i*1.4 for i in range(4)],[m+' '+t for m,t,_,_ in rows]);ax.invert_yaxis()
    ax.set_xlabel('Spearman ρ (hollow = PSG; diamond = pooled)')
    ax=axs[1];label(ax,'b')
    source='T09.HB1.oof_predictions';x=get(reg,source)
    if x==MISSING:raise RuntimeError('T10B_FIG4_ROC_MISSING')
    for key,col,label_str in [('baseline',MANUAL,'Baseline'),('M2',SEMI,'Baseline + M2 entropy')]:
        cr=x['roc'][key];ax.plot(cr['fpr'],cr['tpr'],color=col,lw=1.2,label=label_str)
    ax.plot([0,1],[0,1],'--',color='#888888',lw=.7)
    ax.set(xlim=(0,1),ylim=(0,1),xlabel='False-positive rate',ylabel='True-positive rate')
    ax.legend(loc='lower right',fontsize=6,frameon=False)
    keys.append(source)
    save_plot(fig,prefix)
    return keys


def write_recovered_table1(reg:dict,output_base:Path):
    import csv
    sample=get(reg,'T07.sample.per_psg');entropy=get(reg,'T07.D.per_psg')
    pairs=get(reg,'T07.D.per_psg_pairwise_kappa');agree=get(reg,'T07.D.per_psg_12_agreement');kap=get(reg,'T07.D.per_psg_auto_kappa')
    if any(z==MISSING for z in (sample,entropy,pairs,agree,kap)):
        raise RuntimeError('T10B_TABLE1_MISSING_FIELDS')
    rows=[]
    for name,summary in sorted(sample.items()):
        description=entropy[name]
        rows.append({'PSG':name,'Total epochs':display(summary['total'],count=True),
                     'Included T07':display(summary['included'],count=True),
                     'Excluded T07':display(summary['excluded'],count=True),
                     'Pairwise κ manual':display(pairs[name]['manual']),
                     'Pairwise κ semi':display(pairs[name]['semi']),
                     '12/12 manual (%)':display(agree[name]['manual']),
                     '12/12 semi (%)':display(agree[name]['semi']),
                     'κ(auto, manual majority)':display(kap[name]),
                     'H manual (bits)':display(description['mean_hman']),
                     'H semi (bits)':display(description['mean_hsemi'])})
    headers=list(rows[0])
    with output_base.with_suffix('.csv').open('x',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=headers);writer.writeheader();writer.writerows(rows)
    with output_base.with_suffix('.md').open('x',encoding='utf-8') as f:
        f.write('| '+' | '.join(headers)+' |\n|'+ '|'.join(['---']*len(headers))+'|\n')
        for row in rows:f.write('| '+' | '.join(str(row[h]).replace('|','\\|') for h in headers)+' |\n')
    return ['T07.sample.per_psg','T07.D.per_psg',
            'T07.D.per_psg_pairwise_kappa','T07.D.per_psg_12_agreement','T07.D.per_psg_auto_kappa']


def update_trace(src:Path,dst:Path,updates:dict):
    trace=_load_json(src)
    for name,item in updates.items():trace[name]=item
    dst.write_text(json.dumps(trace,indent=2,ensure_ascii=False),encoding='utf8')


def render_recovered(cache:Path,root:Path,reg:dict,stage:Path):
    fig=stage/'fig';tab=stage/'tab';fig.mkdir();tab.mkdir()
    trace_f={};trace_t={}
    name3='Fig3_S1_Preregistered'
    name4='Fig4_PartB'
    trace_f[name3]={'source_keys':plot_s1(reg,fig/name3),'dpi':600}
    trace_f[name4]={'source_keys':plot_partb(reg,fig/name4),'dpi':600}
    for name,entry in trace_f.items():
        entry['pdf_sha256']=sha(fig/(name+'.pdf'))
        entry['png_sha256']=sha(fig/(name+'.png'))
    tabname='Table1_PSG_Descriptives'
    trace_t[tabname]={'source_keys':write_recovered_table1(reg,tab/tabname),'rows':5}
    trace_t[tabname]['csv_sha256']=sha(tab/(tabname+'.csv'))
    trace_t[tabname]['md_sha256']=sha(tab/(tabname+'.md'))
    orig_fig=root/'paper'/'figures';orig_tab=root/'paper'/'tables'
    update_trace(orig_fig/'t10_figure_trace.json',fig/'t10_figure_trace.json',trace_f)
    # Old Fig3 intentionally archived, not present in new figure manifest.
    z=_load_json(fig/'t10_figure_trace.json')
    z.pop('Fig3_S1_Preregistered_MISSING',None)
    (fig/'t10_figure_trace.json').write_text(json.dumps(z,indent=2),encoding='utf8')
    update_trace(orig_tab/'t10_table_trace.json',tab/'t10_table_trace.json',trace_t)
    return fig,tab,trace_f,trace_t


def _copy_archive(originals:list[Path],archive:Path):
    archive.mkdir(parents=True,exist_ok=False)
    manifest={}
    for p in originals:
        if not p.is_file():raise FileNotFoundError('T10B_OLD_ARTIFACT_MISSING='+str(p))
        h=sha(p)
        q=archive/p.name
        if q.exists():raise FileExistsError(str(q))
        shutil.copy2(p,q)
        if sha(q)!=h:raise IOError('T10B_BACKUP_HASH_MISMATCH='+str(p))
        manifest[p.name]=h
    (archive/'backup_hashes.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')


def publish_recovered(cache:Path,root:Path,recovery:dict,oof:dict, *,archive_name='t10b_archive_original_t10') -> dict:
    recovery_path=cache/'t10b_recovered.json'
    oof_path=cache/'t09_hb1_oof.npz'
    registry_path=cache/'t10_registry.json'
    registry_md=cache/'t10_registry.md'
    figdir=root/'paper'/'figures';tabdir=root/'paper'/'tables'
    archive=root/'paper'/archive_name
    if any(p.exists() for p in (recovery_path,oof_path,archive,figdir/'Fig3_S1_Preregistered.png')):
        raise FileExistsError('T10B_ALREADY_PUBLISHED_DO_NOT_RERUN')
    reg=_load_json(registry_path)
    # Check hashes BEFORE modifying the single source of truth.
    from registry_t10 import load_registry
    load_registry(registry_path,cache,verify=True)
    with tempfile.TemporaryDirectory(prefix='t10b_stage_',dir=str(cache)) as tmp:
        stage=Path(tmp)
        staged_json=stage/'t10b_recovered.json'
        staged_json.write_text(json.dumps(recovery,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
        digest=sha(staged_json)
        reg=add_recovery_to_registry(reg,recovery,'t10b_recovered.json',digest)
        if reg['missing']:raise RuntimeError('T10B_REMAINING_MISSING='+json.dumps(reg['missing']))
        st_reg=stage/'t10_registry.json';st_md=stage/'t10_registry.md'
        st_reg.write_text(json.dumps(reg,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
        write_registry_md(reg,st_md)
        sf,st,tf,tt=render_recovered(cache,root,reg,stage)
        # OOF file deliberately stays local on PC-A; never report epoch data.
        oof_stage=stage/'t09_hb1_oof.npz'
        np.savez_compressed(oof_stage,**oof)
        # Validate all NEW source references and figure/table traces before install.
        validate_registry(reg)
        for name,item in tf.items():
            for ext in ('pdf','png'):
                if sha(sf/(name+'.'+ext))!=item[ext+'_sha256']:raise RuntimeError('T10B_FIGURE_STAGE_HASH')
        for name,item in tt.items():
            for ext in ('csv','md'):
                if sha(st/(name+'.'+ext))!=item[ext+'_sha256']:raise RuntimeError('T10B_TABLE_STAGE_HASH')
        oldpaths=[registry_path,registry_md,figdir/'Fig3_S1_Preregistered_MISSING.pdf',
                  figdir/'Fig3_S1_Preregistered_MISSING.png',
                  figdir/'Fig4_PartB.pdf',figdir/'Fig4_PartB.png',
                  figdir/'t10_figure_trace.json',tabdir/'Table1_PSG_Descriptives.csv',
                  tabdir/'Table1_PSG_Descriptives.md',tabdir/'t10_table_trace.json']
        _copy_archive(oldpaths,archive)
        # Archive is complete. Publication uses staged files from this point.
        shutil.copy2(staged_json,recovery_path)
        shutil.copy2(oof_stage,oof_path)
        os.replace(st_reg,registry_path)
        os.replace(st_md,registry_md)
        for name in tf:
            for ext in ('pdf','png'):os.replace(sf/(name+'.'+ext),figdir/(name+'.'+ext))
        os.replace(sf/'t10_figure_trace.json',figdir/'t10_figure_trace.json')
        for name in tt:
            for ext in ('csv','md'):os.replace(st/(name+'.'+ext),tabdir/(name+'.'+ext))
        os.replace(st/'t10_table_trace.json',tabdir/'t10_table_trace.json')
        # Original placeholder is removed from the active figure directory and
        # remains available in the SHA256-verified archive.
        for ext in ('pdf','png'):(figdir/('Fig3_S1_Preregistered_MISSING.'+ext)).unlink()
    return {'registry_sha256':sha(registry_path),'recovered_sha256':sha(recovery_path),
            'oof_sha256':sha(oof_path),'archive':str(archive),
            'figures':['Fig3_S1_Preregistered','Fig4_PartB'],
            'tables':['Table1_PSG_Descriptives'], 'missing':0}
