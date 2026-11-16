"""P10 T10 single source-of-truth registry. READ-ONLY prior artifacts.

Every registry datum has a source hash and path. Derived distributions are
only descriptive visual encodings of frozen epoch-level NPZ, never tests.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any
import numpy as np

SOURCE_FILES = {
    'T02':'t02_metrics.json', 'T03':'t03_metrics.json',
    'T04':'t04_results.json', 'T04_SOFT':'t04_soft_training.json',
    'T06':'t06_audit.json', 'T07':'t07_partA.json',
    'T08':'t08_metrics.json', 'T09':'t09_partB.json',
}
ASSET_FILES = {'VOTES':'t07_votes.npz', 'M0_PSG':'t06_pred_psgipa.npz',
               'M12_PSG':'t08_pred_psgipa.npz'}
STAGES=['W','N1','N2','N3','REM']
MISSING='MISSING'


def sha(path:Path)->str:
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def add_entry(entries:dict, key:str, value:Any, file_name:str, path:str, digest:str):
    if isinstance(value, np.generic):value=value.item()
    if isinstance(value,float) and not np.isfinite(value):value=MISSING
    if isinstance(value,(str,int,float,bool)) or value is None or isinstance(value,(list,dict)):
        entries[key]={'key':key,'value':value,'source_file':file_name,
                      'json_path':path,'source_sha256':digest}
    if isinstance(value,dict):
        for k,v in value.items():
            add_entry(entries,key+'.'+str(k),v,file_name,path+'.'+str(k),digest)
    elif isinstance(value,list):
        for i,v in enumerate(value):
            add_entry(entries,key+'['+str(i)+']',v,file_name,path+'['+str(i)+']',digest)


def register_visual(entries:dict, key:str, value:Any, file_name:str,
                    source_sha:str, description:str):
    entries[key]={'key':key,'value':value,'source_file':file_name,
                  'json_path':'npz_visual:'+description,'source_sha256':source_sha}


def get(reg:dict,key:str,default=MISSING):
    item=reg['entries'].get(key)
    return item['value'] if item is not None else default


def required_keys(reg:dict)->dict[str,str]:
    """Explicit exhaustive audit slots. Absent input is MISSING, never estimated."""
    needed={
        'T02.kappa':'T02.kappa', 'T03.kappa':'T03.kappa',
        'T04.h1_rho':'T04.h1.rho_hard','T04.h2_delta':'T04.h2.delta',
        'T04.h3_delta_hard':'T04.h3.delta_hard',
        'T06.human_loomin':'T06.D.human_loo_min',
        'T06.human_loomedian':'T06.D.human_loo_median',
        'T06.wake_trim':'T06.G.hard_cnn_with_30_min_wake_trim.kappa',
        'T07.HA1':'T07.HA1.estimate','T07.HA2':'T07.HA2.estimate',
        'T07.HA3':'T07.HA3.estimate','T07.HA4':'T07.HA4.hodges_lehmann',
        'T07.S1_subgroup_tertile_means':'T07.S1.tertile_subgroup_means',
        'T07.S1_subgroup_tertile_CIs':'T07.S1.tertile_subgroup_ci',
        'T09.HB1_M2_AUC':'T09.HB1.models.M2.extended_auroc',
        'T09.HB2_M2_NLL':'T09.HB2.models.M2.overall.a_raw.soft_nll',
        'T09.HB3_M2':'T09.HB3.M2.pooled.rho_pooled',
        'T09.S4_M2':'T09.S4.M2.pooled.rho_pooled',
        'T09.HB4_M2':'T09.HB4.models.M2.estimate',
        'T09.Holm':'T09.Holm.p_adjusted_holm',
        'T10.table1_per_psg_pairwise_kappa':'T07.D.per_psg_pairwise_kappa',
        'T10.table1_per_psg_12_agreement':'T07.D.per_psg_12_agreement',
        'T10.table1_per_psg_auto_kappa':'T07.D.per_psg_auto_kappa',
        'T10.ROC_LOPO_scores':'T09.HB1.oof_predictions',
        'T10.extended_overlap_header':'T08.preflight.extended_patient_header_overlap',
        'T10.T06_L_fulltext':'T06.L.fulltext_review',
    }
    # More complete keys enumerated from the locked schemas.
    for task in ('T07',):
        for ha in ('HA1','HA2','HA3'):
            for attr in ('ci95_block10','ci95_block20','ci95_block40','p_raw_block10','per_psg'):
                needed[f'{task}.{ha}.{attr}']=f'{task}.{ha}.{attr}'
    for model in ('M2','M1','M0'):
        for name in ('HB3','S4'):
            for attr in ('rho_pooled','ci95','p_raw','tau2','I2_percent'):
                needed[f'T09.{name}.{model}.{attr}']=f'T09.{name}.{model}.pooled.{attr}'
            needed[f'T09.{name}.{model}.per_psg']=f'T09.{name}.{model}.per_psg'
    for model in ('M1','M2'):
        for domain in ('hmc_test','psgipa'):
            needed[f'T08.{domain}.{model}']=f'T08.{domain}.{model}'
        for attr in ('n_params','best_epoch','best_val_kappa','train_wall_s'):
            needed[f'T08.{model}.{attr}']=f'T08.freeze_train.{model}.{attr}'
        for method in ('a_raw','b_source_temperature','c_target_lopo'):
            for metric in ('soft_nll','soft_brier','soft_ece'):
                needed[f'T09.HB2.{model}.{method}.{metric}']=f'T09.HB2.models.{model}.overall.{method}.{metric}'
        for attr in ('target_lopo_folds','source_temperature','per_psg','comparisons'):
            needed[f'T09.HB2.{model}.{attr}']=f'T09.HB2.models.{model}.{attr}'
    return needed


def _npz(path:Path,cols:list[str])->dict:
    with np.load(path,allow_pickle=False) as f:
        for col in cols:
            if col not in f:raise KeyError(f'VISUAL_NPZ_MISSING={path.name}:{col}')
        return {col:f[col] for col in cols}


def _visual_data(cache:Path,reg:dict)->None:
    """Produce ONLY descriptive graphics data. No new inference or refitting."""
    if not all((cache/filename).exists() for filename in ASSET_FILES.values()):
        reg['visual_status']='MISSING_NPZ_INPUT';return
    v=_npz(cache/ASSET_FILES['VOTES'],['V_man','V_semi','a','psg_id','epoch_idx'])
    ids=np.asarray(v['psg_id']).astype(str); ix=np.asarray(v['epoch_idx']).astype(int)
    if len(ix)!=int(get(reg,'T07.sample.included_epochs')):
        raise RuntimeError('REGISTRY_VISUAL_T07_EPOCH_COUNT_MISMATCH')
    stages=np.arange(5)
    votes_m=np.stack([(v['V_man']==k).sum(axis=1) for k in stages],axis=1)
    votes_s=np.stack([(v['V_semi']==k).sum(axis=1) for k in stages],axis=1)
    den_m=votes_m.sum(1);den_s=votes_s.sum(1)
    q_m=votes_m/den_m[:,None];q_s=votes_s/den_s[:,None]
    with np.errstate(divide='ignore',invalid='ignore'):
        hm=-np.where(q_m>0,q_m*np.log2(q_m),0).sum(1)
        hs=-np.where(q_s>0,q_s*np.log2(q_s),0).sum(1)
    top=votes_m.max(1); majority=votes_m.argmax(1)
    tied=(votes_m==top[:,None]).sum(1)>1
    majority[tied]=-1
    s7=(majority>=0)&(v['a']!=majority)&(top>=7)
    if np.sum(s7)!=int(get(reg,'T07.HA3.s7_n')):
        raise RuntimeError('REGISTRY_VISUAL_S7_MISMATCH')
    samples=get(reg,'T07.sample.per_psg')
    if samples==MISSING:raise RuntimeError('REGISTRY_T07_SAMPLE_MISSING')
    median_name=sorted(samples,key=lambda k:int(samples[k]['total']))[len(samples)//2]
    p=ids==median_name
    hash_votes=reg['assets']['VOTES']['sha256'];file_votes=ASSET_FILES['VOTES']
    def r(key,val,desc):register_visual(reg['entries'],'VIS.'+key,val,file_votes,hash_votes,desc)
    r('median_psg_id',median_name,'median recording by total PSG epoch count')
    r('hypnodensity.epoch_idx',ix[p].astype(int).tolist(),'frozen T07 included original epochs')
    r('hypnodensity.manual',q_m[p].round(7).tolist(),'manual 5 class vote fractions')
    r('hypnodensity.semi',q_s[p].round(7).tolist(),'semi 5 class vote fractions')
    r('hypnodensity.auto',v['a'][p].astype(int).tolist(),'automatic stage code')
    # Visible plot descriptives only; these do not enter inferential tables.
    rate={}
    for name in sorted(set(ids)):
        take=(ids==name)&s7; lo=np.flatnonzero(take)
        if not len(lo):continue
        auto=v['a'][lo].astype(int); man=majority[lo]
        fman=q_m[lo,auto]; fsemi=q_s[lo,auto]
        gman=q_m[lo,man]; gsemi=q_s[lo,man]
        rate[name]={'n':int(len(lo)),'auto_man':float(fman.mean()),'auto_semi':float(fsemi.mean()),
                    'majority_man':float(gman.mean()),'majority_semi':float(gsemi.mean())}
    r('S7_rates_by_psg',rate,'descriptive S7 vote fraction by PSG (no inference)')
    hist={}
    for k,stage in enumerate(STAGES):
        take=majority==k
        hist[stage]={'manual':np.asarray(hm[take],np.float32).round(5).tolist(),
                     'semi':np.asarray(hs[take],np.float32).round(5).tolist()}
    r('entropy_by_stage',hist,'epoch entropy distributions for violin visual only')
    # HB1 OOF curves were not saved: do not re-fit logistic models for a figure.
    reg['visual_status']='PASS_DESCRIPTIVE_FROM_FROZEN_NPZ'
    # Store reliability diagram bins by applying FROZEN calibration only.
    t08=_npz(cache/ASSET_FILES['M12_PSG'],['psg_id','epoch_idx','M2_logits','M2_probs'])
    idx08={(str(name),int(j)):i for i,(name,j) in enumerate(zip(t08['psg_id'],t08['epoch_idx']))}
    keys=[(str(name),int(j)) for name,j in zip(ids,ix)]
    if any(k not in idx08 for k in keys):
        reg['visual_reliability_status']='MISSING_ALIGNED_T08';return
    raw=t08['M2_probs'][[idx08[k] for k in keys]].astype(float)
    logit=t08['M2_logits'][[idx08[k] for k in keys]].astype(float)
    temp=get(reg,'T09.HB2.models.M2.source_temperature.T')
    folds=get(reg,'T09.HB2.models.M2.target_lopo_folds')
    if temp==MISSING or folds==MISSING:
        reg['visual_reliability_status']='MISSING_FROZEN_CALIB_PARAMS';return
    from scipy.special import softmax
    src=softmax(logit/float(temp),axis=1)
    cal=np.empty_like(raw)
    for fold in folds:
        mask=ids==str(fold['heldout'])
        if mask.any():cal[mask]=softmax(logit[mask]/float(fold['T'])+np.asarray(fold['b']),axis=1)
    reliability={}
    for label,pred in [('raw',raw),('source_temperature',src),('target_lopo',cal)]:
        binned=[]
        for j in range(5):
            bins=np.minimum((pred[:,j]*10).astype(int),9)
            by=[]
            for k in range(10):
                take=bins==k
                by.append({'n':int(take.sum()),'confidence':float(pred[take,j].mean()) if take.any() else None,
                           'soft_target':float(q_m[take,j].mean()) if take.any() else None})
            binned.append(by)
        reliability[label]=binned
    r('reliability_M2',reliability,'fixed T04 classwise reliability bins, no calibration fitting')
    reg['visual_reliability_status']='PASS_FROZEN_CALIBRATION_ONLY'


def build_registry(cache:Path,output:Path)->dict:
    if output.exists():raise FileExistsError('T10_REGISTRY_EXISTS_NO_OVERWRITE')
    data={'schema':'P10-T10_REGISTRY_V1','entries':{},'sources':{},'assets':{},
          'missing':[],'reporting_policy':'count 1-9 displayed as <10; derived figure-only data traceable to frozen NPZ',
          'analysis_performed':False,'network_training':False}
    for tag,filename in SOURCE_FILES.items():
        path=cache/filename
        if not path.is_file():
            data['sources'][tag]={'source_file':filename,'status':MISSING}
            continue
        digest=sha(path)
        data['sources'][tag]={'source_file':filename,'sha256':digest,'status':'AVAILABLE'}
        content=json.loads(path.read_text(encoding='utf8'))
        add_entry(data['entries'],tag,content,filename,'$',digest)
    for tag,filename in ASSET_FILES.items():
        path=cache/filename
        data['assets'][tag]={'source_file':filename,'sha256':sha(path),'status':'AVAILABLE'} if path.exists() else {'source_file':filename,'status':MISSING}
    for key,sourcekey in required_keys(data).items():
        if get(data,sourcekey)==MISSING:
            data['missing'].append({'key':key,'expected_registry_path':sourcekey,
                                    'status':MISSING,'reason':'not present in frozen source JSON'})
    _visual_data(cache,data)
    # Add explicit visual gaps: no silent substitution of AUC bar for ROC curve.
    if get(data,'T09.HB1.oof_predictions')==MISSING:
        data['missing'].append({'key':'FIG4B_ROC_CURVE','expected_registry_path':'T09.HB1.oof_predictions',
                                'status':MISSING,'reason':'T09 saved AUROC but not out-of-fold ROC coordinates'})
    # Reconcile source hashes in frozen T09 and other result metadata if available.
    data['registry_status']='AVAILABLE_WITH_MISSING' if data['missing'] else 'COMPLETE'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    md=output.with_suffix('.md')
    with md.open('x',encoding='utf8') as f:
        f.write('# P10-T10 Data Registry\n\n')
        f.write('Every value is sourced from a frozen artifact. MISSING means not reported; no reconstruction was performed.\n\n')
        f.write('| Key | Value | Source | SHA256 |\n|---|---|---|---|\n')
        for key,entry in sorted(data['entries'].items()):
            val=entry['value'];short=json.dumps(val,ensure_ascii=False,default=str)
            if len(short)>120:short=short[:117]+'...'
            short=short.replace('|','\\|').replace('\n',' ')
            f.write(f'| `{key}` | {short} | `{entry["source_file"]}` | `{entry["source_sha256"][:12]}` |\n')
        f.write('\n## Missing requested fields\n\n')
        for row in data['missing']:
            f.write(f'- `{row["key"]}`: MISSING ({row["expected_registry_path"]})\n')
        f.write('\n## Source hashes\n\n')
        for name,row in data['sources'].items():f.write(f'- {name}: {row.get("sha256", "MISSING")}\n')
    return data


def load_registry(path:Path,cache:Path,verify=True)->dict:
    reg=json.loads(path.read_text(encoding='utf8'))
    if verify:
        for group in ('sources','assets'):
            for name,item in reg[group].items():
                if item.get('status')!='AVAILABLE':continue
                path2=cache/item['source_file']
                if not path2.is_file() or sha(path2)!=item['sha256']:
                    raise RuntimeError(f'T10_G7_HASH_MISMATCH={group}:{name}')
    return reg


def validate_registry(reg:dict)->None:
    all_sources={s['source_file']:s['sha256'] for s in
                 list(reg['sources'].values())+list(reg['assets'].values()) if s.get('status')=='AVAILABLE'}
    for key,e in reg['entries'].items():
        if e['key']!=key or e['source_file'] not in all_sources or e['source_sha256']!=all_sources[e['source_file']]:
            raise ValueError(f'T10_G7_ENTRY_SOURCE_MISMATCH={key}')
