"""P10-T11 post hoc phase A. Source data remain immutable.

Implements E4, E1, E2, E13, E5, E8(M2), E9, E12,
and transparent Holm-convention sensitivity. This is NOT complete T11:
E6 clinical metrics, E3b/YASA and E7/E10/E11 remain deferred.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

SEED = 42
B = 10_000
R = 2_000
STAGES = ('W', 'N1', 'N2', 'N3', 'REM')
EXPECTED_HASH = {
    'cache/t07_partA.json': 'ee57b3d8969b207676ed05f6ab0484792eaaaf6d2ce1ddaeadb105c069d7db83',
    'cache/t08_metrics.json': 'e4c2b46defefd26fd4265106f998f6312aecb125116d93c3538f76019327f297',
    'cache/t09_partB.json': '33c911a8a622306f5d8b50c67235f13e525cd691ba4d95d98cca9d8263a4a1d6',
    'cache/t10b_recovered.json': 'e9329b57f2a07d8248850206897fe5f38b54dcd99e0e58537b2e0d50c44514d2',
    'cache/t07_votes.npz': 'f66610b12ce0ef4613baccbac1c4161918b4de5f65910be3675b65fd694d0be4',
    'cache/t08_pred_psgipa.npz': 'f82ed8e020b3fa8a3c590e39403e31ef664bdf80522c424d9d186d573b79dc69',
    'cache/t09_hb1_oof.npz': 'e50aa051ef98f01a8921dfdde403aeed6cde03c8575b806f1682161d8ed2bc94',
    'cache/t10_registry.json': '684f7f6836d648d9337b3fd483fa8ead62e4aaf9fade1f914bfeb7e9adf213a3',
    'cache/t10_registry.md': '3478b593e15f06afa4f70f56e5aa1deb816e036264569e8fbd6547ac302a2697',
    'src/audit_t06.py': 'fab9eea545db831d32bd320cf7e2963e14f345ab15eef0a13e3810848b38a3cf',
    'src/partA_t07.py': '453c34dcc3abfb994d9cc2d95cf4d136094d1593f8fd41f6a19f9cad6081bda4',
    'src/partB_t09.py': '15d8f91a1d09ae2071f96466e238a2ed286d9e9f1709a643d1f35c4f7a833a6a',
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def redact_count(n: int) -> int | str:
    n = int(n)
    return '<10' if 0 < n < 10 else n


def json_file(path: Path) -> dict:
    with path.open('r', encoding='utf8') as f:
        return json.load(f)


def frozen_files(root: Path) -> dict[str, str]:
    result = {}
    for rel, expected in EXPECTED_HASH.items():
        p = root / rel
        if not p.is_file():
            raise FileNotFoundError(f'T11_MISSING_FROZEN={rel}')
        got = sha256(p)
        if got != expected:
            raise RuntimeError(f'T11_FROZEN_SHA_MISMATCH={rel};expected={expected};observed={got}')
        result[rel] = got
    return result


def load_inputs(root: Path) -> tuple[dict, dict, dict]:
    t07 = json_file(root/'cache/t07_partA.json')
    t09 = json_file(root/'cache/t09_partB.json')
    with np.load(root/'cache/t07_votes.npz', allow_pickle=False) as file:
        keys = ('V_man','V_semi','a','psg_id','epoch_idx')
        if not set(keys).issubset(file.files):
            raise ValueError('T11_T07_NPZ_KEYS_MISSING')
        v = {k: file[k].copy() for k in keys}
    with np.load(root/'cache/t08_pred_psgipa.npz', allow_pickle=False) as file:
        keys = ('M2_probs','psg_id','epoch_idx')
        if not set(keys).issubset(file.files):
            raise ValueError('T11_T08_NPZ_KEYS_MISSING')
        m2 = {k: file[k].copy() for k in keys}
    return t07, t09, {'v':v,'m2':m2}


def entropy(counts: np.ndarray) -> np.ndarray:
    c = counts.astype(np.float64)
    den = c.sum(axis=1, keepdims=True)
    q = np.divide(c, den, out=np.zeros_like(c), where=den>0)
    with np.errstate(divide='ignore', invalid='ignore'):
        return -(np.where(q>0, q*np.log2(q), 0.)).sum(axis=1)


def prepare(v: dict, totals: dict[str,int]) -> dict:
    vm = np.asarray(v['V_man']); vs = np.asarray(v['V_semi'])
    auto = np.asarray(v['a']); ids = np.asarray(v['psg_id']).astype(str)
    epoch = np.asarray(v['epoch_idx'])
    n = len(auto)
    if n == 0 or vm.shape != (n,12) or vs.shape != (n,12) or ids.shape != (n,) or epoch.shape != (n,):
        raise ValueError('T11_VOTE_SHAPE_MISMATCH')
    if any(not np.isin(a, [-1,0,1,2,3,4]).all() for a in (vm,vs)) or not np.isin(auto,range(5)).all():
        raise ValueError('T11_VOTE_DOMAIN_INVALID')
    names = sorted(set(ids))
    if len(names) != 5 or set(names) != set(totals):
        raise ValueError('T11_PSG_ID_MISMATCH')
    lookup = {}
    timelines = []
    for name in names:
        loc = np.flatnonzero(ids == name)
        grid_idx = epoch[loc].astype(int)
        total = totals[name]
        if not len(loc) or not np.array_equal(np.unique(grid_idx), grid_idx) or np.any(grid_idx < 0) or np.any(grid_idx >= total):
            raise ValueError('T11_EPOCH_ALIGNMENT_INVALID='+name)
        timeline = np.full(total, -1, dtype=np.int64)
        timeline[grid_idx] = loc
        lookup[name] = loc
        timelines.append(timeline)
    cm = np.stack([(vm == k).sum(1) for k in range(5)],axis=1)
    cs = np.stack([(vs == k).sum(1) for k in range(5)],axis=1)
    nm, ns = cm.sum(1), cs.sum(1)
    if np.any(nm < 10) or np.any(ns < 10):
        raise ValueError('T11_ELIGIBLE_10_VOTE_MINIMUM_CHANGED')
    top = cm.max(axis=1)
    is_tie = (cm==top[:,None]).sum(axis=1) != 1
    majority = cm.argmax(axis=1).astype(np.int8)
    majority[is_tie] = -1
    s7 = (~is_tie) & (majority!=auto) & (top>=7)
    s10 = (~is_tie) & (majority!=auto) & (top>=10)
    ix = np.arange(n)
    fman = cm[ix,auto]/nm
    fsemi = cs[ix,auto]/ns
    safe_m = np.maximum(majority,0)
    gman = cm[ix,safe_m]/nm
    gsemi = cs[ix,safe_m]/ns
    df = fsemi-fman
    dg = gsemi-gman
    do = -df-dg
    hman = entropy(cm)
    tert_thr = np.quantile(hman,[1/3,2/3])
    tert = np.where(hman<=tert_thr[0],0,np.where(hman<=tert_thr[1],1,2)).astype(np.int8)
    return {'vm':vm,'vs':vs,'auto':auto,'ids':ids,'epoch':epoch,'names':names,
            'lookup':lookup,'timelines':timelines,'cm':cm,'cs':cs,'nm':nm,'ns':ns,
            'majority':majority,'tie':is_tie,'top':top,'s7':s7,'s10':s10,
            'df':df,'dg':dg,'do':do,'hman':hman,'hsemi':entropy(cs),
            'tert':tert,'thresholds':tert_thr,'n':n}


def mean_pairwise(v: np.ndarray) -> float:
    kappas=[]
    for i in range(12):
        for j in range(i+1,12):
            keep = (v[:,i]>=0)&(v[:,j]>=0)
            if not keep.any():
                raise ValueError('T11_PAIRWISE_EMPTY')
            k = cohen_kappa_score(v[keep,i],v[keep,j],labels=list(range(5)))
            if not np.isfinite(k):
                raise ValueError('T11_PAIRWISE_KAPPA_UNDEFINED')
            kappas.append(float(k))
    return float(np.mean(kappas))


def fleiss(v: np.ndarray) -> tuple[float | None,int]:
    complete = np.all(v>=0,axis=1)
    sub = v[complete]
    if not len(sub):
        return None,0
    counts=np.stack([(sub==k).sum(1) for k in range(5)],axis=1)
    po=float(np.mean((counts*(counts-1)).sum(1)/(12*11)))
    share=counts.sum(0)/(12*len(sub))
    pe=float(np.sum(share**2))
    return (po-pe)/(1-pe) if pe<1 else None, len(sub)


def verify_baseline(a:dict,t07:dict,t09:dict) -> dict:
    if a['n'] != 5111 or int(a['s7'].sum())!=494 or int(a['s10'].sum())!=146:
        raise RuntimeError('T11_G1_N_OR_S7_S10_DRIFT')
    df=float(a['df'][a['s7']].mean())
    dg=float(a['dg'][a['s7']].mean())
    pm=mean_pairwise(a['vm']);ps=mean_pairwise(a['vs'])
    expected=(t07['S2']['mean_delta_f_S7']['estimate'],t07['S2']['mean_delta_g_S7']['estimate'],
              t07['R']['mean_66_pairwise_cohen_manual'],t07['R']['mean_66_pairwise_cohen_semi'])
    observed=(df,dg,pm,ps)
    if any(abs(x-y)>tol for x,y,tol in zip(observed,expected,(1e-9,1e-9,1e-3,1e-3))):
        raise RuntimeError('T11_G1_FROZEN_BASELINE_MISMATCH='+str(list(zip(observed,expected))))
    if int(a['tie'].sum())!=int(t07['D']['manual_majority_ties_excluded']):
        raise RuntimeError('T11_G1_TIE_COUNT_MISMATCH')
    if int(t09['sample']['epochs'])!=a['n'] or t09['sample']['class_order']!=list(STAGES):
        raise RuntimeError('T11_G1_T09_SAMPLE_CLASS_ORDER_MISMATCH')
    if len(a['lookup'])!=5 or t07['sample']['included_epochs']!=a['n']:
        raise RuntimeError('T11_G1_PSG_SAMPLE_MISMATCH')
    if not np.allclose(np.quantile(a['hman'],[1/3,2/3]),t07['HA2']['thresholds'],atol=1e-9,rtol=0):
        raise RuntimeError('T11_G1_TERTILE_THRESHOLD_MISMATCH')
    return {'status':'PASS','n_epochs':a['n'],'n_psg':5,'S7':int(a['s7'].sum()),
            'S10':int(a['s10'].sum()),'delta_f_S7':df,'delta_g_S7':dg,
            'pairwise_kappa_manual':pm,'pairwise_kappa_semi':ps,
            'majority_ties':int(a['tie'].sum()),'class_order':list(STAGES)}


def align_m2(a:dict,m2:dict) -> np.ndarray:
    src=list(zip(np.asarray(m2['psg_id']).astype(str),np.asarray(m2['epoch_idx']).astype(int)))
    if len(src)!=len(set(src)):
        raise ValueError('T11_M2_DUPLICATE_EPOCH_KEY')
    pos={key:i for i,key in enumerate(src)}
    target=list(zip(a['ids'],a['epoch'].astype(int)))
    if not all(key in pos for key in target):
        raise RuntimeError('T11_M2_MISSING_EPOCH_KEY')
    p=np.asarray(m2['M2_probs'],float)[[pos[key] for key in target]]
    if p.shape!=(a['n'],5) or not np.isfinite(p).all() or np.min(p)<-1e-7 or np.max(np.abs(p.sum(1)-1))>1e-5:
        raise ValueError('T11_M2_PROBABILITIES_INVALID')
    return p


def sample_indices(a:dict,rng:np.random.Generator,block:int=10) -> np.ndarray:
    parts=[]
    for which in rng.integers(0,5,size=5):
        grid=a['timelines'][int(which)]
        length=len(grid)
        starts=rng.integers(0,length,size=math.ceil(length/block))
        local=((starts[:,None]+np.arange(block)[None,:])%length).ravel()[:length]
        chosen=grid[local]
        parts.append(chosen[chosen>=0])
    return np.concatenate(parts)


def ci_for_mask(a:dict,mask:np.ndarray,values:np.ndarray,*,n_boot:int=B,block:int=10,seed:int=SEED) -> dict:
    rng=np.random.default_rng(seed)
    draws=np.full(n_boot,np.nan)
    for i in range(n_boot):
        ix=sample_indices(a,rng,block)
        choose=mask[ix]
        if np.any(choose):
            draws[i]=float(np.mean(values[ix][choose]))
    good=draws[np.isfinite(draws)]
    if len(good)<int(n_boot*0.95):
        return {'ci95':[None,None],'valid_replicates':int(len(good)),
                'B':n_boot,'block':block,'status':'INSUFFICIENT_VALID_REPLICATES'}
    return {'ci95':[float(x) for x in np.quantile(good,[.025,.975])],
            'valid_replicates':int(len(good)),'B':n_boot,'block':block,
            'two_stage_PSG_circular':True}


def ci_within_psg(a:dict,name:str,mask:np.ndarray,values:np.ndarray,*,n_boot:int=B,block:int=10,seed:int=SEED) -> dict | None:
    grid=a['timelines'][a['names'].index(name)]
    if not np.any(mask[a['lookup'][name]]):
        return None
    rng=np.random.default_rng(seed)
    length=len(grid)
    offsets=np.arange(block)
    draws=np.full(n_boot,np.nan)
    for i in range(n_boot):
        starts=rng.integers(0,length,size=math.ceil(length/block))
        ix=grid[((starts[:,None]+offsets[None,:])%length).ravel()[:length]]
        ix=ix[ix>=0]
        take=mask[ix]
        if take.any():draws[i]=float(values[ix][take].mean())
    good=draws[np.isfinite(draws)]
    if len(good)<.95*n_boot:
        return {'ci95':[None,None],'valid_replicates':int(len(good)),
                'status':'INSUFFICIENT_VALID_REPLICATES'}
    return {'ci95':[float(v) for v in np.quantile(good,[.025,.975])],
            'valid_replicates':len(good),'block':block,
            'method':'circular_epoch_blocks_within_single_PSG'}


def e4(a:dict,*,n_boot:int=B) -> dict:
    s=a['s7'];ix=np.flatnonzero(s)
    if not len(ix):
        raise ValueError('T11_E4_EMPTY_S7')
    observed={}
    for key in ('df','dg','do'):
        observed[key]={'pooled':float(a[key][s].mean()),
                       'per_psg':{name:{'n':redact_count(int(np.sum(s[a['lookup'][name]]))),
                                        'mean':(float(a[key][z][s[z]].mean()) if np.any(s[z]) else None),
                                        'bootstrap_block10':ci_within_psg(a,name,s,a[key],n_boot=n_boot)}
                                  for name,z in a['lookup'].items()},
                       'bootstrap_block10':ci_for_mask(a,s,a[key],n_boot=n_boot)}
    if any(observed[k]['bootstrap_block10']['ci95'][0] is None for k in ('df','dg','do')):
        raise RuntimeError('T11_E4_POOLED_BOOTSTRAP_INVALID')
    conservation=abs(sum(observed[k]['pooled'] for k in ('df','dg','do')))
    per_errors=[abs(sum(observed[k]['per_psg'][name]['mean'] for k in ('df','dg','do')))
                for name in a['names'] if all(observed[k]['per_psg'][name]['mean'] is not None for k in ('df','dg','do'))]
    if conservation>1e-12 or any(v>1e-12 for v in per_errors):
        raise RuntimeError('T11_G2_E4_CONSERVATION_FAIL')
    transitions=np.zeros((5,5),dtype=np.int64)
    for i in ix:
        u=a['vm'][i];v=a['vs'][i]
        valid=(u>=0)&(v>=0)
        np.add.at(transitions,(u[valid],v[valid]),1)
    table=[[redact_count(int(x)) for x in row] for row in transitions]
    auto=a['auto'][ix];maj=a['majority'][ix]
    groups={}
    for label,mat in [('manual',a['vm'][ix]),('semi',a['vs'][ix])]:
        valid=mat>=0
        denom=valid.sum()
        groups[label]={'auto':float(np.sum((mat==auto[:,None])&valid)/denom),
                       'majority':float(np.sum((mat==maj[:,None])&valid)/denom),
                       'other':float(np.sum(valid&(mat!=auto[:,None])&(mat!=maj[:,None]))/denom)}
        if abs(sum(groups[label].values())-1)>1e-12:
            raise RuntimeError('T11_E4_THREE_GROUP_CONSERVATION')
    return {'n_S7':int(len(ix)),'effects':observed,
            'max_conservation_abs_error':max([conservation]+per_errors),
            'paired_manual_to_semi_5x5':table,'stage_order':list(STAGES),
            'transition_unit':'paired scorer-epoch observations in S7, both labels valid',
            'transition_count':int(transitions.sum()),'target_groups':groups,
            'provisional':'Post hoc; transition matrix is scorer-paired within S7'}


def _null_summary(x:np.ndarray, observed:float|None,tail:str) -> dict:
    finite=x[np.isfinite(x)]
    if not len(finite):
        raise RuntimeError('T11_E1_ALL_NULL_SIMULATIONS_INVALID')
    q=np.quantile(finite,[.025,.975,.999])
    out={'null_mean':float(finite.mean()),'q025':float(q[0]),'q975':float(q[1]),
         'q999':float(q[2]),'n_valid':int(len(finite))}
    if observed is not None:
        count=int(np.sum(finite>=observed)) if tail=='greater' else int(np.sum(finite<=observed))
        out['observed']=float(observed)
        out['p_one_sided_addone']=(count+1)/(len(finite)+1)
        out['p_two_sided_centered_addone']=(int(np.sum(np.abs(finite-finite.mean())>=abs(observed-finite.mean())))+1)/(len(finite)+1)
        out['tail']=tail
    return out


def simulate_sessions(rng: np.random.Generator, n_valid: np.ndarray,
                      probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Independent multinomial sessions; preserve each epoch's valid-rater count."""
    n_valid = np.asarray(n_valid, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    if n_valid.ndim != 1 or probs.shape != (len(n_valid), 5):
        raise ValueError('T11_E1_SESSION_SHAPE_INVALID')
    if np.any(n_valid < 10) or np.any(n_valid > 12):
        raise ValueError('T11_E1_VOTE_COUNT_INVALID')
    if not np.isfinite(probs).all() or np.any(probs < 0) or not np.allclose(probs.sum(1), 1, atol=1e-10):
        raise ValueError('T11_E1_SESSION_P_INVALID')
    first = rng.multinomial(n_valid, probs)
    second = rng.multinomial(n_valid, probs)
    if not np.array_equal(first.sum(1), n_valid) or not np.array_equal(second.sum(1), n_valid):
        raise RuntimeError('T11_E1_VOTE_COUNT_NOT_PRESERVED')
    return first, second


def e1_null(a:dict,*,r:int=R,seed:int=SEED,posterior:bool=False) -> dict:
    counts=a['cm'].astype(float)
    n_valid=np.asarray(a['nm'],dtype=np.int64)
    p=counts/n_valid[:,None]
    ar=np.arange(a['n']); auto=a['auto']
    rng=np.random.default_rng(seed)
    sf=np.full(r,np.nan); sg=np.full(r,np.nan)
    s10f=np.full(r,np.nan); s10g=np.full(r,np.nan)
    size=np.zeros(r,dtype=int);size10=np.zeros(r,dtype=int)
    for b in range(r):
        if posterior:
            gamma=rng.gamma(shape=counts+0.5,scale=1.)
            pstar=gamma/gamma.sum(1,keepdims=True)
        else:
            pstar=p
        first,second=simulate_sessions(rng,n_valid,pstar)
        top=first.max(axis=1)
        ties=(first==top[:,None]).sum(1)!=1
        majority=first.argmax(axis=1)
        mask=(top>=7)&(~ties)&(majority!=auto)
        s10mask=(top>=10)&(~ties)&(majority!=auto)
        f=second[ar,auto]/n_valid - first[ar,auto]/n_valid
        g=second[ar,majority]/n_valid - first[ar,majority]/n_valid
        size[b]=int(mask.sum());size10[b]=int(s10mask.sum())
        if mask.any():
            sf[b]=float(f[mask].mean());sg[b]=float(g[mask].mean())
        if s10mask.any():
            s10f[b]=float(f[s10mask].mean());s10g[b]=float(g[s10mask].mean())
    if np.sum(np.isfinite(sf))<int(0.95*r) or np.sum(np.isfinite(s10f))<int(0.95*r):
        raise RuntimeError('T11_E1_NULL_UNSTABLE_OR_EMPTY_SUBSETS')
    s7=a['s7'];s10=a['s10']
    return {'simulation':'Dirichlet_posterior_count_plus_0p5' if posterior else 'empirical_pman_multinomial',
            'seed':seed,'R':r,'session1_and_session2':'independent_multinomial_with_observed_n_valid_per_epoch',
            'n_valid_vote_histogram':{str(i):redact_count(np.sum(n_valid==i)) for i in (10,11,12)},
            'S7star':'session1_unique_majority_count_ge7_and_diff_from_auto',
            'S10star':'session1_unique_majority_count_ge10_and_diff_from_auto',
            'S7star_mean_n':float(np.mean(size)),'S10star_mean_n':float(np.mean(size10)),
            'S7star_n_quantile_025_975':[float(v) for v in np.quantile(size,[.025,.975])],
            'S7_delta_f':_null_summary(sf,float(a['df'][s7].mean()),'greater'),
            'S7_delta_g':_null_summary(sg,float(a['dg'][s7].mean()),'less'),
            'S10_delta_f':_null_summary(s10f,float(a['df'][s10].mean()) if s10.any() else None,'greater'),
            'S10_delta_g':_null_summary(s10g,float(a['dg'][s10].mean()) if s10.any() else None,'less'),
            'note':'S7star selected in simulated session 1; each session preserves the per-epoch number of valid manual raters. Observed effects are never simulated effects.'}


def _e2_stats(a:dict,mask:np.ndarray) -> dict:
    vm,vs,au=a['vm'],a['vs'],a['auto']
    rows=[]
    pooled=np.zeros(3,dtype=np.int64);all_reversal=(0,0)
    for j in range(12):
        valid=mask & (vm[:,j]>=0)&(vs[:,j]>=0)&(vm[:,j]!=au)
        accept=int(np.sum(valid & (vs[:,j]==au)))
        retain=int(np.sum(valid & (vs[:,j]==vm[:,j])))
        other=int(np.sum(valid & (vs[:,j]!=au)&(vs[:,j]!=vm[:,j])))
        total=int(valid.sum())
        if accept+retain+other!=total:
            raise RuntimeError('T11_G4_E2_PROBABILITY_CONSERVATION')
        pooled+=np.array([accept,retain,other])
        reversal=mask&(vm[:,j]==au)&(vm[:,j]>=0)&(vs[:,j]>=0)
        nreverse=int(reversal.sum());reversals=int(np.sum(reversal&(vs[:,j]!=au)))
        all_reversal=(all_reversal[0]+reversals,all_reversal[1]+nreverse)
        rows.append({'scorer':j+1,'n':redact_count(total),'acceptance':accept/total if total else None,
                     'retention':retain/total if total else None,'third_label':other/total if total else None,
                     'reversal':reversals/nreverse if nreverse else None,
                     'reversal_denominator':redact_count(nreverse)})
    denom=int(pooled.sum())
    if denom==0:
        return {'n':0,'scorers':rows,'pooled':None}
    metrics=('acceptance','retention','third_label')
    summary={name:float(pooled[i]/denom) for i,name in enumerate(metrics)}
    if abs(sum(summary.values())-1)>1e-12:
        raise RuntimeError('T11_G4_E2_POOLED_CONSERVATION')
    ranges={name:{'median':float(np.median(values)), 'min':float(np.min(values)), 'max':float(np.max(values))}
            for name in (*metrics,'reversal')
            if (values:=[r[name] for r in rows if r[name] is not None])}
    summary['reversal']=all_reversal[0]/all_reversal[1] if all_reversal[1] else None
    return {'n_scorer_epoch':redact_count(denom),'scorers':rows,'pooled':summary,'scorer_distribution':ranges,
            'reversal_n':redact_count(all_reversal[1])}


def e2(a:dict) -> dict:
    all_mask=np.ones(a['n'],dtype=bool)
    unanimous_other=[]
    for j in range(12):
        other=np.delete(a['vm'],j,axis=1)
        # Director E2(d): all 11 other manual raters agree WITH scorer j.
        same=(other>=0).all(axis=1) & np.all(other==other[:,:1],axis=1) & (other[:,0]==a['vm'][:,j])
        unanimous_other.append(same)
    # Other-11 unanimity is scorer-specific; a pooled epoch mask is invalid.
    out={'all_manual_disagree':_e2_stats(a,all_mask),
         'S7':_e2_stats(a,a['s7'])}
    vm,vs,au=a['vm'],a['vs'],a['auto']
    # Director E2(a): unconditional P(semi_k=auto) across analytic epochs.
    overall_rows=[]; matched_total=0; valid_total=0
    for j in range(12):
        valid=(vs[:,j]>=0)
        n=int(valid.sum())
        matches=int(np.sum(valid&(vs[:,j]==au)))
        matched_total+=matches;valid_total+=n
        overall_rows.append({'scorer':j+1,'n_valid':redact_count(n),
                             'p_semi_eq_auto':matches/n if n else None})
    scores=[row['p_semi_eq_auto'] for row in overall_rows if row['p_semi_eq_auto'] is not None]
    out['all_epochs_semi_auto_match']={
        'scorers':overall_rows,
        'pooled':matched_total/valid_total if valid_total else None,
        'scorer_distribution':{'median':float(np.median(scores)),'min':float(np.min(scores)),'max':float(np.max(scores))} if scores else None,
        'n_valid_scorer_epochs':redact_count(valid_total)}
    for name,expected_flag in [('unanimous_other11_same_as_manual',True),('remaining_after_unanimous_other11',False)]:
        rows=[];pooled=np.zeros(3,dtype=np.int64)
        for j in range(12):
            use=(unanimous_other[j] if expected_flag else ~unanimous_other[j])
            valid=use&(vm[:,j]>=0)&(vs[:,j]>=0)&(vm[:,j]!=au)
            counts=np.array([np.sum(valid&(vs[:,j]==au)),np.sum(valid&(vs[:,j]==vm[:,j])),
                             np.sum(valid&(vs[:,j]!=au)&(vs[:,j]!=vm[:,j]))],dtype=int)
            if counts.sum()!=np.sum(valid):
                raise RuntimeError('T11_G4_E2_UNANIMOUS_CONSERVATION')
            pooled+=counts
            n=int(counts.sum())
            rows.append({'scorer':j+1,'n':redact_count(n),
                         'acceptance':float(counts[0]/n) if n else None,
                         'retention':float(counts[1]/n) if n else None,
                         'third_label':float(counts[2]/n) if n else None})
        n=int(pooled.sum())
        summary={k:float(pooled[i]/n) if n else None
                 for i,k in enumerate(('acceptance','retention','third_label'))}
        distributions={}
        for metric in ('acceptance','retention','third_label'):
            vals=[float(x[metric]) for x in rows if x[metric] is not None]
            distributions[metric]=({'median':float(np.median(vals)),
                                    'min':float(np.min(vals)),'max':float(np.max(vals))}
                                   if vals else None)
        if n and abs(sum(summary.values())-1)>1e-12:
            raise RuntimeError('T11_G4_E2_UNANIMOUS_POOLED_CONSERVATION')
        out[name]={'n_scorer_epoch':redact_count(n),'scorers':rows,
                   'pooled':summary,'scorer_distribution':distributions}
    out['definition']="Acceptance/retention/third conditional on manual != auto and both votes valid. Confident subgroup: all other 11 manual votes valid and equal to the index scorer's manual label."
    return out


def unanimous_auto_mask(a:dict) -> np.ndarray:
    """Director E13: every VALID semi vote equals auto; invalid votes ignored."""
    semi=np.asarray(a['vs'])
    auto=np.asarray(a['auto'])
    if semi.ndim!=2 or semi.shape[1]!=12 or len(auto)!=len(semi):
        raise ValueError('T11_E13_SHAPE_MISMATCH')
    if np.any((semi>=0).sum(axis=1)<10):
        raise ValueError('T11_E13_INELIGIBLE_EPOCH')
    return np.all((semi<0)|(semi==auto[:,None]),axis=1)


def e13_descriptive(a:dict) -> dict:
    u=unanimous_auto_mask(a)
    keep=~u
    if not np.any(keep):
        raise RuntimeError('T11_E13_NON_U_EMPTY')
    man=a['vm'][keep];semi=a['vs'][keep]
    pm=mean_pairwise(man);ps=mean_pairwise(semi)
    paired=np.all(man>=0,axis=1)&np.all(semi>=0,axis=1)
    fm,nman=fleiss(man[paired]);fs,nsemi=fleiss(semi[paired])
    if nman!=nsemi:
        raise RuntimeError('T11_E13_FLEISS_DENOMINATORS_DIFFER')
    if nman==0 or fm is None or fs is None:
        raise RuntimeError('T11_E13_FLEISS_NO_COMPLETE_PAIRED_EPOCHS_OR_UNDEFINED')
    return {'status':'DIRECTOR_E13_IMPLEMENTED',
            'U_n':redact_count(int(u.sum())),'non_U_n':int(keep.sum()),
            'U_definition':'every valid semi vote equals auto (invalid votes ignored; >=10 valid required)',
            'non_U_pairwise_manual':pm,'non_U_pairwise_semi':ps,
            'non_U_pairwise_difference':ps-pm,
            'non_U_fleiss_manual':fm,'non_U_fleiss_semi':fs,
            'n_complete_paired_epochs_for_fleiss':redact_count(nman),
            'fleiss_definition':'same complete-case non-U epochs for manual/semi; 12 valid votes in both',
            'pairwise_definition':'non-U epochs; per-pair valid votes for each session as in T07 frozen baseline'}


def e5(a:dict,*,r:int=1000,seed:int=SEED) -> dict:
    rng=np.random.default_rng(seed)
    strata={'all':np.ones(a['n'],bool),'S7':a['s7']}
    for j in range(3):strata[f'Hman_tertile_{j+1}']=a['tert']==j
    draws={k:[] for k in strata};ties={k:[] for k in strata}
    for _ in range(r):
        perm=rng.permutation(12)
        labels=[];tie_flags=[]
        for group in (perm[:6],perm[6:]):
            vote=a['vm'][:,group]
            c=np.stack([(vote==k).sum(1) for k in range(5)],axis=1)
            top=c.max(1)
            tie=((c==top[:,None]).sum(1)!=1)|(top==0)
            majority=c.argmax(1)
            labels.append(majority);tie_flags.append(tie)
        valid=~(tie_flags[0]|tie_flags[1])
        for name,mask in strata.items():
            use=mask&valid
            draws[name].append(float(np.mean(labels[0][use]!=labels[1][use])) if use.any() else np.nan)
            ties[name].append(float(np.sum(mask&~valid)/max(1,int(mask.sum()))))
    out={'seed':seed,'R':r,'definition':'two randomly split groups of six manual raters; unique plurality required in each group',
         'strata':{}}
    for name in strata:
        v=np.array(draws[name],float);v=v[np.isfinite(v)]
        if not len(v):
            out['strata'][name]={'status':'NO_SPLIT_WITH_UNTIED_GROUPS','n_valid_splits':0,
                                 'n_epochs_in_stratum':redact_count(int(strata[name].sum()))}
            continue
        out['strata'][name]={'mean_disagreement':float(np.mean(v)),
                             'median_disagreement':float(np.median(v)),
                             'quantile_025_975':[float(z) for z in np.quantile(v,[.025,.975])],
                             'mean_tie_exclusion_fraction':float(np.mean(ties[name])),
                             'n_valid_splits':len(v),'n_epochs_in_stratum':redact_count(int(strata[name].sum()))}
    return out


def e9(a:dict) -> dict:
    rows=[]
    for i,from_stage in enumerate(STAGES):
        for j,to_stage in enumerate(STAGES):
            mask=a['s7']&(a['majority']==i)&(a['auto']==j)
            n=int(mask.sum())
            rows.append({'manual_majority':from_stage,'auto':to_stage,'n':redact_count(n),
                         'delta_f':float(a['df'][mask].mean()) if n>=20 else None,
                         'reportable_n_ge20':bool(n>=20)})
    return {'n_S7':int(a['s7'].sum()),'pairs':rows,
            'note':'Only n>=20 pairs receive delta_f; cells with n=1..9 suppressed.'}


def distance_to_auto_change(a:dict) -> np.ndarray:
    out=np.full(a['n'],np.inf)
    for name in a['names']:
        loc=a['lookup'][name]
        ix=a['epoch'][loc].astype(int);yy=a['auto'][loc]
        valid_neighbor=np.diff(ix)==1
        changed=np.flatnonzero(valid_neighbor&(np.diff(yy)!=0))
        if not len(changed):continue
        sites=np.unique(np.r_[ix[changed],ix[changed+1]])
        pos=np.searchsorted(sites,ix)
        left=sites[np.clip(pos-1,0,len(sites)-1)]
        right=sites[np.clip(pos,0,len(sites)-1)]
        out[loc]=np.minimum(abs(ix-left),abs(ix-right))
    return out


def e12(a:dict,*,n_boot:int=B) -> dict:
    dist=distance_to_auto_change(a)
    bins=(('0_1',dist<=1),('2_5',(dist>=2)&(dist<=5)),('gt5',(dist>5)&np.isfinite(dist)))
    result={}
    for name,mask in bins:
        keep=mask&a['s7'];n=int(keep.sum())
        result[name]={'n':redact_count(n),'delta_f':float(a['df'][keep].mean()) if n else None,
                      'delta_g':float(a['dg'][keep].mean()) if n else None}
        if n>=20:
            result[name]['ci_delta_f']=ci_for_mask(a,keep,a['df'],n_boot=n_boot)
            result[name]['ci_delta_g']=ci_for_mask(a,keep,a['dg'],n_boot=n_boot)
    return {'strata':result,'n_S7':int(a['s7'].sum()),
            'transition_definition':'auto label changes only across consecutive original PSG 30s epochs; no joins across excluded gaps',
            'without_observed_transition_distance_infinite':int(np.sum(~np.isfinite(dist)))}


def e8_m2(a:dict,m2_probs:np.ndarray,*,n_boot:int=B) -> dict:
    pred=m2_probs.argmax(1)
    labels={'manual_majority':a['s7']&(pred==a['majority']),
            'auto':a['s7']&(pred==a['auto']),
            'neither':a['s7']&(pred!=a['auto'])&(pred!=a['majority'])}
    if sum(int(mask.sum()) for mask in labels.values())!=int(a['s7'].sum()):
        raise RuntimeError('T11_E8_MODEL_ARGMAX_PARTITION_FAIL')
    groups={}
    for name,mask in labels.items():
        n=int(mask.sum())
        item={'n':redact_count(n),'delta_f':float(a['df'][mask].mean()) if n else None,
              'delta_g':float(a['dg'][mask].mean()) if n else None}
        if n>=20:
            item['ci_delta_f']=ci_for_mask(a,mask,a['df'],n_boot=n_boot)
            item['ci_delta_g']=ci_for_mask(a,mask,a['dg'],n_boot=n_boot)
        groups[name]=item
    return {'model':'M2','n_S7':int(a['s7'].sum()),'groups':groups,
            'M3_status':'NOT_RUN_YASA_NOT_INSTALLED_ON_PC_A'}


def holm(values: list[float]) -> list[float]:
    v=np.asarray(values,float)
    if np.any(~np.isfinite(v)) or np.any((v<0)|(v>1)):
        raise ValueError('T11_HOLM_INVALID_P')
    order=np.argsort(v,kind='stable')
    adjusted=np.zeros(len(v),float);max_so_far=0.
    for rank,index in enumerate(order):
        max_so_far=max(max_so_far,(len(v)-rank)*v[index])
        adjusted[index]=min(1.,max_so_far)
    return adjusted.tolist()


def holm_sensitivity(t07:dict,t09:dict) -> dict:
    family=['HA2','HA3','HA4','HB3']
    frozen=t09['Holm']
    if frozen['family']!=family or t07['HA2']['valid_bootstraps_block10']!=B or t07['HA3']['valid_bootstraps_block10']!=B:
        raise RuntimeError('T11_HOLM_FAMILY_OR_B_MISMATCH')
    raw=frozen['p_raw_from_frozen']
    original=[max(float(raw[i]),1/B) if i in (0,1) else float(raw[i]) for i in range(4)]
    if np.max(np.abs(np.asarray(holm(original))-frozen['p_adjusted_holm']))>1e-12:
        raise RuntimeError('T11_HOLM_FROZEN_REPLAY_MISMATCH')
    addone=[];counts=[]
    for i,value in enumerate(raw):
        if i<2:
            k=int(round(B*float(value)/2))
            if abs(2*k/B-float(value))>1e-10:
                raise RuntimeError('T11_HOLM_CANNOT_RECOVER_BOOTSTRAP_TAIL_COUNT')
            counts.append(k)
            addone.append(min(1.,2*(k+1)/(B+1)))
        else:
            counts.append(None)
            addone.append(float(value))
    return {'family':family,'original_p_used':original,'original_Holm':holm(original),
            'addone_p_used':addone,'addone_Holm':holm(addone),
            'smaller_tail_counts_for_bootstrap_tests':counts,
            'note':'HA2/HA3 have 10,000 valid sign-bootstrap replicates. HA4 exact signed-rank and HB3 analytic Fisher-z p-values do not use the bootstrap add-one formula.'}


def compute_phase_a(a:dict,t07:dict,t09:dict,m2:np.ndarray, *, b:int=B,r:int=R) -> dict:
    if b!=B or r!=R:
        raise ValueError('T11_OFFICIAL_REQUIRES_B10000_R2000')
    print('T11_PHASEA_COMPUTE=E4',flush=True)
    p4=e4(a,n_boot=b)
    print('T11_PHASEA_COMPUTE=E1_EMPIRICAL_AND_DIRICHLET',flush=True)
    p1={'empirical':e1_null(a,r=r,posterior=False),
        'dirichlet_sensitivity':e1_null(a,r=r,posterior=True)}
    print('T11_PHASEA_COMPUTE=E2',flush=True)
    p2=e2(a)
    print('T11_PHASEA_COMPUTE=E13_DESCRIPTIVE',flush=True)
    p13=e13_descriptive(a)
    print('T11_PHASEA_COMPUTE=E5',flush=True)
    p5=e5(a)
    print('T11_PHASEA_COMPUTE=E8_M2',flush=True)
    p8=e8_m2(a,m2,n_boot=b)
    print('T11_PHASEA_COMPUTE=E9',flush=True)
    p9=e9(a)
    print('T11_PHASEA_COMPUTE=E12',flush=True)
    p12=e12(a,n_boot=b)
    return {'task':'P10-T11','phase':'A_POSTHOC_PARTIAL','seed':SEED,
            'methods':{'B':B,'R':R,'block':10,'bootstrap':'resampled PSG then circular 10-epoch blocks on original PSG timelines'},
            'E4':p4,'E1':p1,'E2':p2,'E13':p13,'E5':p5,'E8_M2':p8,
            'E9':p9,'E12':p12,'Holm_sensitivity':holm_sensitivity(t07,t09),
            'status':'PARTIAL_ONLY_NOT_T11_ACCEPTANCE_PASS',
            'deferred':['E6 clinical metrics implementation (Director v0.4 supplied)',
                        'E3b M3/YASA requires dependency audit and raw 3-channel PSG',
                        'E7 M1/M2/M3, E10 jackknife, E11 scorer forest plot not yet implemented in phase A'],
            'no_neural_network_training':True,'verified_frozen_artifact_subset_modified':False}
