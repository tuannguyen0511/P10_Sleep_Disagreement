"""P10-T14 post hoc analyses. Read-only computations; no training/inference.

All vote/probability arrays are loaded from frozen cache. Functions return
aggregate results only; no epoch-level arrays are ever serialized.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, t as student_t

SEED = 42
B = 10_000
R = 2_000
STAGES = ('W', 'N1', 'N2', 'N3', 'REM')
METRICS = ('TST_min', 'SE_percent', 'sleep_latency_min', 'WASO_min',
           'REM_latency_min', 'W_min', 'N1_min', 'N2_min', 'N3_min',
           'REM_min', 'N1_pct_TST', 'N2_pct_TST', 'N3_pct_TST', 'REM_pct_TST')
EXPECTED_LIGHTS = ((83.21,26980.5), (90.81,21850.3), (78.32,49144.2),
                   (66.58,28899.5), (79.25,26671.9))


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def public_count(n):
    return '<10' if 0 < int(n) < 10 else int(n)


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def safe_float(x):
    if x is None:
        return None
    z = float(x)
    return z if math.isfinite(z) else None


def vote_arrays(v, t07):
    """Construct exact T07 arrays from frozen NPZ; preserve vote eligibility."""
    from audit_t06 import STAGES as frozen_stages
    from partA_t07 import _majority, entropy_from_counts
    if tuple(frozen_stages) != STAGES:
        raise RuntimeError('T14_G1_STAGE_ORDER_MISMATCH')
    vm, vs, auto = (np.asarray(v[k]) for k in ('V_man','V_semi','a'))
    n = len(auto)
    if n != 5111 or vm.shape != (n,12) or vs.shape != vm.shape:
        raise RuntimeError('T14_VOTE_DIMENSION')
    if not all(np.isin(x, [-1,0,1,2,3,4]).all() for x in (vm,vs,auto)):
        raise RuntimeError('T14_INVALID_STAGE_CODE')
    names = np.asarray(v['psg_id']).astype(str)
    epoch = np.asarray(v['epoch_idx']).astype(int)
    if len(set(zip(names.tolist(),epoch.tolist()))) != n or len(set(names)) != 5:
        raise RuntimeError('T14_DUPLICATE_EPOCH_KEYS_OR_PSG')
    cm = np.stack([(vm == k).sum(1) for k in range(5)],axis=1)
    cs = np.stack([(vs == k).sum(1) for k in range(5)],axis=1)
    nm, ns = cm.sum(1), cs.sum(1)
    included = (nm >= 10) & (ns >= 10) & (auto >= 0)
    if not included.all():
        raise RuntimeError('T14_VOTES_NOT_ANALYTIC_5111')
    maj, tied, _ = _majority(vm.T)
    top = cm.max(1)
    if np.any((maj < 0) & (~tied)):
        raise RuntimeError('T14_MAJORITY_INVALID')
    ar = np.arange(n)
    valid_maj = np.maximum(maj,0)
    fman = cm[ar,auto]/nm
    fsemi = cs[ar,auto]/ns
    gman = cm[ar,valid_maj]/nm
    gsemi = cs[ar,valid_maj]/ns
    hman = entropy_from_counts(cm)
    q1,q2 = np.quantile(hman,[1/3,2/3])
    tert = np.where(hman <= q1,0,np.where(hman <= q2,1,2))
    s7 = (maj>=0) & (auto!=maj) & (top>=7)
    df, dg = fsemi-fman, gsemi-gman
    if (s7.sum()!=494 or abs(df[s7].mean()-0.2090080971659919)>1e-9
            or abs(dg[s7].mean()+0.1931511470985155)>1e-9):
        raise RuntimeError('T14_G1_T07_S7_REPLAY_FAIL')
    if abs(float((entropy_from_counts(cs)-hman).mean())-t07['HA1']['estimate'])>1e-9:
        raise RuntimeError('T14_G1_HA1_REPLAY')
    totals={k:int(v['total']) for k,v in t07['sample']['per_psg'].items()}
    for key in set(names):
        loc=np.flatnonzero(names==key)
        if key not in totals or np.any(epoch[loc]<0) or np.any(epoch[loc]>=totals[key]):
            raise RuntimeError('T14_T07_ORIGINAL_TIMELINE_INVALID')
    return dict(full_total=totals,vm=vm,vs=vs,auto=auto,psg=names,epoch=epoch,cm=cm,cs=cs,
                nm=nm,ns=ns,majority=maj,tie=tied,top=top,s7=s7,
                fman=fman,fsemi=fsemi,gman=gman,gsemi=gsemi,df=df,dg=dg,
                hman=hman,hsemi=entropy_from_counts(cs),tert=tert)


def align_models(a, m3, m12):
    """Explicit key alignment; refuses missing or duplicate IDs."""
    keys = list(zip(a['psg'].tolist(),a['epoch'].tolist()))
    def check(p, label):
        p = np.asarray(p,dtype=float)
        if p.shape != (len(keys),5) or not np.isfinite(p).all() or np.any(p<0):
            raise RuntimeError('T14_INVALID_PROBS_'+label)
        if np.max(abs(p.sum(1)-1)) > 2e-4:
            raise RuntimeError('T14_PROB_SUM_'+label)
        return p
    mk = list(zip(np.asarray(m3['psg_id']).astype(str).tolist(),
                  np.asarray(m3['epoch_idx']).astype(int).tolist()))
    if mk != keys:
        raise RuntimeError('T14_G1_M3_EPOCH_ALIGNMENT')
    rk = list(zip(np.asarray(m12['psg_id']).astype(str).tolist(),
                  np.asarray(m12['epoch_idx']).astype(int).tolist()))
    if len(rk) != len(set(rk)) or len(rk)!=5126:
        raise RuntimeError('T14_G1_M12_DUPLICATE_KEYS')
    indices = {key:i for i,key in enumerate(rk)}
    if any(k not in indices for k in keys):
        raise RuntimeError('T14_G1_M12_KEYS_MISSING')
    ix = np.array([indices[k] for k in keys],int)
    if len(set(ix.tolist())) != len(keys):
        raise RuntimeError('T14_G1_M12_NONBIJECTIVE')
    return {'M3_main':check(m3['probs_main'],'M3_main'),
            'M3_F4':check(m3['probs_F4'],'M3_F4'),
            'M2':check(np.asarray(m12['M2_probs'])[ix],'M2'),
            'M1':check(np.asarray(m12['M1_probs'])[ix],'M1')}


def per_epoch_share(a, labels):
    ix = np.arange(len(a['auto']))
    return (a['cm'][ix,labels]/a['nm'],a['cs'][ix,labels]/a['ns'])


def groups(a):
    return [np.flatnonzero(a['psg']==p) for p in sorted(set(a['psg']))]


def bootstrap_ci(a, targets, blocks=(10,), b=B, seed=SEED):
    """Resample five PSGs with replacement, circular blocks on full timelines.

    targets: name -> (epoch mask, per-epoch numeric contribution). Missing
    subset in one draw is skipped, not imputed. Returns 95% percentile CIs.
    """
    pg = []
    for loc in groups(a):
        name=str(a['psg'][loc[0]])
        length=int(a.get('full_total',{}).get(name,int(a['epoch'][loc].max())+1))
        grid=np.full(length,-1,dtype=np.int64)
        grid[a['epoch'][loc]]=loc
        pg.append(grid)
    n = len(a['auto'])
    checked = {}
    for name,(mask,val) in targets.items():
        mask = np.asarray(mask,bool)
        val = np.asarray(val,float)
        if mask.shape!=(n,) or val.shape!=(n,) or not np.isfinite(val).all():
            raise ValueError('T14_BOOT_TARGET='+name)
        checked[name]=(mask,val)
    out={}
    for block in blocks:
        rng=np.random.default_rng(seed)
        vals = {name:[] for name in checked}
        offsets=np.arange(block,dtype=np.int32)
        for _ in range(b):
            pick=[]
            for j in rng.integers(0,len(pg),size=len(pg)):
                loc=pg[int(j)]; length=len(loc)
                starts=rng.integers(0,length,size=math.ceil(length/block))
                pos=((starts[:,None]+offsets[None,:])%length).ravel()[:length]
                pick.append(loc[pos])
            ix=np.concatenate(pick)
            ix=ix[ix>=0]
            for name,(mask,vec) in checked.items():
                sub=mask[ix]
                if sub.any():
                    vals[name].append(float(vec[ix][sub].mean()))
        for name,rows in vals.items():
            enough=len(rows)>=int(.95*b)
            out.setdefault(name,{})['block'+str(block)]={
                'CI95':[float(x) for x in np.quantile(rows,[.025,.975])] if enough else [None,None],
                'status':'PASS' if enough else 'INSUFFICIENT_VALID_REPLICATES',
                'valid_replicates':len(rows),'B':b,'seed':seed}
    return out


def placebo_sets(a, models):
    n=len(a['auto']); ar=np.arange(n)
    a0,m,top=a['auto'],a['majority'],a['top']
    source={}
    for name,pr in models.items():
        label=pr.argmax(axis=1).astype(int)
        different=(label!=a0)&(label!=m)&(m>=0)
        for typ,mask in [('P7',different&(top>=7)),('P',different),
                         ('Q7',(a0==m)&(label!=m)&(top>=7))]:
            source[name+'_'+typ]=(mask,label)
    mask=a['s7'].copy()
    manual=a['cm'].copy();manual[ar,a0]=0;manual[ar,np.maximum(m,0)]=0
    third=manual.argmax(1)
    mask &= manual.max(1)>0
    source['L7']=(mask,third)
    return source


def x1(a,models, *,b=B,r=R):
    sets=placebo_sets(a,models)
    stats={}; targets={}
    for name,(mask,label) in sets.items():
        fm,fs=per_epoch_share(a,label)
        delta=fs-fm
        rec=[]
        for loc in groups(a):
            i=loc[mask[loc]]
            rec.append({'psg':str(a['psg'][loc[0]]),'n':public_count(len(i)),
                        'delta_placebo':float(delta[i].mean()) if len(i) else None,
                        'delta_auto':float(a['df'][i].mean()) if len(i) else None,
                        'delta_majority':float(a['dg'][i].mean()) if len(i) else None})
        if not mask.any():
            raise RuntimeError('T14_X1_EMPTY_SET='+name)
        mean=float(delta[mask].mean())
        stats[name]={'set':name,'post_hoc':True,'n_epochs':public_count(mask.sum()),
                     'f_man_label':float(fm[mask].mean()),
                     'delta_share_label':mean,
                     'delta_share_auto':float(a['df'][mask].mean()),
                     'delta_share_majority':float(a['dg'][mask].mean()),
                     'same_sign_recordings':public_count(sum(row['delta_placebo'] is not None and
                          np.sign(row['delta_placebo'])==np.sign(mean) for row in rec)),
                     'per_psg':rec}
        targets[name]=(mask,delta)
    boot=bootstrap_ci(a,targets,blocks=(10,),b=b)
    prim={k:targets[k] for k in targets if k.endswith('_P7')}
    boot_extra=bootstrap_ci(a,prim,blocks=(20,40),b=b)
    for name in stats:
        stats[name]['bootstrap']={**boot[name],**boot_extra.get(name,{})}
    null=placebo_null(a,models['M3_main'].argmax(1),r=r)
    obs=stats['M3_main_P7']['delta_share_label']
    null['observed']=obs
    draws=np.asarray(null.pop('_draws'),dtype=float)
    valid=draws[np.isfinite(draws)]
    null['valid_null_draws']=len(valid)
    null['position_cdf']=float((np.sum(valid<=obs)+1)/(len(valid)+1))
    return stats,null


def placebo_null(a,labels,r=R,seed=SEED):
    vm=a['vm']; auto=a['auto']; rng=np.random.default_rng(seed)
    n=len(auto); rows=[]; nsets=[]; ar=np.arange(n)
    for _ in range(r):
        x=vm[:,rng.integers(0,12,12)]
        y=vm[:,rng.integers(0,12,12)]
        cx=np.stack([(x==k).sum(1) for k in range(5)],axis=1)
        cy=np.stack([(y==k).sum(1) for k in range(5)],axis=1)
        nx,ny=cx.sum(1),cy.sum(1)
        top=cx.max(1); maj=cx.argmax(1)
        uniq=(cx==top[:,None]).sum(1)==1
        keep=(nx>=10)&(ny>=10)&uniq&(top>=7)&(labels!=auto)&(labels!=maj)
        nsets.append(int(keep.sum()))
        if keep.any():
            d=cy[ar,labels]/np.maximum(ny,1)-cx[ar,labels]/np.maximum(nx,1)
            rows.append(float(d[keep].mean()))
        else:
            rows.append(float('nan'))
    draws=np.asarray(rows);good=draws[np.isfinite(draws)]
    if len(good)<.95*r:
        raise RuntimeError('T14_X1_NULL_INSUFFICIENT')
    return {'post_hoc':True,'method':'two_independent_manual_scorer_column_bootstraps',
            'R':r,'seed':seed,'mean':float(good.mean()),
            'q2p5':float(np.quantile(good,.025)),
            'q97p5':float(np.quantile(good,.975)),
            'mean_null_set_n':float(np.mean(nsets)),
            '_draws':draws.tolist()}


def exact_sign(values):
    x=np.asarray(values,float); nz=x[x!=0]; n=len(nz)
    if n==0:
        return {'positive':0,'negative':0,'zero':len(x),'p_two_sided':1.,
                'p_positive':1.,'p_negative':1.}
    k=int((nz>0).sum()); q=binomtest(k,n,.5)
    return {'positive':public_count(k),'negative':public_count(n-k),
            'zero':public_count(len(x)-n),'p_two_sided':float(q.pvalue),
            'p_positive':float(binomtest(k,n,.5,alternative='greater').pvalue),
            'p_negative':float(binomtest(k,n,.5,alternative='less').pvalue)}


def x2_recording(a,t07):
    ans={}
    ixlist=groups(a)
    for key in ('delta_f_S7','delta_g_S7','HA1','HA2'):
        values=[]
        for ix in ixlist:
            sub=ix[a['s7'][ix]]
            if key=='delta_f_S7': val=float(a['df'][sub].mean())
            elif key=='delta_g_S7':val=float(a['dg'][sub].mean())
            elif key=='HA1':val=float((a['hsemi'][ix]-a['hman'][ix]).mean())
            else:
                hi=ix[a['tert'][ix]==2];lo=ix[a['tert'][ix]==0]
                val=float(a['df'][hi].mean()-a['df'][lo].mean())
            values.append({'psg':str(a['psg'][ix[0]]),'estimate':val})
        z=np.array([v['estimate'] for v in values]);mean=float(z.mean())
        hw=float(student_t.ppf(.975,df=4)*z.std(ddof=1)/np.sqrt(5))
        ans[key]={'per_psg':values,'mean':mean,'CI95_t_df4':[mean-hw,mean+hw],
                  'sign_test':exact_sign(z),'post_hoc':True}
    if abs(ans['HA1']['mean']-np.mean(list(t07['HA1']['per_psg'].values())))>1e-9:
        raise RuntimeError('T14_X2_HA1_PER_PSG_REPLAY')
    return ans


def x2_scorer(a):
    from partA_t07 import _exact_signed_rank
    s7=a['s7'];vm=a['vm'];vs=a['vs'];auto=a['auto']
    out={}
    for name,ref in [('delta_f',auto),('delta_g',a['majority'])]:
        rows=[]
        for s in range(12):
            mask=s7&(vm[:,s]>=0)&(vs[:,s]>=0)
            delta=((vs[:,s]==ref).astype(float)-(vm[:,s]==ref).astype(float))
            rows.append({'scorer':s+1,'n':public_count(mask.sum()),'estimate':float(delta[mask].mean())})
        vals=np.array([e['estimate'] for e in rows])
        exact=_exact_signed_rank(vals)
        out[name]={'per_scorer':rows,'median':float(np.median(vals)),
                   'HL':exact['hodges_lehmann'], 'CI95':exact['hodges_lehmann_ci95'],
                   'p_exact_two_sided':exact['p_raw_two_sided'],
                   'sign_test':exact_sign(vals),'post_hoc':True}
    return out


def transitions(a, require_frozen=True):
    s7=a['s7'];auto=a['auto'];maj=a['majority']
    pair=(a['vm']>=0)&(a['vs']>=0)
    mcat=np.where(a['vm']==auto[:,None],0,np.where(a['vm']==maj[:,None],1,2))
    scat=np.where(a['vs']==auto[:,None],0,np.where(a['vs']==maj[:,None],1,2))
    result={};csv_rows=[]
    for groupname,loc in [('pooled',np.flatnonzero(s7))]+[(str(a['psg'][ix[0]]),ix[s7[ix]]) for ix in groups(a)]:
        take=np.zeros(len(s7),bool);take[loc]=True
        x=mcat[take][pair[take]]; y=scat[take][pair[take]]
        cnt=np.bincount(3*x+y,minlength=9).reshape(3,3)
        den=cnt.sum(1)
        prop=np.divide(cnt,den[:,None],out=np.zeros((3,3)),where=den[:,None]>0)
        paired_d=(cnt.sum(0)-cnt.sum(1))/cnt.sum()
        exact_epoch={'df':float(a['df'][loc].mean()),'dg':float(a['dg'][loc].mean()),
                     'other':float(-(a['df'][loc]+a['dg'][loc]).mean())}
        result[groupname]={'counts':[[public_count(x) for x in row] for row in cnt],'row_proportions':prop.tolist(),
                           'pair_weighted':{'df':float(paired_d[0]),'dg':float(paired_d[1]),
                                            'other':float(paired_d[2])},
                           'epoch_weighted_frozen_denominators':exact_epoch,
                           'n_epochs':public_count(len(loc)), 'n_valid_pairs':public_count(cnt.sum())}
        for i,l in enumerate(('auto','manual_majority','other')):
            for j,z in enumerate(('auto','manual_majority','other')):
                csv_rows.append({'scope':groupname,'from':l,'to':z,'count':public_count(cnt[i,j]),
                                 'row_proportion':float(prop[i,j])})
    pool=result['pooled']['epoch_weighted_frozen_denominators']
    if require_frozen and (abs(pool['df']-.2090080971659919)>1e-9 or abs(pool['dg']+.1931511470985155)>1e-9):
        raise RuntimeError('T14_G1_TRANSITION_EPOCH_WEIGHTED_NOT_REPLAYED')
    return result,csv_rows


def x3_splits(a,models,b=B):
    result={};targets={}
    for model in ('M3_main','M3_F4'):
        yp=models[model].argmax(1)
        subsets={'M3_eq_majority':a['s7']&(yp==a['majority']),
                 'M3_eq_auto':a['s7']&(yp==a['auto']),
                 'M3_other':a['s7']&(yp!=a['majority'])&(yp!=a['auto'])}
        for group,mask in subsets.items():
            name=model+'_'+group
            if not mask.any():
                result[name]={'post_hoc':True,'n_epochs':0,'status':'EMPTY'}
                continue
            was=(a['vm']==a['auto'][:,None]);became=(a['vs']==a['auto'][:,None])
            valid=(a['vm']>=0)&(a['vs']>=0)
            accepted=(~was)&became&valid
            departed=was&(~became)&valid
            denom_accept=np.sum((~was)&valid&mask[:,None]);denom_depart=np.sum(was&valid&mask[:,None])
            baseline=float(a['fman'][mask].mean())
            result[name]={'post_hoc':True,'n_epochs':public_count(mask.sum()),
                          'f_man_auto':baseline,'delta_f':float(a['df'][mask].mean()),
                          'acceptance_rate':float(accepted[mask].sum()/denom_accept) if denom_accept else None,
                          'departure_rate':float(departed[mask].sum()/denom_depart) if denom_depart else None,
                          'normalised_gain':float(a['df'][mask].mean()/(1-baseline)) if baseline<1 else None}
            targets[name]=(mask,a['df'])
    if targets:
        ci=bootstrap_ci(a,targets,blocks=(10,),b=b)
        for k,v in ci.items():result[k]['delta_f_bootstrap']=v['block10']
    return result


# Annotation text parser: strict matching; rejects unparseable lines with stages/lights.
_LABEL = re.compile(r'(Lights\s+(?:off|on)|Sleep\s*stage\s*(?:W|N1|N2|N3|R|REM|\?|1|2|3|4)|Movement\s*time)',re.I)
_NUM = re.compile(r'(?<![A-Za-z\d])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![A-Za-z\d])')


def parse_annotation_text(text):
    """Read PSG-IPA annotation CSV using its named columns.

    Provider layout: Date, Time, Recording onset, Duration, Annotation,
    Linked channel. Date/clock strings must NEVER be used as onset seconds.
    Also supports the three-column onset,duration,label synthetic fixtures.
    """
    events=[]; light={'off':[],'on':[]}
    for no,line in enumerate(text.replace('\ufeff','').splitlines(),1):
        if not line.strip():
            continue
        # csv.reader handles comma-delimited PhysioNet text, including quoted
        # cells. The older regex over the entire line picked a date/clock value.
        row=next(csv.reader([line],skipinitialspace=True))
        fields=[c.strip().strip('"') for c in row]
        if len(fields)>=6 and fields[0].casefold()=='date':
            continue
        if len(fields)>=5:
            # PhysioNet PSG-IPA: date,time,recording onset,duration,annotation,channel.
            onset_str,duration_str,annotation=fields[2:5]
        elif len(fields)==3:
            # Deterministic synthetic fixture: onset,duration,annotation.
            onset_str,duration_str,annotation=fields
        elif '\t' in line:
            tab=[v.strip().strip('"') for v in line.split('\t')]
            if len(tab)!=3:
                raise ValueError(f'T14_TXT_UNEXPECTED_TAB_SCHEMA_LINE={no}')
            onset_str,duration_str,annotation=tab
        else:
            if _LABEL.search(line):
                raise ValueError(f'T14_TXT_UNSUPPORTED_SCHEMA_LINE={no}')
            continue
        matched=_LABEL.fullmatch(annotation)
        if matched is None:
            if re.search(r'lights\s+(?:off|on)|sleep\s*stage',annotation,re.I):
                raise ValueError(f'T14_TXT_UNRECOGNISED_ANNOTATION_LINE={no}')
            continue
        try:
            onset=float(onset_str)
            duration=float(duration_str)
        except ValueError as exc:
            raise ValueError(f'T14_TXT_INVALID_NUMERIC_LINE={no}') from exc
        if not math.isfinite(onset) or not math.isfinite(duration):
            raise ValueError(f'T14_TXT_NONFINITE_NUMERIC_LINE={no}')
        label=' '.join(matched.group(1).lower().split())
        label=re.sub(r'^sleep\s*stage\s*', 'sleep stage ',label)
        if label.startswith('lights '):
            light[label.split()[-1]].append(float(onset))
            continue
        code={'sleep stage w':0,'sleep stage n1':1,'sleep stage 1':1,
              'sleep stage n2':2,'sleep stage 2':2,
              'sleep stage n3':3,'sleep stage 3':3,'sleep stage 4':3,
              'sleep stage r':4,'sleep stage rem':4,'sleep stage ?':-1,
              'movement time':-1}.get(label)
        if code is None:
            raise ValueError('T14_UNRECOGNISED_STAGE='+label)
        if duration<=0:
            raise ValueError(f'T14_TXT_STAGE_DURATION_MISSING_LINE={no}')
        events.append((float(onset),float(duration),code))
    if not light['off'] or not light['on'] or not events:
        raise ValueError('T14_TXT_LIGHTS_OR_STAGES_MISSING')
    for kind in ('off','on'):
        # EDF+ may repeat the same marker for several annotation channels.
        if max(light[kind])-min(light[kind])>1e-3:
            raise ValueError('T14_TXT_CONFLICTING_LIGHTS_'+kind.upper())
    if light['on'][0]<=light['off'][0]:
        raise ValueError('T14_LIGHTS_NONPOSITIVE_TIB')
    return {'off':light['off'][0],'on':light['on'][0],'events':events}


def labels_from_events(events, n):
    """Match frozen T07 epoch-centre coverage: conflict is a hard error."""
    from extract_features import _epoch_stage_labels
    if not events:raise ValueError('T14_EMPTY_STAGE_EVENTS')
    y = _epoch_stage_labels(n,30,events,0)
    if y.shape!=(n,) or not np.isin(y,[-1,0,1,2,3,4]).all():
        raise RuntimeError('T14_ANNOTATION_GRID_ERROR')
    return y.astype('i1')


def tib_metrics(y,off,on):
    y=np.asarray(y,int); mid=(np.arange(len(y))+.5)*30.
    inside=(mid>=off)&(mid<=on)
    if not inside.any():raise ValueError('T14_EMPTY_TIB')
    vals=y.copy(); vals[~inside]=-1
    counts=np.bincount(vals[inside][vals[inside]>=0],minlength=5)
    tst=float(sum(counts[1:])*.5)
    first=np.flatnonzero(inside&(vals>0))
    first_idx=int(first[0]) if first.size else None
    rem=np.flatnonzero(inside&(vals==4));first_rem=int(rem[0]) if rem.size else None
    out={'n_total_epochs':int(len(y)),'n_in_bed_epochs':int(inside.sum()),
         'n_invalid_in_bed':public_count(np.sum(inside&(y<0))),
         'TIB_min':float((on-off)/60.),'TST_min':tst,
         'SE_percent':float(100*tst/((on-off)/60.)),
         'sleep_latency_min':float((first_idx*30.-off)/60.) if first_idx is not None else None,
         'WASO_min':float(np.sum(inside&(np.arange(len(y))>first_idx)&(vals==0))*.5) if first_idx is not None else None,
         'REM_latency_min':float((first_rem-first_idx)*.5) if first_idx is not None and first_rem is not None else None}
    for k,label in enumerate(STAGES):
        out[label+'_min']=float(counts[k]*.5)
        if k:out[label+'_pct_TST']=float(100*(counts[k]*.5)/tst) if tst else None
    if abs(sum(out[k+'_min'] for k in STAGES[1:])-tst)>1e-9:
        raise RuntimeError('T14_TIB_TST_CONSERVATION')
    return out


def load_annotations(root, e6):
    """Only .txt files are opened; replay every frozen E6 annotation metric."""
    folder=Path(root)/'Annotations'
    records=[]; files=[]; light_pairs={}; per_psg=e6['per_psg']
    for i,(psg,old) in enumerate(sorted(per_psg.items())):
        entries={}
        n=int(old['n_original_epochs'])
        prefix=psg  # e.g. SN1_SleepStages
        # Prefer exact PSG prefix, then suffix required by directive.
        for session,expected in [('manual',12),('semiauto',12),('auto',1)]:
            found=sorted((folder/session).glob(prefix+'*.txt'))
            if len(found)!=expected:
                raise RuntimeError(f'T14_X4_ANNOTATION_COUNT={psg}/{session}:{len(found)}')
            if session=='auto':
                entries['auto']=[found[0]]
            else:
                ordered=[]
                for scorer in range(1,13):
                    match=[p for p in found if re.search(r'_scorer'+str(scorer)+r'(?:\D|$)',p.stem,re.I)]
                    if len(match)!=1:raise RuntimeError(f'T14_X4_SCORER_FILE={psg}/{session}/{scorer}')
                    ordered.append(match[0])
                entries[session]=ordered
        parsed={}
        for key,paths in entries.items():
            parsed[key]=[]
            for p in paths:
                x=parse_annotation_text(p.read_text(encoding='utf-8-sig'))
                y=labels_from_events(x['events'],n)
                parsed[key].append({'path':p,'off':x['off'],'on':x['on'],'labels':y})
                files.append(p)
        all_items=sum(parsed.values(),[])
        pairs={(z['off'],z['on']) for z in all_items}
        if len(pairs)!=1:raise RuntimeError('T14_X4_LIGHTS_DISAGREE='+psg)
        off,on=pairs.pop()
        if abs(off-EXPECTED_LIGHTS[i][0])>1e-2 or abs(on-EXPECTED_LIGHTS[i][1])>1e-2:
            raise RuntimeError('T14_X4_LIGHTS_EXPECTED_MISMATCH='+psg+
                               f';OBSERVED={off:.6f},{on:.6f};EXPECTED={EXPECTED_LIGHTS[i]}')
        light_pairs[psg]={'lights_off_s':off,'lights_on_s':on,'TIB_min':(on-off)/60.}
        from analysis_t11_b1 import sleep_metrics
        def replay(new,stored,label):
            for k in METRICS:
                got=sleep_metrics(new['labels']).get(k);want=stored.get(k)
                if got is None or want is None:
                    if got is not None or want is not None:
                        raise RuntimeError('T14_G1_E6_NULL_REPLAY='+psg+'/'+label+'/'+k)
                elif abs(got-want)>1e-9:
                    raise RuntimeError('T14_G1_E6_REPLAY='+psg+'/'+label+'/'+k+f':{got}:{want}')
        for s in range(12):
            replay(parsed['manual'][s],old['per_scorer'][s]['manual'],f'man{s+1}')
            replay(parsed['semiauto'][s],old['per_scorer'][s]['semi'],f'semi{s+1}')
        replay(parsed['auto'][0],old['auto'],'auto')
        records.append({'psg':psg,'n_epochs':n,'off':off,'on':on,
                        'manual':[x['labels'] for x in parsed['manual']],
                        'semi':[x['labels'] for x in parsed['semiauto']],
                        'auto':parsed['auto'][0]['labels']})
    if len(files)!=125 or len(set(files))!=125:
        raise RuntimeError('T14_G1_ANNOTATION_FILE_COUNT')
    return records,files,light_pairs


def x4_x5(records,e6):
    from analysis_t11_b1 import _masked_mean,_masked_sd
    result={};details={};diffrows=[];table2=[];tableS2=[];flips=[]
    criteria=('SOREMP_REM_LT15','SE_LT85')
    for rec in records:
        name=rec['psg'];off,on=rec['off'],rec['on']
        old=e6['per_psg'][name]
        m=[tib_metrics(v,off,on) for v in rec['manual']]
        s=[tib_metrics(v,off,on) for v in rec['semi']]
        au=tib_metrics(rec['auto'],off,on)
        summary={};per=[]
        for key in METRICS:
            ma=_masked_mean([z[key] for z in m]);sa=_masked_mean([z[key] for z in s]);av=au[key]
            before=old['summary'][key]
            meanvals={'mean_manual':ma,'mean_semi':sa,'auto':av,
                      'scorer_SD_manual':_masked_sd([z[key] for z in m]),
                      'scorer_SD_semi':_masked_sd([z[key] for z in s])}
            summary[key]=meanvals
            for col,oldkey in [('mean_manual','mean_manual'),('mean_semi','mean_semi'),('auto','auto')]:
                new=meanvals[col];was=before[oldkey]
                change=(new-was) if new is not None and was is not None else None
                diffrows.append({'PSG':name,'Metric':key,'Column':col,
                                 'old':was,'new':new,'new_minus_old':change})
            table2.append({'PSG':name,'Metric':key,**meanvals})
        for scorer in range(12):
            one={'PSG':name,'scorer':scorer+1,'manual':m[scorer],
                 'semi':s[scorer],'auto':au}
            per.append(one)
            for criterion in criteria:
                metric='REM_latency_min' if criterion.startswith('SOREMP') else 'SE_percent'
                threshold=15. if criterion.startswith('SOREMP') else 85.
                def classify(x):
                    z=x[metric]; return None if z is None else bool(z<threshold)
                man,semi,automatic=(classify(x) for x in (m[scorer],s[scorer],au))
                changed=(man is not None and semi is not None and man!=semi)
                moved=bool(changed and automatic is not None and semi==automatic)
                flips.append({'PSG':name,'scorer':scorer+1,'criterion':criterion,
                              'manual_class':man,'semi_class':semi,'auto_class':automatic,
                              'changed':changed,'moved_to_auto':moved})
            tableS2.append({'PSG':name,'scorer':scorer+1,'manual_REM_latency_min':m[scorer]['REM_latency_min'],
                            'semi_REM_latency_min':s[scorer]['REM_latency_min'],
                            'manual_SE_percent':m[scorer]['SE_percent'],
                            'semi_SE_percent':s[scorer]['SE_percent'],
                            'auto_REM_latency_min':au['REM_latency_min'],
                            'auto_SE_percent':au['SE_percent']})
        inside=((np.arange(rec['n_epochs'])+.5)*30>=off)&((np.arange(rec['n_epochs'])+.5)*30<=on)
        details[name]={'summary':summary,'per_scorer':per,
                       'invalid_in_bed':{'manual_total':public_count(sum(np.sum(inside&(z<0)) for z in rec['manual'])),
                                        'semi_total':public_count(sum(np.sum(inside&(z<0)) for z in rec['semi'])),
                                        'auto':au['n_invalid_in_bed']},
                       'auto':au}
    for metric in METRICS:
        vals=[abs(row['new_minus_old']) for row in diffrows if row['Metric']==metric and row['new_minus_old'] is not None]
        result[metric]={'largest_abs_change':max(vals) if vals else None,
                        'n_psg_mean_closer_to_auto':public_count(sum(
                            (abs(details[p]['summary'][metric]['mean_semi']-details[p]['summary'][metric]['auto']) <
                             abs(details[p]['summary'][metric]['mean_manual']-details[p]['summary'][metric]['auto']))
                            for p in details if all(details[p]['summary'][metric][z] is not None for z in
                                                 ('mean_semi','mean_manual','auto'))))}
    flips_summary={}
    for crit in criteria:
        q=[x for x in flips if x['criterion']==crit]
        flips_summary[crit]={'changed':public_count(sum(x['changed'] for x in q)),
                             'moved_to_auto':public_count(sum(x['moved_to_auto'] for x in q)),
                             'per_psg':{p:{'changed':public_count(sum(x['changed'] for x in q if x['PSG']==p)),
                                           'moved_to_auto':public_count(sum(x['moved_to_auto'] for x in q if x['PSG']==p))}
                                        for p in sorted(details)}}
    sn1=next((p for p in sorted(details) if p.startswith('SN1')),None)
    flips_summary['SN1_REM_latencies']=[{'scorer':x['scorer'],
        'manual':x['manual']['REM_latency_min'],'semi':x['semi']['REM_latency_min']}
        for x in details[sn1]['per_scorer']] if sn1 else []
    return result,details,table2,tableS2,diffrows,flips_summary,flips


def x6(a,models,t09,b1,b=B):
    s7=a['s7'];m=a['majority'];auto=a['auto'];out={}
    # The T11 report uses E3b for HB3 and E8 for model details; locate
    # exactly one frozen HB4 object rather than guessing if schema changes.
    def stored_m3():
        if 'E3b_main' in b1:
            return [('E3b_main/HB4',b1['E3b_main']['HB4'])]
        raise RuntimeError('T14_G1_T11_B2D_HB4_REFERENCE_MISSING')
    for name in ('M2','M3_main','M3_F4'):
        yp=models[name].argmax(1)
        dm=(yp==m).astype(float)-(yp==auto).astype(float)
        estimate=float(dm[s7].mean())
        item={'post_hoc':True,'estimate':estimate,
              'p_argmax_manual':float(np.mean(yp[s7]==m[s7])),
              'p_argmax_auto':float(np.mean(yp[s7]==auto[s7])),
              'n_S7':public_count(s7.sum())}
        if name=='M2':
            old=t09['HB4']['models']['M2']
            if abs(estimate-old['estimate'])>1e-12:
                raise RuntimeError('T14_G1_HB4_M2_REPLAY')
        if name=='M3_main':
            old=stored_m3()[0][1]
            if abs(estimate-old['estimate'])>1e-12:
                raise RuntimeError('T14_G1_HB4_M3_REPLAY')
        ci=bootstrap_ci(a,{name:(s7,dm)},blocks=(10,20,40),b=b)
        item['bootstrap']=ci[name]
        if name in ('M2','M3_main'):
            old=t09['HB4']['models']['M2'] if name=='M2' else stored_m3()[0][1]
            stored_ci=(old.get('bootstrap_block10') or {}).get('ci95')
            new_ci=item['bootstrap']['block10']['CI95']
            if stored_ci is None or any(x is None for x in new_ci) or np.max(np.abs(np.asarray(new_ci)-np.asarray(stored_ci)))>1e-9:
                raise RuntimeError('T14_G1_HB4_BOOTSTRAP_REPLAY_'+name)
        out[name]=item
    return out


def x7(t07):
    d=t07['R']
    keys=('mean_66_pairwise_cohen_manual','fleiss_kappa_manual',
          'mean_66_pairwise_cohen_semi','fleiss_kappa_semi')
    v={key:float(d[key]) for key in keys}
    expected=(.7650,.7647,.8152,.8150)
    if any(abs(round(v[k],4)-want)>1e-12 for k,want in zip(keys,expected)):
        raise RuntimeError('T14_X7_T07_EXPECTED_ROUNDING')
    return {key:format(v[key],'.4f') for key in keys}


def x2_mixed(a):
    """60 scorer×PSG cells; weighted crossed-intercept REML via sqrt(n) GLS.

    statsmodels MixedLM.from_formula does not expose weights. Multiplying the
    response and EVERY fixed/random design row by sqrt(n) gives the equivalent
    weighted Gaussian residual objective, without pseudo-replicating cells.
    """
    import pandas as pd
    import statsmodels.api as sm
    rows=[];vm=a['vm'];vs=a['vs'];auto=a['auto']
    for loc in groups(a):
        name=str(a['psg'][loc[0]])
        for s in range(12):
            valid=a['s7'][loc]&(vm[loc,s]>=0)&(vs[loc,s]>=0)
            ix=loc[valid]
            if not len(ix):raise RuntimeError('T14_X2_MIXED_EMPTY_CELL')
            df=float(np.mean((vs[ix,s]==auto[ix]).astype(float)-
                             (vm[ix,s]==auto[ix]).astype(float)))
            rows.append({'recording':name,'scorer':f'S{s+1}',
                         'all':'one','y':df,'n':int(len(ix))})
    if len(rows)!=60:raise RuntimeError('T14_X2_MIXED_NOT_60_CELLS')
    data=pd.DataFrame(rows)
    try:
        from statsmodels.regression.mixed_linear_model import VCSpec
        from statsmodels.regression.mixed_linear_model import MixedLM
        w=np.sqrt(data['n'].to_numpy(float))
        y=data['y'].to_numpy(float)*w
        X=w[:,None]
        scorer_levels=sorted(data['scorer'].unique())
        psg_levels=sorted(data['recording'].unique())
        z_scorer=np.column_stack([(data['scorer'].to_numpy()==k).astype(float)*w
                                  for k in scorer_levels])
        z_psg=np.column_stack([(data['recording'].to_numpy()==k).astype(float)*w
                               for k in psg_levels])
        spec=VCSpec(['recording','scorer'],
                    [[['R_'+str(k) for k in psg_levels]],
                     [['S_'+str(k) for k in scorer_levels]]],
                    [[z_psg],[z_scorer]])
        model=MixedLM(endog=y,exog=X,groups=np.ones(len(data)),
                      exog_re=np.zeros((len(data),0)),exog_vc=spec)
        fit=model.fit(reml=True,method='lbfgs',maxiter=1000,disp=False)
        mean=float(fit.fe_params[0]); se=float(fit.bse_fe[0])
        return {'status':'PASS' if fit.converged else 'NONCONVERGED',
                'intercept':mean,'wald_CI95':[mean-1.96*se,mean+1.96*se],
                'SE':se,'variance_components':dict(zip(model.exog_vc.names,
                                                     map(float,fit.vcomp))),
                'residual_scale':float(fit.scale),'converged':bool(fit.converged),
                'n_cells':60,'weight':'sqrt(n) applied at construction to y, X and variance-component design',
                'method':'MixedLM crossed scorer/recording VC; REML; post hoc',
                'cells':rows}
    except Exception as exc:
        return {'status':'NOT_RUN','reason':type(exc).__name__+':'+str(exc)[:500],
                'n_cells':60,'cells':rows}


def x2_glmm(a):
    """Run only in timeout-limited worker. No model weights or new inference."""
    import pandas as pd
    import statsmodels.api as sm
    rng=np.random.default_rng(SEED)
    nons7=np.flatnonzero((~a['s7'])&(a['top']>=7)&(a['majority']>=0))
    if len(nons7)<2000:raise RuntimeError('T14_GLMM_FEWER_THAN_2000_NON_S7')
    sampled=np.sort(rng.choice(nons7,size=2000,replace=False))
    ix=np.concatenate([np.flatnonzero(a['s7']),sampled])
    ns7=int(a['s7'].sum());num_epoch=len(ix)
    sess=[];scorer=[];recording=[];epoch=[];target=[];s7=[]
    psg_names=sorted(set(a['psg'])); rid={p:i for i,p in enumerate(psg_names)}
    for session,votes in enumerate((a['vm'],a['vs'])):
        v=votes[ix]
        ok=v>=0
        ep,sc=np.where(ok)
        sess.append(np.full(len(ep),session,dtype=np.int8))
        scorer.append(sc.astype(np.int16))
        recording.append(np.array([rid[a['psg'][ix[k]]] for k in ep],dtype=np.int8))
        epoch.append(ep.astype(np.int32))
        target.append((v[ok]==a['auto'][ix[ep]]).astype(np.int8))
        s7.append(a['s7'][ix[ep]].astype(np.int8))
    data=pd.DataFrame({'y':np.concatenate(target),'session':np.concatenate(sess),
                       'S7':np.concatenate(s7),'scorer':np.concatenate(scorer).astype(str),
                       'recording':np.concatenate(recording).astype(str),
                       'epoch':np.concatenate(epoch).astype(str)})
    # Sparse random effects; seed the global generator used by statsmodels VB.
    np.random.seed(SEED)
    model=sm.BinomialBayesMixedGLM.from_formula('y ~ session*S7',
          {'scorer':'0+C(scorer)','recording':'0+C(recording)','epoch':'0+C(epoch)'},data)
    fit=model.fit_vb()
    names=model.exog_names;term=names.index('session:S7')
    mu=float(fit.fe_mean[term]);sd=float(fit.fe_sd[term])
    beta=fit.fe_mean
    # Probability-scale average marginal effect within S7, averaging fitted
    # random posterior means for all observed S7 scorer/epoch cells.
    from scipy.special import expit
    frame=data[data['S7']==1]
    exog0=np.column_stack([np.ones(len(frame)),np.zeros(len(frame)),
                           np.ones(len(frame)),np.zeros(len(frame))])
    exog1=np.column_stack([np.ones(len(frame)),np.ones(len(frame)),
                           np.ones(len(frame)),np.ones(len(frame))])
    col={name:j for j,name in enumerate(names)}
    # Reorder the fixed-effect design to statsmodels' explicit names.
    for design,session in ((exog0,0),(exog1,1)):
        design[:]=0
        for nm,j in col.items():
            design[:,j]={'Intercept':1,'session':session,'S7':1,
                         'session:S7':session}.get(nm,0)
    # Standardize over observed S7 rows, including the fitted posterior-mean
    # crossed random intercept for each scorer, recording and epoch.
    re_eta=np.asarray(model.exog_vc @ fit.vc_mean).reshape(-1)
    s7_mask=data['S7'].to_numpy()==1
    re_s7=re_eta[s7_mask]
    ame=float(np.mean(expit(exog1@beta+re_s7)-expit(exog0@beta+re_s7)))
    return {'status':'PASS','n_epoch_sample':num_epoch,'n_S7_epoch':ns7,
            'n_nonS7_epoch':2000,'n_long_rows':len(data),
            'session_x_S7_coefficient':mu,'posterior_SD':sd,
            'posterior_CI95':[mu-1.96*sd,mu+1.96*sd],
            'S7_session_AME':ame,
            'AME_note':'Empirical standardization over S7 observed scorer×epoch rows, using posterior mean fixed and random effects',
            'fit_optim_retvals':str(getattr(fit,'optim_retvals',{}))[:500],
            'method':'BinomialBayesMixedGLM.fit_vb; fixed session, S7, interaction; crossed VC'}
