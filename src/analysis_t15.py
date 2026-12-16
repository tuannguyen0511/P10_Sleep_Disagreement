"""P10-T15, POST HOC: session effects with recording fixed effects.

Only frozen vote arrays and cached M3 probabilities are read. No network,
training, model inference, or epoch-level result publication. All fits are
analysis-only statistical models, not sleep-stage inference.
"""
from __future__ import annotations

import math
import time
import warnings
from collections import Counter

import numpy as np
from scipy.special import expit

SEED = 42
STAGES = ('W', 'N1', 'N2', 'N3', 'REM')
S7_N = 494
S7_DELTA = 0.2090080971659919
P7_N = 593
P7_DELTA = -0.07391793142214728
EXCLUDED_PSG = 'SN1_SleepStages'
EXCLUDED_SCORER = 4


def construct(v, m3):
    """Use T07 definitions, assert stage vocabulary and model alignment."""
    from partA_t07 import _compute_arrays
    from audit_t06 import STAGES as frozen_stages
    if tuple(frozen_stages) != STAGES:
        raise RuntimeError('T15_G1_BAD_STAGE_ORDER')
    fields = ('V_man', 'V_semi', 'a', 'psg_id', 'epoch_idx')
    if any(k not in v for k in fields):
        raise RuntimeError('T15_MISSING_T07_VOTES_KEY')
    vm = np.asarray(v['V_man']); vs = np.asarray(v['V_semi']); auto = np.asarray(v['a'])
    psg = np.asarray(v['psg_id']).astype(str)
    idx = np.asarray(v['epoch_idx']).astype(int)
    if vm.shape != (5111,12) or vs.shape != vm.shape or auto.shape!=(5111,):
        raise RuntimeError('T15_G1_BAD_VOTE_SHAPES')
    if not all(np.isin(z,[-1,0,1,2,3,4]).all() for z in (vm,vs,auto)):
        raise RuntimeError('T15_G1_BAD_STAGE_CODES')
    keys = list(zip(psg.tolist(), idx.tolist()))
    if len(set(keys)) != 5111 or len(set(psg.tolist())) != 5:
        raise RuntimeError('T15_G1_DUPLICATE_KEYS_OR_PSG')
    recs=[]
    for name in sorted(set(psg.tolist())):
        loc = np.flatnonzero(psg==name)
        if np.any(np.diff(idx[loc]) <= 0):
            raise RuntimeError('T15_EPOCH_ORDER_NOT_STRICT')
        recs.append({'name':name,'V_man':vm[loc],'V_semi':vs[loc],
                     'a':auto[loc], 'epoch_idx':idx[loc]})
    a = _compute_arrays(recs)
    if not np.array_equal(np.asarray(a['psg_id']).astype(str),psg) or not np.array_equal(a['epoch_idx'],idx):
        raise RuntimeError('T15_G1_T07_ORDER_MISMATCH')
    if not a['included'].all():
        raise RuntimeError('T15_G1_UNEXPECTED_EXCLUDED_ANALYTIC_EPOCHS')
    if int(a['s7'].sum()) != S7_N or abs(float(a['df'][a['s7']].mean())-S7_DELTA)>1e-9:
        raise RuntimeError('T15_G1_S7_REPLAY_FAIL')
    for key in ('psg_id','epoch_idx','probs_main'):
        if key not in m3:
            raise RuntimeError('T15_G1_M3_MISSING='+key)
    if not np.array_equal(np.asarray(m3['psg_id']).astype(str),psg) or not np.array_equal(m3['epoch_idx'],idx):
        raise RuntimeError('T15_G1_M3_ALIGNMENT_FAIL')
    probs=np.asarray(m3['probs_main'],dtype=float)
    if probs.shape != (5111,5) or not np.isfinite(probs).all() or np.any(probs<0) or np.max(np.abs(probs.sum(1)-1))>2e-4:
        raise RuntimeError('T15_G1_M3_PROB_INVALID')
    top=probs.argmax(1).astype(np.int8)
    p7=(a['included'] & (a['man_top_votes']>=7) & (a['m']>=0)
        & (top!=auto) & (top!=a['m']))
    cm=np.column_stack([(vm==i).sum(1) for i in range(5)])
    cs=np.column_stack([(vs==i).sum(1) for i in range(5)])
    nm=cm.sum(1); ns=cs.sum(1); ar=np.arange(len(auto))
    placebo_change=(cs[ar,top]/ns)-(cm[ar,top]/nm)
    if int(p7.sum()) != P7_N or abs(float(placebo_change[p7].mean())-P7_DELTA)>1e-9:
        raise RuntimeError('T15_G1_PLACEBO_REPLAY_FAIL')
    return {'vm':vm,'vs':vs,'a':auto,'psg':psg,'epoch_idx':idx,
            's7':a['s7'], 'p7':p7,'m3_label':top,
            's7_delta':float(a['df'][a['s7']].mean()),
            'p7_delta':float(placebo_change[p7].mean()),
            'recordings':sorted(set(psg.tolist()))}


def mask_votes(data, exclusion):
    """T14b Y2: invalidate scorer 4 in SN1 in both sessions, leave S7 fixed.

    For Y2, rerun T07 _compute_arrays to obtain the reselected S7 mask
    (479 epochs), reproducing the frozen T14b Y2 sensitivity.
    """
    vm=data['vm'].copy();vs=data['vs'].copy()
    if exclusion == 'Y2':
        loc=data['psg']==EXCLUDED_PSG
        vm[loc,EXCLUDED_SCORER-1]=-1
        vs[loc,EXCLUDED_SCORER-1]=-1
    elif exclusion!='none':
        raise ValueError('T15_UNKNOWN_EXCLUSION='+str(exclusion))
    return vm,vs


def make_long(data, subset, exclusion='none'):
    """One row for each valid scorer x epoch x session, paired IDs retained."""
    if subset not in ('s7','p7'):
        raise ValueError('T15_BAD_SUBSET')
    vm,vs=mask_votes(data,exclusion)
    if exclusion=='Y2':
        from partA_t07 import _compute_arrays
        recs=[]
        for p in sorted(set(data['psg'].tolist())):
            ix=np.flatnonzero(data['psg']==p)
            recs.append({'name':p,'V_man':vm[ix],'V_semi':vs[ix],
                         'a':data['a'][ix], 'epoch_idx':data['epoch_idx'][ix]})
        y2=_compute_arrays(recs)
        if not np.array_equal(y2['psg_id'],data['psg']) or not np.array_equal(y2['epoch_idx'],data['epoch_idx']):
            raise RuntimeError('T15_Y2_T07_ORDER_MISMATCH')
        loc=np.flatnonzero(y2['s7'])
        if len(loc)!=479 or abs(float(y2['df'][loc].mean())-0.19549882963244133)>1e-9:
            raise RuntimeError('T15_Y2_REPLAY_T14B_FAIL')
    else:
        loc=np.flatnonzero(data[subset])
    target=data['a'] if subset=='s7' else data['m3_label']
    n=len(loc);s=vm.shape[1]
    scorer=np.tile(np.arange(s,dtype=np.int16),n)
    ei=np.repeat(loc,s)
    rnames=np.asarray(data['psg'][ei],dtype=str)
    vals0=vm[ei,scorer];vals1=vs[ei,scorer]
    keep0=vals0>=0;keep1=vals1>=0
    # Explicit, repeatable ordering: first all manual observations, then semi.
    pair=np.arange(n*s,dtype=np.int32)
    sess=np.concatenate([np.zeros(keep0.sum(),dtype=np.int8),
                         np.ones(keep1.sum(),dtype=np.int8)])
    scorer2=np.concatenate([scorer[keep0],scorer[keep1]])
    rid2=np.concatenate([rnames[keep0],rnames[keep1]])
    epid=np.concatenate([ei[keep0],ei[keep1]])
    pair2=np.concatenate([pair[keep0],pair[keep1]])
    y=np.concatenate([(vals0[keep0]==target[ei[keep0]]).astype(np.int8),
                      (vals1[keep1]==target[ei[keep1]]).astype(np.int8)])
    if len(y)<100 or np.any(~np.isin(y,[0,1])):
        raise RuntimeError('T15_LONG_BAD_OUTCOME')
    return dict(y=y,session=sess,scorer=scorer2,recording=rid2,
                epoch=epid,pair=pair2,n_epochs=n,n_rows=len(y),
                exclusion=exclusion,subset=subset)


def cell_summary(long):
    """Scorer x recording cell means using only paired valid observations."""
    import pandas as pd
    sess=long['session']; pair=long['pair']; y=long['y']; recorder=long['recording']; scorer=long['scorer']
    before={int(pair[i]):i for i in np.flatnonzero(sess==0)}
    after={int(pair[i]):i for i in np.flatnonzero(sess==1)}
    shared=sorted(set(before).intersection(after))
    rows=[]
    for rec in sorted(set(recorder.tolist())):
        for sc in sorted(set(scorer.tolist())):
            x=[k for k in shared if recorder[before[k]]==rec and scorer[before[k]]==sc]
            if not x:
                continue
            b=np.asarray([y[before[k]] for k in x],float)
            a=np.asarray([y[after[k]] for k in x],float)
            rows.append({'recording':str(rec),'scorer':f'S{int(sc)+1:02d}',
                         'y':float(np.mean(a-b)),'n':len(x)})
    if len(rows) not in (59,60):
        raise RuntimeError('T15_CELL_COUNT_BAD='+str(len(rows)))
    return pd.DataFrame(rows)


def fit_lmm(long, *, maxiter=1000):
    """Weighted Gaussian scorer-intercept MixedLM, REML, recording fixed.

    statsmodels MixedLM has no direct weights. Transform y, X, Z by sqrt(n)
    before model initialization, preserving one independent cell per row.
    """
    import pandas as pd
    import statsmodels.api as sm
    start=time.monotonic()
    cells=cell_summary(long)
    names=sorted(cells['recording'].unique().tolist())
    cats=pd.Categorical(cells['recording'],categories=names,ordered=True)
    X=np.column_stack([np.ones(len(cells))]+[(np.asarray(cats)==r).astype(float) for r in names[1:]])
    weights=np.sqrt(cells['n'].to_numpy(float))
    mod=sm.MixedLM(endog=cells['y'].to_numpy(float)*weights,
                   exog=X*weights[:,None],
                   groups=cells['scorer'].to_numpy(),
                   exog_re=weights[:,None])
    try:
        with warnings.catch_warnings(record=True) as wrn:
            warnings.simplefilter('always')
            res=mod.fit(reml=True,method='bfgs',maxiter=maxiter,disp=False)
        beta=np.asarray(res.fe_params,float)
        # Mean fitted outcome across five recordings, equal recording weights.
        c=np.r_[1.0,np.full(len(names)-1,1.0/len(names))]
        mean=float(c@beta)
        cov=np.asarray(res.cov_params(),dtype=float)[:len(beta),:len(beta)]
        variance=float(c@cov@c)
        se=math.sqrt(variance) if np.isfinite(variance) and variance>=0 else float('nan')
        ci=[mean-1.96*se,mean+1.96*se] if np.isfinite(se) else [None,None]
        try:
            sd=float(np.sqrt(max(0,float(np.asarray(res.cov_re)[0,0]))))
        except (IndexError,ValueError):
            sd=None
        bad_hessian=any('Hessian matrix' in str(w.message) and
                        'positive definite' in str(w.message) for w in wrn)
        valid=(bool(res.converged) and not bad_hessian and
               np.isfinite(mean) and ci[0] is not None
               and np.all(np.isfinite(cov)) and np.all(np.isfinite(beta)))
        return {'status':'PASS' if valid else 'NONCONVERGED',
                'estimate':mean,'scale':'probability_difference','CI95':ci,
                'marginal_effect':mean,'converged':bool(res.converged),
                'scorer_random_intercept_SD':sd,'residual_scale':float(res.scale),
                'recording_means':{r:float(beta[0]+(beta[i] if i else 0)) for i,r in enumerate(names)},
                'n_cells':len(cells),'n_long_rows':int(long['n_rows']),
                'n_epochs':int(long['n_epochs']),
                'weighting':'sqrt(n_paired) applied to y,X,Z at construction',
                'wald_CI_caveat':'Wald normal CI; inspect convergence',
                'warnings':list(dict.fromkeys(str(w.message) for w in wrn))[:8],
                'wall_time_s':round(time.monotonic()-start,3),
                'post_hoc':True}
    except Exception as exc:
        return {'status':'NOT_RUN','reason':type(exc).__name__+': '+str(exc)[:250],
                'estimate':None,'scale':'probability_difference','CI95':[None,None],
                'marginal_effect':None,'converged':False,
                'n_cells':len(cells),'n_long_rows':int(long['n_rows']),
                'n_epochs':int(long['n_epochs']),
                'wall_time_s':round(time.monotonic()-start,3),'post_hoc':True}


def make_glmm_model(long):
    """Sparse variance-component GLMM with scorer intercept/slope and epoch intercept."""
    import pandas as pd
    import statsmodels.api as sm
    recs=sorted(set(long['recording'].tolist()))
    data=pd.DataFrame({'y':long['y'].astype(int),
      'session':long['session'].astype(int),
      'recording':pd.Categorical(long['recording'],categories=recs,ordered=True),
      'scorer':pd.Categorical(['S%02d'%(int(s)+1) for s in long['scorer']],categories=['S%02d'%(i+1) for i in range(12)]),
      'epoch':pd.Categorical(['E%05d'%int(e) for e in long['epoch']])})
    # The session slope term explicitly multiplies the scorer indicator by
    # session; random slopes are independent variance components here.
    vc={'scorer_intercept':'0 + C(scorer)',
        'scorer_session':'0 + C(scorer):session',
        'epoch_intercept':'0 + C(epoch)'}
    model=sm.BinomialBayesMixedGLM.from_formula('y ~ session + C(recording)',vc,data,
                                               vcp_p=1.0,fe_p=2.0)
    return model


def glm_fit(long,method):
    """Executed in a time-limited child process; returns aggregate only."""
    start=time.monotonic()
    np.random.seed(SEED)
    model=make_glmm_model(long)
    if method=='vb':
        # Explicitly reproduce statsmodels' original seeded VB initial values.
        # A local RandomState prevents RNG state inherited from other routines
        # from changing the optimizer start. Preserve the original BFGS model.
        n_param = model.k_fep + model.k_vcp + model.k_vc
        vb_rng = np.random.RandomState(SEED)
        initial_sd = np.exp(-0.5 + 0.1 * vb_rng.normal(size=n_param))
        fit=model.fit_vb(mean=np.zeros(n_param), sd=initial_sd)
        means=np.asarray(fit.fe_mean,float)
        sds=np.asarray(fit.fe_sd,float)
        vc_mean=np.asarray(fit.vc_mean,float)
        vcp=np.asarray(fit.vcp_mean,float)
    elif method=='map':
        fit=model.fit_map()
        means=np.asarray(fit.fe_mean,float)
        sds=np.asarray(fit.fe_sd,float)
        vc_mean=np.asarray(fit.vc_mean,float)
        vcp=np.asarray(fit.vcp_mean,float)
    else:
        raise ValueError('T15_GLMM_METHOD')
    optimizer=getattr(fit,'optim_retvals',{})
    ok=bool(optimizer.get('success',False))
    pnames=list(model.exog_names)
    if 'session' not in pnames:
        raise RuntimeError('T15_GLMM_SESSION_TERM_MISSING')
    i=pnames.index('session');beta=float(means[i]);se=float(sds[i])
    if not np.isfinite(beta) or not np.isfinite(se) or se<=0:
        raise RuntimeError('T15_GLMM_BAD_ESTIMATE')
    ci=[beta-1.96*se,beta+1.96*se]
    etas=np.asarray(model.exog@means+model.exog_vc@vc_mean).reshape(-1)
    # Reuse the exact fitted random effects from each session. This accounts
    # for each scorer-specific session slope and the common epoch intercept.
    pair=long['pair'];session=long['session']
    b={int(pair[k]):int(k) for k in np.flatnonzero(session==0)}
    a={int(pair[k]):int(k) for k in np.flatnonzero(session==1)}
    common=sorted(set(b).intersection(a))
    ame=float(np.mean(expit(etas[[a[k] for k in common]])-
                      expit(etas[[b[k] for k in common]]))) if common else None
    # vcp_mean is log standard deviation for each variance component.
    vc_sd={nm:float(np.exp(vcp[j])) for j,nm in enumerate(model.vcp_names)}
    return {'status':'PASS' if ok else 'NONCONVERGED',
        'converged':ok,'fit_method':method,
        'estimate':beta,'scale':'log_odds','posterior_SD':se,
        'CI95':ci,'odds_ratio':float(np.exp(beta)),
        'OR_CI95':[float(np.exp(c)) for c in ci],
        'marginal_effect':ame,'marginal_method':'empirical paired standardization; posterior mean fixed and random effects',
        'n_ame_pairs':len(common),'variance_component_SDs':vc_sd,
        'optimizer_message':str(optimizer.get('message',''))[:300],
        'optimizer_iterations':int(optimizer.get('nit',-1)) if 'nit' in optimizer else None,
        'n_epochs':int(long['n_epochs']),'n_long_rows':int(long['n_rows']),
        'wall_time_s':round(time.monotonic()-start,3),'post_hoc':True}


def simulate(seed=42,effect=1.0,slope_sd=.5,epochs_each=100):
    """Synthetic 12 scorer x 5 recording x 100 epochs, no sleep data."""
    rng=np.random.default_rng(seed)
    r=5;e=epochs_each;s=12;n=r*e
    psg=np.repeat(np.array(['SN%d_SleepStages'%i for i in range(1,6)]),e)
    epoch=np.arange(n,dtype=int)
    scorer=np.tile(np.arange(s),n)
    rowep=np.repeat(epoch,s)
    session=np.concatenate([np.zeros(n*s,dtype=int),np.ones(n*s,dtype=int)])
    epoch2=np.tile(rowep,2);scorer2=np.tile(scorer,2)
    rec2=psg[epoch2]
    # The baseline intercept is fixed. Paired uniform draws yield stable
    # differences without imposing a deterministic zero or perfect separation.
    scorer_intercept=rng.normal(0,.30,s)
    scorer_slope=rng.normal(0,slope_sd,s)
    epoch_intercept=rng.normal(0,.22,n)
    rec_offset=np.linspace(-.30,.30,5)
    rec_id=(epoch2//e)
    eta=(-.55+rec_offset[rec_id]+scorer_intercept[scorer2]+epoch_intercept[epoch2]+
          session*(effect+scorer_slope[scorer2]))
    u=rng.uniform(0,1,n*s)
    uv=np.tile(u,2)  # deterministic coupling; null observations are identical.
    y=(uv<expit(eta)).astype(np.int8)
    true_ame=float(np.mean(expit(eta[n*s:])-expit(eta[:n*s])))
    return dict(y=y,session=session.astype(np.int8),scorer=scorer2.astype(np.int16),
        recording=rec2,epoch=epoch2.astype(np.int32),pair=np.tile(np.arange(n*s),2),
        n_epochs=n,n_rows=len(y),subset='synthetic',exclusion='none',
        true_probability_effect=true_ame)
