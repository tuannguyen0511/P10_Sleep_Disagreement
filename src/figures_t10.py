"""P10 T10 figures. Registry values are the ONLY empirical plot inputs.

No fitting, inference, model loading, or alternative estimands.  A missing
source yields an honestly labelled MISSING panel rather than fabricated ROC.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from registry_t10 import get, MISSING, sha

STAGES=['W','N1','N2','N3','REM']
COLORS=['#E69F00','#56B4E9','#0072B2','#000000','#D55E00']
MANUAL='#999999';SEMI='#009E73';AUTO='#CC79A7'
DOUBLE=174/25.4; SINGLE=84/25.4


def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,
        'axes.titlesize':8,'xtick.labelsize':7,'ytick.labelsize':7,
        'pdf.fonttype':42,'ps.fonttype':42,'savefig.transparent':False,
        'axes.spines.top':False,'axes.spines.right':False})


class PlotData:
    def __init__(self,reg:dict):self.reg=reg;self.trace=set()
    def use(self,key,default=MISSING):
        self.trace.add(key)
        return get(self.reg,key,default)
    def use_or_empty(self,key):
        x=self.use(key)
        return x if x!=MISSING else None


def label(ax,name):
    ax.text(-.1,1.02,name,transform=ax.transAxes,fontsize=9,fontweight='bold',va='bottom')


def empty(ax,msg):
    ax.set_xticks([]);ax.set_yticks([])
    ax.text(.5,.5,'MISSING\n'+msg,transform=ax.transAxes,ha='center',va='center',
            fontsize=8,color='#666666',wrap=True)
    for sp in ax.spines.values():sp.set_visible(False)


def save(fig,folder,name,trace:PlotData,manifest:dict):
    folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(folder/(name+'.pdf'),bbox_inches='tight',pad_inches=.09)
    fig.savefig(folder/(name+'.png'),dpi=600,bbox_inches='tight',pad_inches=.09)
    plt.close(fig)
    manifest[name]={'source_keys':sorted(trace.trace),'pdf_sha256':sha(folder/(name+'.pdf')),
                    'png_sha256':sha(folder/(name+'.png')),'dpi':600}


def figure1(out,reg,manifest):
    d=PlotData(reg);n=d.use('T07.sample.n_psg');s=d.use('T06.D.n_paired_scorers')
    if s==MISSING:s=12  # fixed design feature, not an empirical result
    fig,ax=plt.subplots(figsize=(DOUBLE,3.4));ax.set(xlim=(0,10),ylim=(0,6));ax.axis('off')
    def node(x,y,w,h,text,color='#EDF4F8'):
        r=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.12',facecolor=color,
                         edgecolor='#444444',linewidth=.7);ax.add_patch(r)
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=7.5)
    def arrow(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=11,
                                                linewidth=.9,color='#555555'))
    node(.3,4.6,3.4,.85,f'PSG-IPA: {n} PSG · {s} scorers', '#F9F5EA')
    node(.3,3.2,1.5,.65,'Manual scoring', '#ECECEC')
    node(2.3,3.2,1.6,.65,'Semiauto scoring', '#E7F6EE')
    node(4.45,3.2,1.1,.65,'Auto labels', '#F9E9F2')
    arrow((1.8,3.5),(2.3,3.5));ax.text(2.05,3.95,'≥4 months',ha='center',fontsize=7)
    node(1.1,1.7,3.1,.85,'Part A: HA1–HA4\nHuman-only comparisons', '#E8F5EF')
    for x in (1.05,3.0,4.6):arrow((x,3.2),(2.8,2.55))
    node(6.4,4.6,3.1,.75,'HMC → M1 / M2', '#E5F0FC')
    node(6.4,3.2,3.1,.75,'Sleep-EDFx → M0', '#E5F0FC')
    node(6.3,1.7,3.3,.85,'Part B: HB1–HB4\nExternal model-based analysis', '#E5F0FC')
    arrow((7.9,4.6),(7.9,2.55));arrow((8.5,3.2),(8.5,2.55))
    arrow((4.0,3.45),(6.5,2.3))
    ax.text(.06,.97,'a',transform=ax.transAxes,fontweight='bold')
    save(fig,out,'Fig1_StudyDesign',d,manifest)


def figure2(out,reg,manifest):
    d=PlotData(reg);fig,axs=plt.subplots(2,2,figsize=(DOUBLE,6.3),
                                     gridspec_kw={'wspace':.37,'hspace':.46})
    ax=axs[0,0];label(ax,'a')
    ids=d.use('VIS.hypnodensity.epoch_idx');psg=d.use('VIS.median_psg_id')
    mm=d.use('VIS.hypnodensity.manual');ss=d.use('VIS.hypnodensity.semi');auto=d.use('VIS.hypnodensity.auto')
    if any(x==MISSING for x in (ids,psg,mm,ss,auto)):
        empty(ax,'Hypnodensity visual data unavailable')
    else:
        ix=np.asarray(ids);m=np.asarray(mm);s=np.asarray(ss);a=np.asarray(auto)
        for start,q in [(0,m),(1.15,s)]:
            lo=np.full(len(ix),start,float)
            for k,color in enumerate(COLORS):
                hi=lo+q[:,k]
                ax.fill_between(ix,lo,hi,step='mid',color=color,linewidth=0)
                lo=hi
        ax.plot(ix,1.15+a/5,linewidth=.35,color=AUTO,alpha=.8)
        ax.set_ylim(0,2.35);ax.set_yticks([.5,1.65],['Manual','Semi'])
        ax.set_xlabel('Original 30 s epoch index');ax.set_ylabel(str(psg).split('_')[0])
        ax.set_xlim(ix.min(),ix.max())
        ax.text(.97,.97,'Auto: magenta trace',transform=ax.transAxes,
                ha='right',va='top',fontsize=6,color=AUTO)
    ax=axs[0,1];label(ax,'b')
    per=d.use('T07.HA1.per_psg');mean=d.use('T07.HA1.estimate');ci=d.use('T07.HA1.ci95_block10')
    if MISSING in (per,mean,ci):empty(ax,'HA1 registry value')
    else:
        names=sorted(per); y=np.arange(len(names));vals=[per[k] for k in names]
        ax.scatter(vals,y,s=25,facecolors='none',edgecolors=SEMI,label='PSG')
        ax.errorbar([mean],[len(names)+.45],xerr=[[mean-ci[0]],[ci[1]-mean]],
                    fmt='D',color='#000000',markersize=4,capsize=3,label='Pooled 95% CI')
        ax.axvline(0,color='#aaaaaa',linewidth=.7);ax.set_yticks(list(y)+[len(names)+.45],
              [x.split('_')[0] for x in names]+['Pooled'])
        ax.invert_yaxis();ax.set_xlabel('ΔH (semi − manual), bits');ax.legend(loc='lower right',fontsize=6)
    ax=axs[1,0];label(ax,'c'); rates=d.use('VIS.S7_rates_by_psg')
    if rates==MISSING:empty(ax,'S7 descriptive proportions')
    else:
        names=sorted(rates);y=np.arange(len(names));r=[rates[x] for x in names]
        for j,x in enumerate(r):
            ax.plot([x['auto_man'],x['auto_semi']],[j+.12,j+.12],color=AUTO,alpha=.7)
            ax.plot([x['majority_man'],x['majority_semi']],[j-.12,j-.12],color=SEMI,alpha=.7)
            for k,key,col in [(0,'auto_man',AUTO),(1,'auto_semi',AUTO),
                              (0,'majority_man',SEMI),(1,'majority_semi',SEMI)]:
                ax.scatter([x[key]],[j+.12 if 'auto' in key else j-.12],
                    facecolors='none' if k==0 else col,edgecolors=col,s=16,linewidth=.8)
        ax.set_yticks(y,[n.split('_')[0] for n in names]);ax.invert_yaxis()
        ax.set_xlabel('Mean vote fraction on S7');ax.set_xlim(0,1)
        ax.plot([],[],color=AUTO,label='Auto');ax.plot([],[],color=SEMI,label='Manual majority')
        ax.legend(fontsize=6,loc='lower right')
    ax=axs[1,1];label(ax,'d'); scorers=d.use('T07.HA4.scorers')
    if scorers==MISSING:empty(ax,'Scorer-level κ not reported')
    else:
        for row in scorers:
            ax.plot([0,1],[row['kappa_auto_man'],row['kappa_auto_semi']],color=AUTO,
                    linewidth=.6,alpha=.6)
            ax.plot([2,3],[row['kappa_loo_man'],row['kappa_loo_semi']],color=SEMI,
                    linewidth=.6,alpha=.6)
            ax.plot([0,1],[row['kappa_auto_man'],row['kappa_auto_semi']],'.',color=AUTO,markersize=2)
            ax.plot([2,3],[row['kappa_loo_man'],row['kappa_loo_semi']],'.',color=SEMI,markersize=2)
        ax.set_xticks([0,1,2,3],['Auto\nMan','Auto\nSemi','LOO\nMan','LOO\nSemi'])
        ax.set_xlim(-.3,3.3);ax.set_ylabel('Cohen κ');ax.grid(axis='y',alpha=.2)
    save(fig,out,'Fig2_PartA',d,manifest)


def figure3(out,reg,manifest):
    d=PlotData(reg)
    # Frozen T07 has high-minus-low subgroup contrasts, not tertile means/CIs.
    subgroup=d.use('T07.S1.tertile_subgroup_means')
    ci=d.use('T07.S1.tertile_subgroup_ci')
    fig,ax=plt.subplots(figsize=(SINGLE,2.5));label(ax,'a')
    if subgroup==MISSING or ci==MISSING:
        empty(ax,'S1 subgroup tertile means or CIs\nnot preserved in frozen T07 JSON')
    else:
        ax.set_xlabel('Manual-entropy tertile');ax.set_ylabel('Δf')
        for name,val in subgroup.items():
            ax.errorbar([0,1,2],val,yerr=np.asarray(ci[name]).T,fmt='o-',label=name)
        ax.legend(fontsize=6)
    save(fig,out,'Fig3_S1_Preregistered_MISSING',d,manifest)


def figure4(out,reg,manifest):
    d=PlotData(reg);fig,axs=plt.subplots(1,2,figsize=(DOUBLE,3.35),
                                        gridspec_kw={'wspace':.45})
    ax=axs[0];label(ax,'a')
    rows=[]
    for model in ('M2','M1'):
        for typ in ('HB3','S4'):
            pr=d.use(f'T09.{typ}.{model}.per_psg');pl=d.use(f'T09.{typ}.{model}.pooled')
            rows.append((model,typ,pr,pl))
    if any(pr==MISSING or pl==MISSING for _,_,pr,pl in rows):
        empty(ax,'HB3 / S4 PSG estimates')
    else:
        for j,(model,typ,pr,pooled) in enumerate(rows):
            y=j*1.4; vals=[r['rho'] for r in pr]
            ax.scatter(vals,np.linspace(y-.3,y+.3,len(vals)),s=15,
                       facecolors='none',edgecolors=SEMI if typ=='HB3' else AUTO)
            mean=pooled['rho_pooled'];ci=pooled['ci95']
            ax.errorbar(mean,y,xerr=[[mean-ci[0]],[ci[1]-mean]],fmt='D',
                        color='#000000',capsize=2,markersize=3)
        ax.axvline(0,color='#999999',linewidth=.7)
        ax.set_yticks([i*1.4 for i in range(4)],[m+' '+t for m,t,_,_ in rows]);ax.invert_yaxis()
        ax.set_xlabel('Spearman ρ (hollow = PSG; diamond = pooled)')
    ax=axs[1];label(ax,'b')
    baseline=d.use('T09.HB1.models.M2.extended_auroc')
    delta=d.use('T09.HB1.models.M2.delta_auroc')
    roc=d.use('T09.HB1.oof_predictions')
    if roc==MISSING:
        empty(ax,'LOPO ROC coordinates not saved in T09.\nAUROC and ΔAUROC are in the registry;\nno curve reconstructed or invented.')
    else:
        empty(ax,'ROC source format requires Director review')
    save(fig,out,'Fig4_PartB',d,manifest)


def supplementary(out,reg,manifest):
    d=PlotData(reg)
    fig,axs=plt.subplots(1,3,figsize=(DOUBLE,2.4))
    for ax,model,src in zip(axs,('M0','M1','M2'),('T06.C.models.hard.overall.confusion_matrix',
                          'T08.psgipa.M1.overall.confusion_matrix','T08.psgipa.M2.overall.confusion_matrix')):
        cm=d.use(src);ax.set_title(model,fontsize=8)
        if cm==MISSING or any(isinstance(z,str) for row in cm for z in row):
            empty(ax,'Exact matrix cells redacted (<10)')
        else:
            m=np.asarray(cm,float);s=m.sum(1,keepdims=True)
            norm=np.divide(m,s,out=np.zeros_like(m),where=s>0)
            ax.imshow(norm,cmap='Blues',vmin=0,vmax=1)
            ax.set_xticks(range(5),STAGES,rotation=45);ax.set_yticks(range(5),STAGES)
    save(fig,out,'FigS1_Confusion_Matrices',d,manifest)

    d=PlotData(reg);fig,axs=plt.subplots(1,3,figsize=(DOUBLE,2.7),sharex=True,sharey=True)
    rel=d.use('VIS.reliability_M2')
    if rel==MISSING:
        for ax in axs:empty(ax,'Frozen calibration bins missing')
    else:
        for ax,(method,bins) in zip(axs,rel.items()):
            for k,stage in enumerate(STAGES):
                x=[b['confidence'] for b in bins[k] if b['n'] and b['confidence'] is not None]
                y=[b['soft_target'] for b in bins[k] if b['n'] and b['soft_target'] is not None]
                ax.plot(x,y,'o-',color=COLORS[k],linewidth=.6,markersize=2,label=stage)
            ax.plot([0,1],[0,1],color='#888888',linestyle=':',linewidth=.7)
            ax.set_title(method.replace('_',' '));ax.set_xlabel('Predicted probability')
        axs[0].set_ylabel('Mean manual vote fraction');axs[2].legend(fontsize=6,loc='best')
    save(fig,out,'FigS2_Reliability_M2',d,manifest)

    d=PlotData(reg);fig,ax=plt.subplots(figsize=(DOUBLE,3.0));hist=d.use('VIS.entropy_by_stage')
    if hist==MISSING:empty(ax,'Frozen annotation entropy distributions missing')
    else:
        xx=[];pos=[];face=[]
        for i,stage in enumerate(STAGES):
            for offset,key,col in [(-.17,'manual',MANUAL),(.17,'semi',SEMI)]:
                arr=hist[stage][key]
                if arr:xx.append(arr);pos.append(i+offset);face.append(col)
        v=ax.violinplot(xx,positions=pos,widths=.28,showmeans=False,showextrema=False)
        for patch,col in zip(v['bodies'],face):patch.set_facecolor(col);patch.set_edgecolor('#777777');patch.set_alpha(.75)
        ax.set_xticks(range(5),STAGES);ax.set_ylabel('Annotator entropy (bits)')
        ax.plot([],[],color=MANUAL,label='Manual');ax.plot([],[],color=SEMI,label='Semi');ax.legend(fontsize=7)
    save(fig,out,'FigS3_Entropy_By_Stage',d,manifest)

    d=PlotData(reg);fig,axs=plt.subplots(1,2,figsize=(DOUBLE,2.5))
    rho=d.use('T04.h1.rho_hard');ci=d.use('T04.h1.ci_hard');ec_h=d.use('T04.h2.ece_hard');ec_s=d.use('T04.h2.ece_soft')
    ax=axs[0];label(ax,'a')
    if rho==MISSING or ci==MISSING:empty(ax,'Frozen T04 H1')
    else:
        ax.errorbar([rho],[0],xerr=[[rho-ci[0]],[ci[1]-rho]],fmt='D',capsize=3,color='#444444')
        ax.axvline(0,color='#aaa',linewidth=.8);ax.set_yticks([]);ax.set_xlabel('T04 H1 Spearman ρ')
    ax=axs[1];label(ax,'b')
    if ec_h==MISSING or ec_s==MISSING:empty(ax,'Frozen T04 H2')
    else:
        ax.bar(['Hard','Smoothed'],[ec_h,ec_s],color=[MANUAL,SEMI]);ax.set_ylabel('T04 Soft-ECE')
    save(fig,out,'FigS4_Frozen_T04',d,manifest)


def render_figures(reg:dict,out:Path)->dict:
    style()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('T10_FIGURES_EXIST_NO_OVERWRITE')
    manifest={}
    figure1(out,reg,manifest)
    figure2(out,reg,manifest)
    figure3(out,reg,manifest)
    figure4(out,reg,manifest)
    supplementary(out,reg,manifest)
    (out/'t10_figure_trace.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    return manifest
