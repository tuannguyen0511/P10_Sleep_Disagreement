"""T10 paper tables from frozen registry only; no estimand recomputation."""
from __future__ import annotations
import csv
import json
from pathlib import Path
from registry_t10 import get,MISSING,sha


class Ref:
    def __init__(self,r):self.r=r;self.keys=set()
    def v(self,k):self.keys.add(k);return get(self.r,k)
    def done(self):return sorted(self.keys)


def display(x,*,count=False):
    if x==MISSING or x is None:return 'MISSING'
    if count and isinstance(x,int) and 1<=x<=9:return '<10'
    if isinstance(x,float):return f'{x:.6g}'
    if isinstance(x,(dict,list)):return json.dumps(x,ensure_ascii=False,separators=(',',':'))
    return str(x)


def ci(x):
    if x==MISSING or x is None:return 'MISSING'
    return '['+', '.join(display(z) for z in x)+']'


def _emit(out:Path,name:str,headers:list[str],rows:list[dict],ref:Ref,manifest:dict):
    out.mkdir(parents=True,exist_ok=True)
    csvp=out/(name+'.csv');mdp=out/(name+'.md')
    if csvp.exists() or mdp.exists():raise FileExistsError('T10_TABLE_EXISTS_NO_OVERWRITE='+name)
    with csvp.open('x',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=headers,extrasaction='ignore');w.writeheader();w.writerows(rows)
    with mdp.open('x',encoding='utf8') as f:
        f.write('| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n')
        for row in rows:
            vals=[str(row.get(h,'' )).replace('|','\\|').replace('\n',' ') for h in headers]
            f.write('| '+' | '.join(vals)+' |\n')
    manifest[name]={'rows':len(rows),'source_keys':ref.done(),
                    'csv_sha256':sha(csvp),'md_sha256':sha(mdp)}


def table1(reg,out,manifest):
    r=Ref(reg);rows=[];sample=r.v('T07.sample.per_psg');per=r.v('T07.D.per_psg')
    if sample==MISSING:sample={}
    if per==MISSING:per={}
    for psg in sorted(sample):
        dat=sample[psg];ent=per.get(psg,{})
        rows.append({'PSG':psg,'Total epochs':display(dat.get('total',MISSING),count=True),
          'Included T07':display(dat.get('included',MISSING),count=True),
          'Excluded T07':display(dat.get('excluded',MISSING),count=True),
          'Pairwise κ manual':display(r.v('T07.D.per_psg_pairwise_kappa')),
          'Pairwise κ semi':display(r.v('T07.D.per_psg_pairwise_kappa')),
          '12/12 manual (%)':display(r.v('T07.D.per_psg_12_agreement')),
          '12/12 semi (%)':display(r.v('T07.D.per_psg_12_agreement')),
          'κ(auto, manual majority)':display(r.v('T07.D.per_psg_auto_kappa')),
          'H manual (bits)':display(ent.get('mean_hman',MISSING)),
          'H semi (bits)':display(ent.get('mean_hsemi',MISSING))})
    headers=list(rows[0]) if rows else ['PSG','Total epochs','Included T07','Excluded T07']
    _emit(out,'Table1_PSG_Descriptives',headers,rows,r,manifest)


def table2(reg,out,manifest):
    r=Ref(reg);rows=[]
    holistic=r.v('T09.Holm');family=holistic.get('family',[]) if isinstance(holistic,dict) else []
    padj=holistic.get('p_adjusted_holm',[]) if isinstance(holistic,dict) else []
    def add(name,definition,val,ci_data,p,points=MISSING,direction=MISSING):
        holm=padj[family.index(name)] if name in family and len(padj)==len(family) else MISSING
        rows.append({'Analysis':name,'Definition':definition,'Estimate':display(val),
            '95% CI':ci(ci_data),'p (raw)':display(p),'p (Holm)':display(holm),
            'PSGs same direction':display(direction,count=True),
            'Interpretation':points if points!=MISSING else 'Exploratory or descriptive'})
    for name,description in [('HA1','Mean Hsemi - Hmanual'),('HA2','Δf high - low tertile'),
                             ('HA3','Mean Δf on S7')]:
        add(name,description,r.v(f'T07.{name}.estimate'),r.v(f'T07.{name}.ci95_block10'),
            r.v(f'T07.{name}.p_raw_block10'),direction=MISSING)
    add('HA4','Scorer-level paired κ contrast, Hodges–Lehmann',r.v('T07.HA4.hodges_lehmann'),
        r.v('T07.HA4.hodges_lehmann_ci95'),r.v('T07.HA4.p_raw_two_sided'))
    for name,definition,es,ci_key,pkey in [
        ('HB1','M2 LOPO ΔAUROC','T09.HB1.models.M2.delta_auroc',
         'T09.HB1.models.M2.bootstrap_block10.ci95',None),
        ('HB2','M2 LOPO - raw soft NLL (primary)','T09.HB2.models.M2.comparisons.c_minus_a.estimate_a_minus_b.soft_nll',
         'T09.HB2.models.M2.comparisons.c_minus_a.CI.block10.soft_nll',None),
        ('HB3','M2 pooled Spearman(ΔH,Hmodel)','T09.HB3.M2.pooled.rho_pooled',
         'T09.HB3.M2.pooled.ci95','T09.HB3.M2.pooled.p_raw'),
        ('HB4','M2 P(argmax=manual) - P(argmax=auto), S7','T09.HB4.models.M2.estimate',
         'T09.HB4.models.M2.bootstrap_block10.ci95',None),
        ('S1','Tertile subgroup contrast, auto agreement','T07.S1.auto_agrees_manual_majority.estimate',
         'T07.S1.auto_agrees_manual_majority.ci95_block10','T07.S1.auto_agrees_manual_majority.p_raw_block10'),
        ('S2','Δg on S7','T07.S2.mean_delta_g_S7.estimate',
         'T07.S2.mean_delta_g_S7.ci95_block10','T07.S2.mean_delta_g_S7.p_raw_block10'),
        ('S3','Fisher-z pooled Spearman(Δf,Hmanual)','T07.S3.pooled.rho_pooled',
         'T07.S3.pooled.ci95','T07.S3.pooled.p_raw'),
        ('S4','M2 partial Spearman(ΔH,Hmodel | Hmanual)','T09.S4.M2.pooled.rho_pooled',
         'T09.S4.M2.pooled.ci95','T09.S4.M2.pooled.p_raw')]:
        p=r.v(pkey) if pkey else 'Not prespecified'
        add(name,definition,r.v(es),r.v(ci_key),p)
    _emit(out,'Table2_Preregistered_Hypotheses',list(rows[0]),rows,r,manifest)


def table3(reg,out,manifest):
    r=Ref(reg);rows=[]
    for name,source,test,external,loo in [
        ('M0','Sleep-EDFx','T03','T06.C.models.hard.overall',
         'T06.D.models_vs_loo.hard.mean_kappa_vs_11_human_consensus'),
        ('M1','HMC','T08.hmc_test.M1','T08.psgipa.M1.overall',
         'T08.psgipa.M1.mean_kappa_vs_11_human_consensus'),
        ('M2','HMC','T08.hmc_test.M2','T08.psgipa.M2.overall',
         'T08.psgipa.M2.mean_kappa_vs_11_human_consensus')]:
        ktest='T03' if name=='M0' else test
        rows.append({'Model':name,'Train/source domain':source,
             'Source accuracy':display(r.v(ktest+'.accuracy')),
             'Source κ':display(r.v(ktest+'.kappa')),
             'Source macro-F1':display(r.v(ktest+'.macro_f1')),
             'PSG-IPA accuracy':display(r.v(external+'.accuracy')),
             'PSG-IPA κ':display(r.v(external+'.kappa')),
             'PSG-IPA macro-F1':display(r.v(external+'.macro_f1')),
             'κ vs human LOO 11':display(r.v(loo)),
             'Human κ LOO [min,median,max]':','.join(display(r.v('T06.D.'+attr))
                for attr in ('human_loo_min','human_loo_median','human_loo_max'))})
    _emit(out,'Table3_Model_Benchmarks',list(rows[0]),rows,r,manifest)


def tables1(reg,out,manifest):
    r=Ref(reg);rows=[]
    for model in ('M2','M1'):
        for psg in ['OVERALL']+sorted((r.v('T07.sample.per_psg') if r.v('T07.sample.per_psg')!=MISSING else {}).keys()):
            base=f'T09.HB2.models.{model}'
            for m in ('a_raw','b_source_temperature','c_target_lopo'):
                k=f'{base}.overall.{m}' if psg=='OVERALL' else f'{base}.per_psg.{psg}.{m}'
                rows.append({'Model':model,'PSG':psg,'Calibration':m,
                        'Soft NLL':display(r.v(k+'.soft_nll')),
                        'Soft Brier':display(r.v(k+'.soft_brier')),
                        'Soft-ECE':display(r.v(k+'.soft_ece')),
                        'Source T':display(r.v(base+'.source_temperature.T')),
                        'LOPO folds (T,b)':display(r.v(base+'.target_lopo_folds')) if psg=='OVERALL' else ''})
    _emit(out,'TableS1_HB2_Calibration',list(rows[0]),rows,r,manifest)


def write_tables(reg,out:Path)->dict:
    if out.exists() and any(out.iterdir()):raise FileExistsError('T10_TABLE_DIRECTORY_NOT_EMPTY')
    m={}
    table1(reg,out,m);table2(reg,out,m);table3(reg,out,m);tables1(reg,out,m)
    (out/'t10_table_trace.json').write_text(json.dumps(m,indent=2),encoding='utf8')
    return m
