"""Published comparisons use exact assay records. Expanded comparisons use annotation labels."""
from pathlib import Path
import os, json, re
import pandas as pd
import numpy as np
from scipy.stats import spearmanr


def main():
    D = Path.cwd()
    out=D/'report'
    out.mkdir(exist_ok=True)
    def save(t,name):
     t.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
    def readmode(m):
     df=pd.read_csv('work/'+m+'_features.csv')
     for s in ['raw','final']:
      df=df.join(pd.read_csv('work/'+m+'_'+s+'_stats.csv').set_index('key').add_prefix(s+'_'),on='key',validate='one_to_one')
     return df
    x=pd.concat([readmode('Pos'),readmode('Neg')],ignore_index=True)
    a=pd.read_csv('table_ii.csv')
    b=pd.read_csv('Table_E4_mapping.csv')
    ref=set(a.published_name)
    ref32=set(a.loc[a.published_cohort_independent.eq('Yes'),'published_name'])
    ref4=set(b.published_name)
    assert [len(ref),len(ref32),len(ref4),len(ref4&ref)]==[40,32,39,29]
    # Retain stereochemistry and explicit isomer groups. Collapse replicate suffixes only at label level.
    def base(s):
     s=re.sub(r'_[0-9]+(?:\.[0-9]+)?$','',s.strip())
     return re.sub(r'\s+\((?:[Pp]eak )?\d+\)$','',s)
    alias={}
    for r in pd.concat([a,b]).itertuples():
     z=base(r.feature_id).casefold()
     assert z not in alias or alias[z]==r.published_name
     alias[z]=r.published_name
    for s in ref|ref4: alias[s.casefold()]=s
    alias['galactose (peak 2) (or gulose)']='Galactose/gulose'
    def combined(f):
     k=base(f).casefold()
     return alias.get(k,base(f))
    x['label']=x.feature_id.map(combined)
    def labelkey(t):
     return set(zip(t['mode'],t.feature_id))
    for key,t in [('Table_II',a),('Table_E4',b)]:
     x[key]=[(m,f) in labelkey(t) for m,f in zip(x['mode'],x.feature_id)]
     assert x[key].sum()==len(t)
     assert (x.loc[x[key],'QC']=='retained').all()
     assert (x.loc[x[key],'named']==1).all()
    for s in ['raw','final']:
     for g in ['main','ics']:
      for fam in ['named','all']:
       x[s+'_'+g+'_'+fam]=x[s+'_'+g+'_p'].lt(.05)&x[s+'_'+g+'_q_'+fam].lt(.10)
     for model in ['named','named_cat','all_named','all_named_cat','fixed_hits','fixed_hits_cat','reference','reference_cat','named_log']:
      col=s+'_'+model
      x[col+'_max']=x[[col+'_vip'+str(i) for i in range(1,4)]].max(axis=1)
      x[col+'_pass']=x[col+'_max'].lt(1)
     for mod in ['named','named_cat']:
      assert x[s+'_'+mod+'_max'].notna().equals(x[s+'_main_named'])
    def as_modes(t):
     return '/'.join(m for m in ['Pos','Neg'] if m in set(t['mode']))
    def labels(ix):
     return set(x.loc[ix,'label'])
    def yn(test): return 'Yes' if test else 'No'
    n=x.named.eq(1)&x.QC.eq('retained')
    rows=[]
    for name,t in x.loc[n].groupby('label',sort=True):
     r=dict(label=name,Table_II=yn(name in ref),Table_II_32=yn(name in ref32),Table_E4=yn(name in ref4))
     for s in ['raw','final']:
      for group,col in [('significant','main_named'),('screened','named_pass'),('categorical','named_cat_pass'),('ICS','ics_named')]:
       u=t.loc[t[s+'_'+col]]
       r[s+'_'+group]=as_modes(u) or 'None'
       if s=='final' and group=='screened':
        r['final_origin']=('Published mode' if u.Table_II.any() else 'Other mode or peak' if name in ref else 'Outside Table II') if len(u) else 'None'
        r['final_pass_IDs']=' | '.join(z.mode+' '+z.feature_id for z in u.itertuples())
     if any(r[s+'_'+c]!='None' for s in ['raw','final'] for c in ['significant','ICS']) or name in ref|ref4: rows.append(r)
    names=pd.DataFrame(rows)
    save(names,'Name_inventory')
    save(x.loc[n,['key','mode','feature_id','label','Table_II','Table_E4','raw_main_named','final_main_named','raw_named_pass','final_named_pass','final_named_cat_pass','raw_ics_named','final_ics_named']],'Label_key')
    save(x,'All_statistics')
    def mapped(t,g):
     z=t.merge(x,on=['mode','feature_id'],validate='one_to_one')
     assert z.published_name.equals(z.label) and len(z)==len(t)
     cols=['published_name','mode','feature_id','published_log2FC','QC']
     if g=='main':cols+=['published_cohort_independent','found_in_sensitivity_analysis']
     for s in ['raw','final']:
      cols+=[s+'_'+g+'_'+i for i in ['log2FC','p','q_named','q_all','named','all']]
      if g=='main':cols+=[s+'_'+mod+'_max' for mod in ['named','named_cat','reference','fixed_hits']]
     save(z[cols],g+'_records')
     rr=[]
     for name,k in z.groupby('published_name'):
      r=dict(name=name,modes=as_modes(k),pub_fc=k.published_log2FC.iat[0])
      r['pub32']=name in ref32
      r['pubE4']=name in ref4
      for s in ['raw','final']:
       r[s+'_fc']=k[s+'_'+g+'_log2FC'].mean()
       r[s+'_modes']=as_modes(k[k[s+'_'+g+'_named']]) or 'None'
       r[s+'_hit']=k[s+'_'+g+'_named'].any()
       r[s+'_hit_all']=k[s+'_'+g+'_all'].any()
       if g=='main':
        for mod in ['named','named_cat','reference','reference_cat','fixed_hits','fixed_hits_cat','all_named','all_named_cat','named_log']:
         r[s+'_'+mod+'_pass']=k[s+'_'+mod+'_pass'].any()
        r[s+'_ics_in_main_modes']=k[s+'_ics_named'].any()
      r['same_direction']=np.sign(r['pub_fc'])==np.sign(r['final_fc'])
      rr.append(r)
     y=pd.DataFrame(rr)
     if g=='main':
      y['outcome']=np.select([~y.final_hit,y.final_named_pass,~y.pub32],['Below threshold','Retained','Published cohort flag'],default='New cohort flag')
      y['any_mode_hit']=y.name.isin(labels(x.final_main_named))
      y['any_mode_pass']=y.name.isin(labels(x.final_named_pass))
      y['any_mode_cat']=y.name.isin(labels(x.final_named_cat_pass))
     save(y,g+'_names')
     print(g,'modes',len(z),z['raw_'+g+'_named'].sum(),z['final_'+g+'_named'].sum(),'names',len(y),y.sum(numeric_only=True).to_dict())
     print('correlation',spearmanr(y.pub_fc,y.final_fc),'max raw gap',abs(y.pub_fc-y.raw_fc).max())
     print('misses',y.loc[~y.final_hit,'name'].tolist())
     return y,z
    y,z=mapped(a,'main')
    h,u=mapped(b,'ics')
    print(y[['name','outcome','final_named_cat_pass','any_mode_pass']].to_string(index=False))
    results=[]
    for lab,flag,reference,source in [('Main','main_named',ref,'Table_II'),('Cohort numeric','named_pass',ref32,'Table_II'),('Cohort categorical','named_cat_pass',ref32,'Table_II'),('High-dose ICS','ics_named',ref4,'Table_E4')]:
     cur=x['final_'+flag]
     old=x['raw_'+flag]
     exact=labels(cur&x[source])&reference
     total=labels(cur); prior=labels(old)
     outonly=total-reference
     print(lab,'exact',len(exact),'other',total&reference-exact,'missing',reference-total,'additional',len(outonly),'newly significant',len(outonly-prior))
     results.append(dict(analysis=lab,reference_names=len(reference),matched_records=int((cur&x[source]&x.label.isin(reference)).sum()),reported_mode=len(exact),other_mode_only=len((total&reference)-exact),not_recovered=len(reference-total),final_labels=len(total),shared_labels=len(total&reference),additional_labels=len(outonly),additional_already_input=len(outonly&prior),additional_only_final=len(outonly-prior),input_labels=len(prior),input_final_shared=len(total&prior),input_only=len(prior-total),final_only=len(total-prior)))
    save(pd.DataFrame(results),'Set_comparisons')
    print(pd.DataFrame(results).to_string(index=False))
    print('ICS and main support',len(labels(x.final_ics_named)&labels(x.final_main_named)),len(labels(x.final_ics_named)&labels(x.final_named_pass)),len(set(y.loc[y.final_named_pass,'name'])&labels(x.final_ics_named)))
    print('published main/ICS strict',len(set(y.loc[y.final_hit,'name'])&set(h.loc[h.final_hit,'name'])),len(set(y.loc[y.final_named_pass,'name'])&set(h.loc[h.final_hit,'name'])))
    print('new mode hits',x.loc[x.final_main_named&~x.Table_II&x.label.isin(ref),['mode','feature_id','label','final_named_max','final_named_cat_max']].to_string(index=False))
    print('expanded duplicate labels',x.loc[x.final_main_named].groupby('label').size().loc[lambda s:s>1].to_dict())
    print('published numeric/categorical shared',len(y[y.pub32 & y.final_named_pass & y.final_named_cat_pass]))
    print('outside table II, final-only by label',sorted(labels(x.final_main_named)-ref-labels(x.raw_main_named)))
    print('new screen names outside table II, not present with input screen',sorted(labels(x.final_named_pass)-ref-labels(x.raw_named_pass)))
    print('per feature paired')
    rows=[]
    for m in ['Pos','Neg']:
     for fam in ['named','all']:
      for g in ['main','ics']:
       t=x.loc[x['mode'].eq(m)&x.QC.eq('retained')&((x.named==1) if fam=='named' else True)]
       p=t['raw_'+g+'_'+fam];q=t['final_'+g+'_'+fam]
       rows.append([m,fam,g,len(t),p.sum(),q.sum(),(p&q).sum(),(p&~q).sum(),(~p&q).sum()])
    tab=pd.DataFrame(rows,columns=['mode','family','analysis','tested','input','final','both','input_only','final_only'])
    print(tab.to_string(index=False))
    save(tab,'Paired_feature_counts')
    assert z.final_main_named.sum()==45 and y.final_hit.sum()==36 and y.final_named_pass.sum()==25
    assert y.same_direction.all() and (y.final_named_pass<=y.pub32).all()
    assert len(y)==40 and len(h)==39


if __name__ == "__main__":
    main()
