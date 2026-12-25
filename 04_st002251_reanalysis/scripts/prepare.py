from pathlib import Path
import sys,os,json,hashlib
import pandas as pd, numpy as np


def main():
    D = Path.cwd()
    S = Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(S/'04_st002251_reanalysis/scripts'))
    from publication_features import feature_class,published_metabolites_by_mode
    for f,sha in json.loads(Path('inputs.json').read_text()).items():
     assert hashlib.sha256((S/f).read_bytes()).hexdigest()==sha, f
    work=D/'work';work.mkdir(exist_ok=True)
    (D/'report').mkdir(exist_ok=True)
    orig=pd.read_csv('lookup.csv')[['published_name','mode','candidate_IDs','published_log2FC']]
    pub=published_metabolites_by_mode().rename(columns={'published_metabolite':'published_name'})
    orig=orig.merge(pub[['published_name','mode','found_in_sensitivity_analysis','published_cohort_independent','published_log2fc']],validate='one_to_one')
    assert len(orig)==50 and np.allclose(orig.published_log2FC,orig.published_log2fc)
    orig['feature_id']=orig.candidate_IDs
    for name,sel in [('Ornithine',1),('Galactose/gulose',0)]:
     ix=orig.published_name.eq(name)&orig['mode'].eq('Neg')
     orig.loc[ix,'feature_id']=orig.loc[ix,'candidate_IDs'].item().split(' / ')[sel]
    orig.drop(columns='published_log2fc').to_csv('table_ii.csv',index=False)
    ics=pd.read_csv("Table_E4_mapping.csv")
    assert set(orig.loc[orig.found_in_sensitivity_analysis=='Yes','published_name'])==set(orig.published_name)&set(ics.published_name)
    C=S/'02_case_studies/outputs'
    s=pd.read_csv(C/'summary/study_results.csv').set_index('case')
    previous=None
    for mode in ['Pos','Neg']:
     case='ST002251_'+mode
     base=S/'data/processed'/case
     out=C/'summary/cases'/case
     row=s.loc[case]
     assert row.is_logged and not row.is_scaled and row.value_scale=='log2' and row.log_base==2
     assert (row.correction,row.imputation,row.normalization)==('QC-SVR','LLS','PQN')
     m=pd.read_csv(base/'project_meta.csv',index_col='Sample Name')
     m=m[m.ThreeorMoreBursts.isin(['Yes','No'])].copy()
     assert m.Subject.is_unique
     groups=m.set_index('Subject')[['Study','ThreeorMoreBursts','ICShighdose']].sort_index()
     if previous is not None: pd.testing.assert_frame_equal(groups,previous)
     previous=groups
     m=m.sort_values('Subject')
     m['cohort']=m.Study.map({'Genetic R01':1,'SARP3':2,'SteroidR01':3,'Dietary SAA':4})
     assert m.cohort.notna().all() and len(m)==214
     meta=m[['cohort']].copy()
     meta['ep']=m.ThreeorMoreBursts.eq('Yes').astype(int)
     meta['ics']=m.ICShighdose.eq('Yes').astype(int)
     assert (meta.ep.sum(),meta.ics.sum(),(meta.ep*meta.ics).sum())==(41,91,36)
     meta.to_csv(work/f'{mode}_meta.csv',index=False)
     raw=pd.read_csv(base/'project_intensity.csv',index_col=0,float_precision='round_trip').dropna(how='all').loc[:,m.index]
     final=2**pd.read_csv(out/(case+'_normalized.csv'),index_col=0,float_precision='round_trip').loc[:,m.index]
     dec=pd.read_csv(C/case/'04_Quality_Filtered/Feature_Filtering_Decisions.csv').set_index('Feature_ID')
     assert raw.index.is_unique and final.index.is_unique and (raw>0).all().all() and (final>0).all().all()
     assert set(final.index)==set(dec.index[dec.final_decision=='retained'])
     t=pd.DataFrame({'feature_id':raw.index,'mode':mode,'QC':dec.loc[raw.index,'final_decision'].values})
     t['named']=t.feature_id.map(feature_class).eq('named_proxy').astype(int)
     t['key']=[mode+str(i) for i in range(len(t))]
     t['published']=t.feature_id.isin(orig.loc[orig['mode']==mode,'feature_id']).astype(int)
     assert t.published.sum()==(23 if mode=='Pos' else 27)
     print(mode,t.groupby(['named','QC']).size(),flush=True)
     t.to_csv(work/f'{mode}_features.csv',index=False)
     for lab,df in [('raw',raw),('final',final)]:
      mat=df.loc[raw.index[raw.index.isin(df.index)]].copy()
      mat.index=t.loc[t.feature_id.isin(df.index),'key'].values
      mat.to_csv(work/f'{mode}_{lab}.csv',header=False)


if __name__ == "__main__":
    main()
