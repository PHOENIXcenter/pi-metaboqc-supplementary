from pathlib import Path
import json
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle,Patch
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import LinearSegmentedColormap,to_rgba
from matplotlib.collections import LineCollection
from pimqc.plotting.plot_utils import confidence_ellipse
from pimqc.statistics.pca import PCAEngine
from plasma_panels_style import RULE, MARKER, GUIDE
from plasma_panels import TUTORIAL
BLUE, SOFT_BLUE, GRAY, SOFT_GRAY = '#1f77b4', '#a5c9e1', '#7f7f7f', '#cccccc'
INK, GRID = '#262626', '#e5e5e5'

def screening():
    report = json.loads((TUTORIAL/'Plasma_Diagnostics.json').read_text(encoding='utf-8'))
    decisions = pd.read_csv(TUTORIAL/'04_Quality_Filtered/Feature_Filtering_Decisions.csv')
    screen = pd.read_csv(TUTORIAL/'02_MV_Filtered/Filtering_Tracking_MV_Features.csv')
    linked = screen[['Feature_ID','quality_route','Reference_Basis','Group_Rescue_Flag','QC_Rescue_Flag']].merge(
        decisions[['Feature_ID','quality_route','final_decision','exclusion_reason']],
        on=['Feature_ID','quality_route'], how='outer', validate='1:1', indicator=True)
    assert linked['_merge'].eq('both').all()
    counts = pd.crosstab(decisions['quality_route'], decisions['final_decision'])
    rows = []
    for route in ['R-route','S-route']:
        row = counts.loc[route]
        rows.append([route, int(row.sum()), int(row.removed_blank_qc), int(row.removed_qc_rsd), int(row.retained)])
    assert rows == [['R-route',341,68,24,249],['S-route',5,2,2,1]], rows
    rows.append(['Total']+[sum(x[k] for x in rows) for k in range(1,5)])
    assert int(counts.loc['INVALID','removed_missingness'])==30
    assert linked.loc[linked.Feature_ID.eq('Feat-334'),['Reference_Basis','final_decision']].values.tolist()==[['Dual rescue','removed_qc_rsd']]
    assert linked.loc[linked.quality_route.eq('INVALID'),'exclusion_reason'].value_counts().to_dict()=={
        'Fail MV rules':29, 'QC and study samples both undetected in B1':1}
    with (TUTORIAL/'01_Raw_Data/Raw_Data_Intensity.csv').open(encoding='utf-8-sig',newline='') as f:
        rr=csv.reader(f)
        next(rr)
        roles=next(rr)
    assert roles[0]=='Sample Type'
    role_counts={role:roles[1:].count(role) for role in ['QC','Sample','Blank']}
    assert role_counts=={'QC':44,'Sample':398,'Blank':24},role_counts
    injections = pd.read_csv(TUTORIAL/'02_MV_Filtered/Filtering_Tracking_High-MV_Samples.csv')
    assert injections.Sample_Type.value_counts().to_dict()=={'Sample':398,'QC':44}
    assert injections.Status.eq('Retained').all()
    cfg=report['resolved_config']['FeatureFilter']
    assert cfg['blank_qc_ratio_tol']==0.2 and cfg['qc_rsd_tol']==0.3

    # The operating thresholds and denominators come from the saved run. Recompute
    # intensities at full precision so that rounding in the audit cannot flip a call.
    def read_matrix(name):
        return pd.read_csv(TUTORIAL / name, header=list(range(6)), index_col=0)

    raw = read_matrix('02_MV_Filtered/Filtered_Data_High-MV_Samples.csv')
    corrected = read_matrix('03_Corrected_Data/TIGER.csv')
    audit = screen.set_index('Feature_ID').join(
        decisions.set_index('Feature_ID')[['final_decision','exclusion_reason']],
        validate='one_to_one')
    assert set(audit.index) == set(raw.index)
    assert set(audit.index[audit.quality_route.ne('INVALID')]) == set(corrected.index)
    assert corrected.shape == (346,466) and raw.shape == (376,466)
    assert corrected.columns.equals(raw.columns)
    raw_qc = raw.xs('QC', axis=1, level='Sample Type')
    qc = corrected.xs('QC', axis=1, level='Sample Type')
    blanks = corrected.xs('Blank', axis=1, level='Sample Type')
    group_limit = 100*cfg['mv_group_tol']
    contrast_limit = 100*cfg['mnar_group_mv_tol']
    missing_limit = 100*cfg['mnar_qc_mv_tol']
    blank_limit = cfg['blank_qc_ratio_tol']
    rsd_limit = 100*cfg['qc_rsd_tol']
    p = cfg['mnar_intensity_pct']
    raw_median = raw_qc.median(axis=1)
    log_limit = np.log2(1 + raw_median.quantile(p))
    audit['log2_median_qc_plus_one'] = np.log2(1 + raw_median)
    np.testing.assert_allclose(audit.log2_median_qc_plus_one,audit.Log2_Intensity,atol=.000051)
    audit['mean_blank'] = blanks.mean(axis=1)
    audit['mean_qc'] = qc.mean(axis=1)
    audit['blank_qc_ratio'] = audit.mean_blank.fillna(0)/audit.mean_qc
    audit['qc_rsd_pct'] = (100*qc.std(axis=1,ddof=1)/qc.mean(axis=1)).where(
        audit.blank_qc_ratio.le(blank_limit))
    assert audit.blank_qc_ratio.gt(blank_limit).equals(audit.final_decision.eq('removed_blank_qc'))
    assert audit.qc_rsd_pct.gt(rsd_limit).equals(audit.final_decision.eq('removed_qc_rsd'))
    assert audit.qc_rsd_pct.le(rsd_limit).equals(audit.final_decision.eq('retained'))
    assert audit.loc[corrected.index,'mean_blank'].isna().sum() == 66
    assert audit.Group_Rescue_Flag.sum()==1 and audit.QC_Rescue_Flag.sum()==5
    after_group = audit.loc[~audit.Group_Rescue_Flag]
    plottable = after_group.dropna(subset=['log2_median_qc_plus_one'])
    after_rescue = after_group.loc[~after_group.QC_Rescue_Flag]
    assert (len(after_group),len(plottable),len(after_rescue))==(375,374,371)
    assert plottable.QC_Rescue_Flag.sum()==4
    assert audit.loc[audit.final_decision.eq('retained') & audit.quality_route.eq('S-route')].index.tolist()==['Feat-369']
    def points(ax,x,y,color,marker='o',size=13,order=3):
        ax.scatter(x,y,s=size,marker=marker,facecolor=color,edgecolor='black',
                   linewidth=MARKER,zorder=order)
    def symbol(label,color,marker='o'):
        return Line2D([],[],marker=marker,linestyle='none',markeredgewidth=MARKER,
                      markeredgecolor='black',markersize=(5 if marker=='X' else 4),
                      markerfacecolor=color,label=label)
    def patch(label,color):
        return Patch(facecolor=color,edgecolor='black',linewidth=RULE,label=label)
    def guide(ax,v,vertical=True,style='--'):
        line=ax.axvline if vertical else ax.axhline
        line(v,color='k',linestyle=style,lw=GUIDE,zorder=1.7)

    def count_scale(ax,high,ticks):
        ax.set_yscale('function',functions=(lambda z: np.sqrt(np.clip(z,0,None)),np.square))
        ax.set(ylim=(0,high),yticks=ticks,yticklabels=[str(i) for i in ticks],ylabel='Features')
        ax.grid(axis='y',lw=RULE,color=GRID)
    def histogram(ax,data,edges,colors):
        bottom=np.zeros(len(edges)-1,dtype=int)
        for series,color in zip(data,colors):
            counts,_=np.histogram(series,bins=edges)
            assert counts.sum()==len(series)
            keep=counts>0
            ax.bar(edges[:-1][keep],counts[keep],bottom=bottom[keep],width=np.diff(edges)[keep],
                   align='edge',facecolor=color,edgecolor='black',lw=RULE,zorder=2)
            bottom+=counts
        return bottom



    def render(second):
        fig=plt.figure(figsize=(7,2.6),dpi=155)
        def panel(i,title):
            col = i%3
            row = i//3
            x = [.070,.398,.726][col]
            y = .23
            ax=fig.add_axes([x,y,.263 if i==5 else .253,.62])
            fig.text(x-.057,y+.71,'ABCDEF'[i],weight='bold',size=10,va='center')
            fig.text(x-.030,y+.71,title,weight='bold',size=8.45,va='center')
            ax.set_axisbelow(True)
            ax.spines[['top','right']].set_visible(False)
            return ax
        if second:
            d=panel(3,'Blank/QC ratio check')
            e=panel(4,'QC-RSD check')
            f=panel(5,'Feature retention')
            sample=audit.loc[corrected.index]
            for route,shape in [('R-route','o'),('S-route','X')]:
                for failed,color in [(False,BLUE),(True,GRAY)]:
                    g=sample.loc[sample.quality_route.eq(route) & sample.blank_qc_ratio.gt(blank_limit).eq(failed)]
                    points(d,np.log2(1+g.mean_qc),np.log2(1+g.mean_blank.fillna(0)),color,shape,
                           33 if shape=='X' else 12,4 if shape=='X' else 3)
            x=np.linspace(6,27.5,200)
            d.plot(x,np.log2(1+(2**x-1)*blank_limit),color='k',lw=GUIDE,ls='--',zorder=3.5)
            d.set(xlim=(6,27.5),ylim=(-1.3,26),xticks=[8,12,16,20,24],yticks=[0,5,10,15,20,25],
                  xlabel='log₂(mean QC intensity + 1)',ylabel='log₂(mean Blank intensity + 1)')
            d.legend(handles=[patch('Passed (276)',BLUE),patch('Excluded (70)',GRAY)],loc='upper left')

            rsd=audit.qc_rsd_pct.dropna()
            bins=histogram(e,[rsd[rsd<=rsd_limit],rsd[rsd>rsd_limit]],np.arange(0,151,3),[BLUE,GRAY])
            assert bins.sum()==276
            count_scale(e,max(120,1.12*bins.max()),[0,5,20,50,100])
            guide(e,rsd_limit)
            e.set(xlim=(-1,150),xticks=[0,30,60,90,120,150],xlabel='QC-RSD (%)')
            e.legend(handles=[patch('Passed (250)',BLUE),patch('Excluded (26)',GRAY)],loc='upper right')

            raw_counts=[rows[0][1],rows[1][1],len(audit)-rows[-1][1]]
            stacks=np.array([raw_counts,[*raw_counts[:2],0],
                             [r[1]-r[2] for r in rows[:2]]+[0],
                             [r[4] for r in rows[:2]]+[0]])
            assert stacks.tolist()==[[341,5,30],[341,5,0],[273,3,0],[249,1,0]]
            total=np.zeros(4,dtype=int)
            for heights,color in zip(stacks.T,[BLUE,SOFT_BLUE,GRAY]):
                ids=np.flatnonzero(heights)
                f.bar(ids,heights[ids],bottom=total[ids],width=.62,color=color,
                      edgecolor='black',lw=RULE,zorder=2)
                total+=heights
            for k,n in enumerate(total):
                f.text(k,n+7,str(n),ha='center',va='bottom',size=7.4)
            f.set(xlim=(-.485,3.485),ylim=(0,500),yticks=[0,100,200,300,400],ylabel='Features',
                  xticks=np.arange(4),xticklabels=['Raw\ndata','Missing-\nvalue\nfiltering','Blank/QC\nratio\ncheck','QC-RSD\ncheck'])
            f.tick_params(axis='x',length=0,pad=4,labelsize=7.0)
            f.grid(axis='y',lw=RULE,color=GRID)
            f.legend(handles=[patch('R-route',BLUE),patch('S-route',SOFT_BLUE),patch('Excluded',GRAY)],
                     loc='upper center',bbox_to_anchor=(.50,1.04),ncol=3,handlelength=.82,columnspacing=.56)
        else:
            a=panel(0,'Group-based S-route rescue')
            b=panel(1,'QC-based S-route rescue')
            c=panel(2,'R-route eligibility')
            a.add_patch(Rectangle((contrast_limit,0),100-contrast_limit,group_limit,
                                  edgecolor='none',facecolor='#e7f1f8',zorder=0))
            a.plot([0,100],[0,100],lw=.55,color='#aaaaaa',linestyle='-.',zorder=1)
            guide(a,contrast_limit)
            guide(a,group_limit,False,':')
            for rescued,g in audit.groupby('Group_Rescue_Flag',sort=True):
                points(a,g.Max_Group_MV_Pct,g.Min_Group_MV_Pct,
                       BLUE if rescued else GRAY,'X' if rescued else 'o',34 if rescued else 12)
            a.set(xlim=(-5,105),ylim=(-5,105),xticks=[0,20,40,60,80,100],yticks=[0,25,50,75,100],
                  xlabel='Maximum group missingness (%)',ylabel='Minimum group missingness (%)')
            a.legend(handles=[symbol('S-route (1)',BLUE,'X'),symbol('Other features',GRAY)],loc='upper left')

            b.add_patch(Rectangle((6,missing_limit),log_limit-6,100-missing_limit,
                                  edgecolor='none',facecolor='#e7f1f8',zorder=0))
            guide(b,log_limit)
            guide(b,missing_limit,False,':')
            for rescued,g in plottable.groupby('QC_Rescue_Flag',sort=True):
                points(b,g.log2_median_qc_plus_one,g.QC_MV_Pct,
                       BLUE if rescued else GRAY,'X' if rescued else 'o',32 if rescued else 12)
            b.set(xlim=(6,27.5),ylim=(-5,105),xticks=[8,12,16,20,24],yticks=[0,20,40,60,80,100],
                  xlabel='log₂(median QC intensity + 1)',ylabel='QC missingness (%)')
            b.legend(handles=[symbol('S-route (4)',BLUE,'X'),symbol('Other features',GRAY)],loc='upper right')
            b.text(log_limit+.42,98,f'P{100*p:.0f}',fontsize=7,va='top',ha='left')

            # Square-root scales retain the zero baseline and resolve small histogram bins.
            bins=histogram(c,[after_rescue.loc[after_rescue.quality_route.eq(k),'Min_Group_MV_Pct']
                              for k in ('R-route','INVALID')],np.arange(0,105,5),[BLUE,GRAY])
            assert bins.sum()==371 and bins.max()==318
            count_scale(c,365,[0,10,50,100,200,300])
            guide(c,group_limit)
            c.set(xlim=(-1,101),xticks=[0,25,50,75,100],xlabel='Minimum group missingness (%)')
            c.legend(handles=[patch('R-route (341)',BLUE),patch('Excluded (30)',GRAY)],loc='upper right')


        return fig
    return render, pd.DataFrame(rows,columns=['Route','Entered','Blank/QC exclusions','QC-RSD exclusions','Retained']),audit

def quality():
    paths=['Plasma_Diagnostics.json','01_Raw_Data/Raw_Data_Intensity.csv',
           '03_Corrected_Data/TIGER.csv',
           '06_Normalized_Data/Normalized_Data_PQN_Log2.csv','04_Quality_Filtered/Feature_Filtering_Decisions.csv']
    report=json.loads((TUTORIAL/paths[0]).read_text(encoding='utf-8'))
    config=report['resolved_config']
    assert config['QualityAssessor']['corr_method']=='Spearman'
    assert config['QualityAssessor']['scaling_method']=='Auto-scaling'
    stages=['Raw data','Missing-value filtering','Signal correction','Quality filtering','Imputation','Normalization']
    keys=['raw_dataset','high_mv_feature_filtering','global_correction','low_quality_feature_filtering',
          'missing_value_imputation','normalization']
    qa=[report['qa_metrics'][k] for k in keys]
    bins=['0-10%','10-20%','20-30%','>30%']
    labels=['<10%','10 to <20%','20 to <30%','≥30%']
    rows=[]
    for stage,item in zip(stages,qa,strict=True):
        row={'Stage':stage}
        for role,prefix in [('qc','QC'),('actual','Sample')]:
            counts=[item['rsd_distribution'][role][k] for k in bins]
            n=sum(counts)
            assert item['rsd_evaluation'][role]['valid_feature_count']==n
            row[prefix+' n']=n
            row.update({prefix+'-RSD '+lab:num for lab,num in zip(labels,counts)})
        corr=item['correlation']['sample_level']
        row['Within-batch QC Spearman rho']=corr['inner_batch_median']
        row['Across-batch QC Spearman rho']=corr['cross_batch_median']
        rows.append(row)
    stage_data=pd.DataFrame(rows)
    assert stage_data['QC n'].tolist()==[375,346,346,250,250,250]
    assert stage_data['Sample n'].tolist()==[376,346,346,250,250,250]
    assert stage_data['QC-RSD <10%'].tolist()==[0,0,239,198,198,198]
    assert qa[-1]['rsd_evaluation']['qc']['evaluation_scale']=='inverse log2 intensity'
    # B–E compare the two endpoints. Keep the intervening full fit for Table S1.
    fixed_stages=[stages[0],stages[2],stages[-1]]
    raw,corrected,final=[pd.read_csv(TUTORIAL/p,index_col=0,header=list(range(6))) for p in paths[1:4]]
    dec=pd.read_csv(TUTORIAL/paths[4])
    assert final.shape==(250,442)
    assert raw.shape[0]==376
    assert len(raw.columns[raw.columns.get_level_values('Sample Type').isin(['Sample','QC'])])==442
    assert set(final.index)==set(dec.loc[dec.final_decision.eq('retained'),'Feature_ID'])
    for mat in [raw,corrected,final]:
        assert mat.index.is_unique and mat.columns.is_unique
        nonblank=mat.columns[mat.columns.get_level_values('Sample Type').isin(['Sample','QC'])]
        assert set(final.columns)==set(nonblank) and set(final.index)<=set(mat.index)
    frames=[m.loc[final.index,final.columns].copy() for m in [raw,corrected,final]]
    frames[-1].attrs.update(is_logged=True,norm_method='PQN',value_scale='log2')
    isqc=final.columns.get_level_values('Sample Type')=='QC'
    rawqc=frames[0].loc[:,isqc]
    observed=rawqc.gt(0)&np.isfinite(rawqc)
    assert observed.to_numpy().sum()==10940
    # Figure endpoints use each endpoint's native feature set. The matched 250-feature
    # matrices remain below for Table S1 and the feature-retention sensitivity analysis.
    pca_frames=[raw.loc[:,final.columns].copy(),frames[-1].copy()]
    pca_stages=[stages[0],stages[-1]]
    pca_rows, variances, diagnostics=[],[],[]
    for name,frame in zip(pca_stages,pca_frames,strict=True):
        x,meta=PCAEngine.extract_features(frame,'Sample Type','Sample Name','Sample','QC',
                                 config['QualityAssessor']['scaling_method'])
        expected_features=376 if name==stages[0] else 250
        assert x.shape==(442,expected_features) and np.isfinite(x.to_numpy()).all()
        engine=PCAEngine(n_components=2,global_seed=123)
        fit=engine.run_pca_workflow(x)
        meta=meta[['Sample Name','Inject Order','Sample Type','Batch']].copy()
        meta[['PC1','PC2']]=fit['scores']
        meta['Stage']=name
        types=meta['Sample Type'].to_numpy()
        batches=meta['Batch'].to_numpy()
        assert list(np.unique(types,return_counts=True)[1])==[44,398]
        disp=engine.calc_relative_dispersion(fit['scores'],types,'QC','Sample')
        sil=engine.calc_qc_batch_silhouette(fit['scores'],types,batches,'QC')
        if name==stages[-1]:
            np.testing.assert_allclose([disp,sil],[qa[-1]['pca'][k] for k in ('relative_dispersion','batch_silhouette')],atol=1e-9)
            np.testing.assert_allclose(fit['variance'],[qa[-1]['pca'][k] for k in ('pc1_variance','pc2_variance')],rtol=1e-7)
        diagnostics.append({'Relative dispersion':disp,'QC batch silhouette':sil})
        pca_rows.append(meta)
        variances.append(fit['variance'])

    # Fixed-list analyses use the same 250 final features at all three stages.
    corr_rows, fixed=[],[]
    for name,frame in zip(fixed_stages,frames,strict=True):
        x,meta=PCAEngine.extract_features(frame,'Sample Type','Sample Name','Sample','QC',
                                 config['QualityAssessor']['scaling_method'])
        assert x.shape==(442,250) and np.isfinite(x.to_numpy()).all()
        engine=PCAEngine(n_components=2,global_seed=123)
        fit=engine.run_pca_workflow(x)
        types=meta['Sample Type'].to_numpy()
        batches=meta['Batch'].to_numpy()
        disp=engine.calc_relative_dispersion(fit['scores'],types,'QC','Sample')
        sil=engine.calc_qc_batch_silhouette(fit['scores'],types,batches,'QC')
        # This mask excludes imputed QC entries from measured-value correlation and RSD summaries.
        q=frame.loc[:,isqc].where(observed)
        assert np.array_equal(q.notna(),observed)
        assert q.columns.get_level_values('Inject Order').astype(int).is_monotonic_increasing
        names=q.columns.get_level_values('Sample Name')
        batch=q.columns.get_level_values('Batch').to_numpy()
        assert list(batch)==['B1']*14+['B2']*14+['B3']*16
        matrix=q.corr(method='spearman').to_numpy()
        seen=q.notna().astype(int).to_numpy()
        paired=seen.T@seen
        i,j=np.triu_indices(len(q.columns),k=1)
        pairs=pd.DataFrame({'Stage':name,'QC 1':names[i],'QC 2':names[j],'Batch 1':batch[i],
                            'Batch 2':batch[j],'Shared features':paired[i,j],'Spearman rho':matrix[i,j]})
        same=batch[i]==batch[j]
        lin=np.exp2(q) if name==stages[-1] else q
        rsd=100*lin.std(axis=1,ddof=1)/lin.mean(axis=1)
        assert rsd.notna().sum()==250
        fixed.append({'Stage':name,'Features':len(frame),'Study gaps':int(frame.loc[:,~isqc].isna().sum().sum()),
             'QC gaps':int(frame.loc[:,isqc].isna().sum().sum()),'Pooled QC-RSD (%)':rsd.median(),
             'QC-RSD <10%':int((rsd<10).sum()),'Within-batch QC rho':np.median(matrix[i[same],j[same]]),
             'Across-batch QC rho':np.median(matrix[i[~same],j[~same]]),
             'Relative dispersion':disp,'QC batch silhouette':sil})
        corr_rows.append(pairs)

    fixed=pd.DataFrame(fixed)
    assert fixed['QC-RSD <10%'].tolist()==[0,198,198]
    assert fixed['QC gaps'].tolist()==[60,60,0] and fixed['Study gaps'].tolist()==[2262,2262,0]
    np.testing.assert_allclose(fixed['Across-batch QC rho'],[.97504936,.99791283,.99791283],atol=1e-7)
    paired=pd.concat(corr_rows,ignore_index=True)
    assert len(paired)==3*946 and paired['Spearman rho'].between(.80,1).all()
    assert paired['Shared features'].min()==240 and paired['Shared features'].max()==250
    for table in corr_rows[1:]:
        pd.testing.assert_frame_equal(corr_rows[0].iloc[:,1:6],table.iloc[:,1:6])
    np.testing.assert_allclose(corr_rows[1]['Spearman rho'],corr_rows[2]['Spearman rho'],atol=1e-12)
    # A single median across distinct injection pairs gives an order-invariant
    # summary of two batches. The dashboard's successive row and column medians
    # need not be invariant to the order of the two batches.
    matched_summary=(paired.groupby(['Stage','Batch 1','Batch 2'],sort=False)['Spearman rho']
             .agg(['size','median']).rename(columns={'size':'QC pairs','median':'Median Spearman rho'})
             .reset_index())
    for stage in fixed_stages:
        by_batch=matched_summary.loc[matched_summary.Stage.eq(stage)]
        assert len(by_batch)==6 and by_batch['QC pairs'].sum()==946
        assert by_batch.loc[by_batch['Batch 1']!=by_batch['Batch 2'],'QC pairs'].sum()==644

    # The endpoint heatmaps use all source features for raw data and the 250 delivered
    # features for the final matrix. Correlations exclude originally missing QC values.
    endpoint_pairs=[]
    for name,frame in zip(pca_stages,pca_frames,strict=True):
        qc_frame=frame.loc[:,isqc]
        measured=raw.loc[frame.index,final.columns[isqc]].gt(0) & np.isfinite(raw.loc[frame.index,final.columns[isqc]])
        q=qc_frame.where(measured)
        counts=q.notna().astype(int).to_numpy()
        matrix=q.corr(method='spearman').to_numpy()
        pair_n=counts.T@counts
        names=q.columns.get_level_values('Sample Name')
        batch=q.columns.get_level_values('Batch').to_numpy()
        i,j=np.triu_indices(len(q.columns),k=1)
        endpoint_pairs.append(pd.DataFrame({'Stage':name,'QC 1':names[i],'QC 2':names[j],
            'Batch 1':batch[i],'Batch 2':batch[j],'Shared features':pair_n[i,j],
            'Spearman rho':matrix[i,j]}))
    endpoint_pair_table=pd.concat(endpoint_pairs,ignore_index=True)
    assert endpoint_pair_table['Spearman rho'].notna().all()
    endpoint_summary=(endpoint_pair_table.groupby(['Stage','Batch 1','Batch 2'],sort=False)
        .agg(**{'QC pairs':('Spearman rho','size'),'Median Spearman rho':('Spearman rho','median'),
                'Min shared features':('Shared features','min'),'Median shared features':('Shared features','median'),
                'Max shared features':('Shared features','max')}).reset_index())
    for stage in pca_stages:
        by_batch=endpoint_summary.loc[endpoint_summary.Stage.eq(stage)]
        assert len(by_batch)==6 and by_batch['QC pairs'].sum()==946
    def render(part):
        height={'A':2.35,'BC':3.0,'DE':2.48}[part]
        fig=plt.figure(figsize=(7,height),dpi=155)
        batches=['B1','B2','B3']
        def head(letter,title,x,y):
            fig.text(x,y,letter,ha='left',va='baseline',size=10,weight='bold')
            fig.text(x+.029,y,title,ha='left',va='baseline',size=8.8,weight='bold')
        if part=="A":
            head('A','Feature RSD across six stages',.020,.92)
            palette=[BLUE,SOFT_BLUE,SOFT_GRAY,GRAY]
            fig.legend(handles=[Patch(facecolor=c,label=l,edgecolor='black',linewidth=.5) for c,l in zip(palette,labels)],
                       ncol=4,loc='center',bbox_to_anchor=(.738,.93),handlelength=1.25,
                       handletextpad=.42,columnspacing=1.16,borderpad=.45)
            for j,(role,tag,x0) in enumerate([('QC','QC-RSD',.182),('Sample','Sample-RSD',.608)]):
                ax=fig.add_axes([x0,.22,.32,.51])
                ax.set_axisbelow(True)
                ax.spines[['top','right','left']].set_visible(False)
                ax.tick_params(axis='y',length=0,pad=5)
                ax.set_title(tag,size=8.2,pad=5)
                y=np.arange(6)
                denom=stage_data[role+' n'].to_numpy()
                shares=100*stage_data[[role+'-RSD '+k for k in labels]].to_numpy()/denom[:,None]
                offset=np.zeros(6)
                for k,color in enumerate(palette):
                    use=shares[:,k]>0
                    ax.barh(y[use],shares[use,k],left=offset[use],height=.68,color=color,
                            edgecolor='black',linewidth=.5,clip_on=False)
                    offset+=shares[:,k]
                for row,n in enumerate(denom):
                    ax.text(102,row,str(n),ha='left',va='center',size=7.5)
                ax.text(102,1.034,'n',ha='left',va='bottom',style='italic',size=7.5,transform=ax.get_xaxis_transform())
                ax.set(yticks=y,yticklabels=stages if j==0 else ['']*6,xticks=[0,25,50,75,100],xlim=(0,100),
                       ylim=(5.5,-.5),xlabel='Evaluable features (%)')
                ax.spines['bottom'].set_position(('outward',2))
        elif part=="BC":
            head('B','PCA of raw input (376 features)',.020,.94)
            head('C','PCA of final output (250 features)',.517,.94)
            markers=['o','s','^']
            batches=['B1','B2','B3']
            for j,(meta,var,diag) in enumerate(zip(pca_rows,variances,diagnostics,strict=True)):
                ax=fig.add_axes([.093+.495*j,.22,.372,.63])
                ax.set_axisbelow(True)
                for role,color,alpha,size in [('Sample',GRAY,.72,11),('QC',BLUE,1,18)]:
                    whole=meta.loc[meta['Sample Type']==role]
                    confidence_ellipse(whole.PC1.to_numpy(),whole.PC2.to_numpy(),ax,n_std=3.,
                                       facecolor=to_rgba(color,.12),edgecolor=color,linewidth=.5,zorder=1)
                    for batch,marker in zip(batches,markers):
                        sub=whole.loc[whole.Batch==batch]
                        ax.scatter(sub.PC1,sub.PC2,s=size,marker=marker,facecolor=to_rgba(color,alpha),
                                   edgecolors='black',linewidths=.30,zorder=3 if role=='QC' else 2)
                bounds=[]
                for col in ('PC1','PC2'):
                    values=meta[col].to_numpy(dtype=float)
                    role_bounds=[]
                    for role in ('Sample','QC'):
                        z=meta.loc[meta['Sample Type'].eq(role),col].to_numpy(dtype=float)
                        role_bounds.extend([np.mean(z)-3*np.std(z,ddof=1),np.mean(z)+3*np.std(z,ddof=1)])
                    lo=min(float(values.min()),float(min(role_bounds)))
                    hi=max(float(values.max()),float(max(role_bounds)))
                    pad=max((hi-lo)*.08,1.0)
                    bounds.append((lo-pad,hi+pad))
                ax.set(xlim=bounds[0],ylim=bounds[1],
                       xlabel=f'PC1 ({var[0]*100:.1f}%)',ylabel=f'PC2 ({var[1]*100:.1f}%)')
                ax.xaxis.set_major_locator(MaxNLocator(5))
                ax.yaxis.set_major_locator(MaxNLocator(5))
                ax.spines[['top','right']].set_visible(False)
                ax.text(.035,.99,'\n'.join(f'{key} = {value:.4f}'.replace('-', '−') for key,value in diag.items()),
                        transform=ax.transAxes,ha='left',va='top',fontsize=7.5,linespacing=1.24)
            handles=[Line2D([],[],ls='none',marker='o',mfc=c,mec='black',markersize=4.5,label=l)
                     for c,l in [(BLUE,'Pooled QC'),(GRAY,'Study sample')]]
            handles.extend([Line2D([],[],ls='none',marker=m,mfc='white',mec='black',markersize=4.1,label=b)
                            for m,b in zip(markers,batches)])
            fig.legend(handles=handles,loc='center',bbox_to_anchor=(.500,.07),ncol=5,columnspacing=1.4,
                       handlelength=1.2,handletextpad=.5,borderpad=.48)
        else:
            head('D','QC correlations in raw input (376 features)',.020,.90)
            head('E','QC correlations in final output (250 features)',.517,.90)
            cmap=LinearSegmentedColormap.from_list('dashboard_blues',['#d2e4f0',BLUE])
            h=.64
            for j,stage in enumerate(fixed_stages[::2]):
                by_batch=endpoint_summary.loc[endpoint_summary.Stage.eq(stage)].set_index(['Batch 1','Batch 2'])
                matrix=np.full((3,3),np.nan)
                segments=set()
                ax=fig.add_axes([.139+.471*j,.14,h*height/7,h])
                for row,col in zip(*np.tril_indices(3)):
                    record=by_batch.loc[(batches[col],batches[row])]
                    value=record['Median Spearman rho']
                    matrix[row,col]=value
                    ax.text(col+.5,row+.5,f'{value:.3f}',size=7.6,
                            ha='center',va='center',color='black')
                    for k in (0,1):
                        segments.add(((col+k,row),(col+k,row+1)))
                        segments.add(((col,row+k),(col+1,row+k)))
                mesh=ax.pcolormesh(np.arange(4),np.arange(4),np.ma.masked_invalid(matrix),cmap=cmap,
                                   vmin=.90,vmax=1.,shading='flat',edgecolors='none',
                                   linewidth=0,antialiased=False,snap=True)
                ax.add_collection(LineCollection(sorted(segments),colors='k',linewidths=.5,clip_on=False))
                ax.set(xticks=[.5,1.5,2.5],yticks=[.5,1.5,2.5],xticklabels=batches,yticklabels=batches,xlim=(0,3),ylim=(3,0))
                ax.tick_params(length=0,pad=4)
                ax.spines[:].set_visible(False)
            cb_ax=fig.add_axes([.884,.14,.015,h])
            cb=fig.colorbar(mesh,cax=cb_ax,orientation='vertical',ticks=[.90,.925,.95,.975,1.00],format='%.3f')
            cb.solids.set_rasterized(False)
            cb.solids.set_edgecolors('face')
            cb_ax.set_ylabel('Median Spearman ρ',size=8,labelpad=4)
            cb.outline.set_linewidth(.5)

        return fig
    return render,fixed,stage_data
