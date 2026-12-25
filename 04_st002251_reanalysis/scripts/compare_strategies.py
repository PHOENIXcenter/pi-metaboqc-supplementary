"""ST002251. Four processing strategies and the observed treatment sequence.

Use only the archived analytical matrices. All feature sets, sample IDs and
reference peak assignments are determined without the new test results.
No subject-level data are written to the output folder.
"""
from pathlib import Path
import os, json, hashlib
import numpy as np
import pandas as pd
import scipy
from scipy.stats import mannwhitneyu, false_discovery_control, spearmanr
from pimqc.processing.normalization.analysis import DataNormalizer



def main():
    ROOT = Path.cwd()
    S = Path(__file__).resolve().parents[2]
    C = S / '02_case_studies/outputs'
    R = ROOT / 'report'
    A = pd.read_csv(R / 'All_statistics.csv', float_precision='round_trip', low_memory=False)
    N = pd.read_csv(R / 'main_names.csv', float_precision='round_trip').set_index('name')
    keycols = ['key','mode','feature_id','label','Table_II']
    arms = ['Deposited','Filtering only','Filtering + PQN','Full']
    all_steps, all_features, all_tests, all_metrics, evidence = [], [], [], [], []
    subjects, paired, per_batch, matched_pqn = {}, {}, [], []
    input_hashes = json.loads((ROOT/'inputs.json').read_text())
    for path, digest in input_hashes.items():
        assert hashlib.sha256((S/path).read_bytes()).hexdigest() == digest, path
    new_hashes = {}
    def save(df, name):
        df.to_csv(R / (name+'.csv'), encoding='utf-8-sig', index=False)
    def matrix(path, intermediate=False):
        skip = [0,1,2,3] + list(range(5,25)) if intermediate else None
        new_hashes[path.relative_to(S).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        df = pd.read_csv(path, index_col=0, skiprows=skip, float_precision='round_trip')
        if path.name=='project_intensity.csv':
            df=df.dropna(how='all')
        assert df.index.is_unique and df.columns.is_unique
        return df
    def variation(frame):
        return frame.std(axis=1, ddof=1)/frame.mean(axis=1)
    def gates(df, blank, qc):
        ratio = df[blank].mean(axis=1) / df[qc].mean(axis=1)
        rsd = variation(df[qc])
        assert np.isfinite(ratio).all() and np.isfinite(rsd).all()
        action = np.select([ratio > .2,rsd > .3],['removed_blank_qc','removed_qc_rsd'],'retained')
        return pd.DataFrame(dict(ratio=ratio,rsd=rsd,decision=action))
    def stats(df, m):
        Y = df.loc[:,m.index].to_numpy()
        ep = m.ThreeorMoreBursts.eq('Yes').to_numpy()
        a,b = Y[:,ep],Y[:,~ep]
        p = mannwhitneyu(a,b,axis=1,method='asymptotic',use_continuity=True,
                         alternative='two-sided',nan_policy='omit').pvalue
        q = false_discovery_control(p,method='bh')
        return pd.DataFrame(dict(fc=np.log2(np.nanmean(a,axis=1)/np.nanmean(b,axis=1)),
                            p=p,q=q,hit=(p<.05)&(q<.10)), index=df.index)
    def batch_r2(df,m):
        # Partial R2 for adding categorical batch to the reduced model, by feature.
        mat = np.log2(df.loc[:,m.index].to_numpy()).T
        assert np.isfinite(mat).all()
        D = np.column_stack([np.ones(len(m)), m.ThreeorMoreBursts.eq('Yes'),
                             pd.get_dummies(m.Study,drop_first=True,dtype=float)])
        E = np.column_stack([D,pd.get_dummies(m.Batch,drop_first=True,dtype=float)])
        def rss(X):
            assert np.linalg.matrix_rank(X) == X.shape[1]
            q = np.linalg.qr(X,mode='reduced')[0]
            return np.sum((mat-q@(q.T@mat))**2,axis=0)
        return pd.Series(1-rss(E)/rss(D), index=df.index)
    def pqn(df,qc):
        assert np.isfinite(df.to_numpy()).all() and (df>0).all().all()
        audit = {}
        result = DataNormalizer.calc_pqn_normalization(df, qc_cols=qc, audit=audit)
        assert audit['reference_pool_size']==36 and audit['reference_source']=='pooled_qc'
        ref = df[qc].median(axis=1)
        quotient = df.div(ref,axis=0).median(axis=0)
        np.testing.assert_allclose(result,df.div(quotient,axis=1),rtol=1e-13)
        return result
    for mode in ['Pos','Neg']:
        case = 'ST002251_'+mode
        base, out = S/'data/processed'/case, C/case
        meta = pd.read_csv(base/'project_meta.csv',index_col='Sample Name')
        typ = meta['Sample Type']
        m = meta[typ.eq('Sample')].sort_values('Subject')
        qc,blank = meta.index[typ.eq('QC')],meta.index[typ.eq('Blank')]
        cols = meta.index[~typ.eq('Blank')]
        assert (len(m),len(qc),len(blank),m.ThreeorMoreBursts.eq('Yes').sum())==(214,36,11,41)
        assert m.Subject.is_unique and m.Study.nunique()==4 and m.Batch.nunique()==11
        subjects[mode]=m.set_index('Subject')[['Study','ThreeorMoreBursts','ICShighdose']]
        raw = matrix(base/'project_intensity.csv')
        corr = matrix(out/'03_Corrected_Data/Inter-batch_QC-SVR.csv',True)
        imp = matrix(out/'05_Imputation/Imputed_Data_LLS.csv',True)
        logged = matrix(C/'summary/cases'/case/(case+'_normalized.csv'))
        final = 2**logged
        assert set(raw.index)==set(corr.index) and set(imp.index)==set(final.index)
        assert set(final.columns)==set(cols) and all(set(z.columns)==set(meta.index) for z in (raw,corr,imp))
        np.testing.assert_array_equal(raw[blank].values,corr.loc[raw.index,blank].values)
        verify = np.log2(pqn(imp[cols],qc)).loc[logged.index,logged.columns] - logged
        maxerr = abs(verify).max().max()
        assert maxerr < 1e-11
        ref = A[A['mode'].eq(mode)].set_index('feature_id',drop=False).loc[raw.index]
        f = ref[keycols + ['named']].copy()
        f = f.join(gates(raw,blank,qc).add_prefix('raw_')).join(gates(corr,blank,qc).add_prefix('full_'))
        assert (f.full_decision==ref.QC).all()
        full_ok = f.full_decision.eq('retained')
        direct_ok = f.raw_decision.eq('retained')
        assert set(f.index[full_ok])==set(final.index)
        common = f.index[direct_ok & full_ok]
        named = f.named.eq(1)
        batch_ratios = {}
        for batch,g in meta.groupby('Batch',sort=True):
            bl = g.index[g['Sample Type'].eq('Blank')]
            cq = g.index[g['Sample Type'].eq('QC')]
            assert len(bl)==1
            batch_ratios[batch]=raw[bl].mean(axis=1)/raw[cq].mean(axis=1)
        ratios = pd.DataFrame(batch_ratios)
        f['batches_high'] = (ratios>.20).sum(axis=1)
        f['input_p'] = ref.raw_main_p
        f['input_q'] = ref.raw_main_q_named_input
        f['input_hit'] = (f.input_p<.05)&(f.input_q<.10)&named
        f['final_rsd'] = variation(final[qc])
        f['input_fc'] = ref.raw_main_log2FC
        for label in ['named_input','named_input_cat']:
            f[label+'_max_vip']=ref[[f'raw_{label}_vip{i}' for i in (1,2,3)]].max(axis=1)
        per_batch.append(f.loc[named,keycols].join(ratios))
        all_features.append(f)
        # Fixed support for the observed sequence. LLS may change the BH adjustment
        # even on completely observed features by changing other features' P values.
        z = f.loc[named&full_ok,keycols].copy()
        missing = corr.loc[z.index,m.index].isna()
        assert not missing.loc[z.Table_II].any().any()
        np.testing.assert_allclose(corr.loc[z.index,m.index].mask(missing,0),
                                   imp.loc[z.index,m.index].mask(missing,0),rtol=1e-12)
        for label,df in zip(('raw','corr','imp','final'),(raw,corr,imp,final)):
            tt = stats(df.loc[z.index],m)
            z = z.join(tt.add_prefix(label+'_'))
            if label in ('raw','final'):
                for key,suffix in [('p','p'),('q','q_named'),('fc','log2FC')]:
                    np.testing.assert_allclose(tt[key],ref.loc[z.index,label+'_main_'+suffix],atol=1e-13,rtol=1e-12)
            if label in ('raw','final'):
                paired[mode,label] = df.loc[z.index[z.Table_II],m.index].rename(index=z.label.to_dict())
        z['transition'] = np.select([z.raw_hit & z.final_hit,z.raw_hit,z.final_hit],
                                  ['Both','Deposited only','Full only'],'Neither')
        z['missing_after_svr'] = missing.sum(axis=1)
        all_steps.append(z)
        # Four complete workflows, each fitted with its own retained spectrum.
        direct = raw.loc[direct_ok,cols]
        strategies = [raw[cols],direct,pqn(direct,qc),final[cols]]
        for arm,df in zip(arms,strategies):
            r2 = batch_r2(df,m)
            rsd = variation(df[qc])
            for scope,support in [('Own',df.index),('Common',common)]:
                idx = support[support.isin(f.index[named])]
                res = f.loc[idx,keycols].join(stats(df.loc[idx],m))
                res['qc_rsd'] = rsd.loc[idx]
                res['batch_r2'] = r2.loc[idx]
                res['arm'],res['scope']=arm,scope
                if arm in ('Deposited','Full') and scope=='Own':
                    q_col = 'raw_main_q_named_input' if arm=='Deposited' else 'final_main_q_named'
                    np.testing.assert_allclose(res.q,ref.loc[idx,q_col],atol=1e-13)
                all_tests.append(res)
                all_metrics.append(dict(scope=scope,arm=arm,mode=mode,features=len(support),named=len(idx),
                     named_hits=res.hit.sum(),pub_peaks=res.Table_II.sum(),pub_hits=(res.Table_II&res.hit).sum(),
                     qc_rsd=rsd.loc[support].median(),batch_r2=r2.loc[support].median(),
                     named_qc_rsd=rsd.loc[idx].median(),named_batch_r2=r2.loc[idx].median()))
        # Secondary sensitivity: recompute both PQN factors using exactly the
        # same set of common peaks, not the independently retained spectra.
        for arm,mat in [('Filtering + PQN',raw),('Full',imp)]:
            alt = pqn(mat.loc[common,cols],qc)
            ids = common[common.isin(f.index[named])]
            tt = stats(alt.loc[ids],m)
            matched_pqn.append(dict(arm=arm,mode=mode,features=len(common),named=len(ids),
                 named_hits=tt.hit.sum(),pub_hits=tt.hit[f.loc[ids,'Table_II']].sum(),
                 qc_rsd=variation(alt[qc]).median(),batch_r2=batch_r2(alt,m).median()))
        evidence.append(dict(mode=mode,log2_max_abs_error=maxerr,verified_cells=logged.size,
                             named_with_gaps=missing.any(axis=1).sum(),study_gaps=missing.sum().sum(),
                             table_ii_gaps=missing.loc[z.Table_II].sum().sum(),
                             excluded_blank= (f.full_decision=='removed_blank_qc').sum(),
                             excluded_rsd=(f.full_decision=='removed_qc_rsd').sum()))
    pd.testing.assert_frame_equal(subjects['Pos'],subjects['Neg'])
    g = pd.concat(all_features,ignore_index=True)
    df = g[g.named.eq(1)].copy()
    z = pd.concat(all_steps,ignore_index=True)
    assert len(z)==505 and len(df)==533 and z.Table_II.sum()==50
    assert list(z[z.Table_II][['raw_hit','corr_hit','imp_hit','final_hit']].sum())==[50,34,33,45]
    assert list(z[['raw_hit','corr_hit','imp_hit','final_hit']].sum())==[109,81,78,113]
    assert (z.raw_hit & z.final_hit).sum()==97
    assert df.loc[df.Table_II,'input_hit'].sum()==49
    assert len(df[df.input_hit & df.full_ratio.gt(.2)])==3
    summary = pd.DataFrame(all_metrics)
    tests = pd.concat(all_tests,ignore_index=True)
    summaries, differences = [],[]
    for scope,ss in tests.groupby('scope',sort=False):
        dep=ss[ss.arm.eq('Deposited')].set_index('key')
        for arm,u in ss.groupby('arm',sort=False):
            pub = u[u.Table_II].groupby('label').agg(fc=('fc','mean'),hit=('hit','any'))
            baseline = N.loc[pub.index,'pub_fc']
            pub['pub_fc']=baseline
            assert (N.loc[pub.index,'modes'].str.contains('/').sum()==10)
            summaries.append(dict(scope=scope,arm=arm,
                features=summary.loc[summary.arm.eq(arm)&summary.scope.eq(scope),'features'].sum(),
                named=len(u),named_hits=u.hit.sum(),pub_peaks=u.Table_II.sum(),
                pub_hits=(u.Table_II&u.hit).sum(),pub_names=len(pub),name_hits=pub.hit.sum(),
                same_direction=np.sign(baseline).eq(np.sign(pub.fc)).sum(),
                rho=spearmanr(baseline,pub.fc).statistic,median_abs_delta=(baseline-pub.fc).abs().median()))
            if scope=='Common':
                t = u.set_index('key').loc[dep.index]
                if arm=='Filtering only':
                    pd.testing.assert_frame_equal(t[['fc','p','q','hit']],dep[['fc','p','q','hit']])
                differences.append(dict(arm=arm,both=(dep.hit&t.hit).sum(),deposited_only=(dep.hit&~t.hit).sum(),
                                    arm_only=(~dep.hit&t.hit).sum(),neither=(~dep.hit&~t.hit).sum()))
    pubsummary=pd.DataFrame(summaries)
    assert list(pubsummary.query('scope=="Common"').named_hits)==[101,101,116,108]
    pol = z[z.label.isin(N.index)].merge(df[['key','raw_rsd','full_rsd','final_rsd']],on='key',validate='one_to_one')
    # Exclude secondary candidates in an already reported polarity. Those
    # assignments are evaluated separately in Peak_candidates.csv.
    pol = pol[pol.Table_II | ~pol.groupby(['label','mode']).Table_II.transform('any')].copy()
    pol = pol[pol.groupby('label')['mode'].transform('nunique')==2].sort_values(['label','mode'])
    pol = pol[['label','mode','feature_id','Table_II','raw_fc','raw_p','raw_q','raw_rsd','full_rsd','final_fc','final_p','final_q','final_hit','final_rsd']].copy()
    for step in ['raw','final']:
        left,right=paired['Pos',step],paired['Neg',step]
        rho={lab:spearmanr(left.loc[lab].values,right.loc[lab].values).statistic for lab in left.index.intersection(right.index)}
        assert len(rho)==10
        pol['pair_rho_'+step]=pol.label.map(rho).where(pol.Table_II)
        print('Cross-mode median rho', step,np.median(list(rho.values())))
    assert not pol.duplicated(['label','mode']).any()
    stage_summary=[]
    for stage in ('raw','corr','imp','final'):
        for group,d in [('Table II',z[z.Table_II]),('All retained names',z)]:
            stage_summary.append(dict(stage=stage,group=group,records=len(d),hits=d[stage+'_hit'].sum(),
                     names=d.label.nunique(),names_hit=d.groupby('label')[stage+'_hit'].any().sum()))
    for tab,filename in [(summary,'Arm_summary'),(pubsummary,'Arm_published'),(tests,'Arm_tests'),
            (pd.DataFrame(differences),'Arm_agreement'),(pd.DataFrame(matched_pqn),'Matched_PQN'),
            (z,'Stage_records'),(pd.DataFrame(stage_summary),'Stage_summary'),(pol,'Polarity'),
            (g,'All_gates'),(df,'Filter_records'),(pd.concat(per_batch,ignore_index=True),'Batch_ratios'),
            (pd.DataFrame(evidence),'Replay_checks')]:
        save(tab,filename)
    checks=ROOT/'stage_inputs.json'
    if checks.exists():
        assert json.loads(checks.read_text())==new_hashes
    else:
        checks.write_text(json.dumps(new_hashes,indent=2))
    print('Python libraries',pd.__version__,scipy.__version__,np.__version__)
    for y in [summary,pubsummary,pd.DataFrame(evidence),pd.DataFrame(matched_pqn),pd.DataFrame(differences),
              pd.DataFrame(stage_summary)]:
        print(y.round(7).to_string(index=False))
    print(pd.crosstab(df.raw_decision,df.full_decision))
    print(df.loc[df.input_hit & df.full_ratio.gt(.2), ['feature_id','input_p','input_q','full_ratio','batches_high','named_input_max_vip','named_input_cat_max_vip']])


if __name__ == "__main__":
    main()
