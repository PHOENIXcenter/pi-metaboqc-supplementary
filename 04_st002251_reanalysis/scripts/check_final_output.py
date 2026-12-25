"""Verify the ST002251 endpoint directly from the final stage export."""
from pathlib import Path
import json, hashlib, os
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, false_discovery_control



def main():
    root = Path.cwd()
    s = Path(__file__).resolve().parents[2]
    cases = s/'02_case_studies/outputs'
    report = root/'report'
    def read(path, **kw):
        return pd.read_csv(path, float_precision='round_trip', **kw)
    for rel,digest in json.loads((root/'inputs.json').read_text()).items():
        assert hashlib.sha256((s/rel).read_bytes()).hexdigest()==digest, rel
    gates=read(report/'All_gates.csv')
    records=read(report/'Stage_records.csv')
    rows=[]
    for mode in ['Pos','Neg']:
        name='ST002251_'+mode
        base=s/'data/processed'/name
        meta=read(base/'project_meta.csv',index_col='Sample Name')
        qc=meta.index[meta['Sample Type']=='QC']
        m=meta[meta['Sample Type']=='Sample']
        gs=gates[gates['mode']==mode].set_index('feature_id',verify_integrity=True)
        z=records[records['mode']==mode].set_index('feature_id',verify_integrity=True)
        kept=gs[gs.full_decision=='retained']
        primary=kept[kept.named==1]
        raw=read(base/'project_intensity.csv',index_col=0).dropna(how='all')
        source=cases/name/'06_Normalized_Data/Normalized_Data_PQN_Log2.csv'
        stage=read(source,index_col=0,skiprows=[0,1,2,3]+list(range(5,25)))
        summary=read(cases/'summary/cases'/name/(name+'_normalized.csv'),index_col=0)
        assert set(stage.index)==set(summary.index)==set(kept.index)
        assert set(z.index)==set(primary.index)
        assert set(stage.columns)==set(summary.columns)==set(m.index)|set(qc)
        assert len(qc)==36 and len(m)==214
        assert all(a.index.is_unique and a.columns.is_unique for a in (raw,stage,summary))
        stage=stage.loc[summary.index,summary.columns]
        delta=np.max(np.abs(stage.to_numpy()-summary.to_numpy()))
        assert np.isfinite(delta) and delta<1e-12,delta
        final=2.0**stage
        for label,df in [('raw',raw),('final',final)]:
            qcs=df.loc[kept.index,qc]
            assert np.isfinite(qcs.to_numpy()).all()
            rsd=qcs.std(axis=1,ddof=1)/qcs.mean(axis=1)
            np.testing.assert_allclose(rsd,kept[label+'_rsd'],atol=1e-13,rtol=1e-12)
            ep=m.ThreeorMoreBursts.eq('Yes')
            a=df.loc[z.index,ep.index[ep]].to_numpy()
            b=df.loc[z.index,ep.index[~ep]].to_numpy()
            p=mannwhitneyu(a,b,axis=1,alternative='two-sided',method='asymptotic',use_continuity=True,nan_policy='omit').pvalue
            q=false_discovery_control(p,method='bh')
            fc=np.log2(np.nanmean(a,axis=1)/np.nanmean(b,axis=1))
            for field,v in [('p',p),('q',q),('fc',fc)]:
                np.testing.assert_allclose(v,z[label+'_'+field],atol=1e-12,rtol=1e-12)
            hit=(p<.05)&(q<.10)
            np.testing.assert_array_equal(hit,z[label+'_hit'])
            rows.append(dict(mode=mode,stage=label,export_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                             checked_cells=stage.size,log2_max_abs_difference=delta,qc=len(qc),all_retained=len(rsd),
                             all_median_qc_rsd=rsd.median(),named=len(z),named_median_qc_rsd=rsd.loc[z.index].median(),
                             named_over_30pct=int((rsd.loc[z.index]>.30).sum()),named_hits=hit.sum(),
                             table_ii_hits=int(hit[z.Table_II.to_numpy()].sum())))
    out=pd.DataFrame(rows)
    out.to_csv(report/'Final_output_check.csv',index=False,encoding='utf-8-sig')
    print(out.drop(columns='export_sha256').to_string(index=False))


if __name__ == "__main__":
    main()
