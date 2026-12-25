"""Validate the comparisons and export evidence used in the ST002251 figure and notes."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr



def main():
    base = Path.cwd()
    report = base / 'report'
    def read(name):
        return pd.read_csv(report / (name + '.csv'), keep_default_na=False)
    def export(df, name):
        df.to_csv(report / (name + '.csv'), index=False, encoding='utf-8-sig')

    main, ics = read('main_names'), read('ics_names')
    tests = pd.read_csv(report / 'All_statistics.csv', float_precision='round_trip')
    peaks = read('Label_key')
    assert len(tests) == 4684 and tests.key.is_unique
    assert tests.QC.eq('retained').sum() == 4331
    assert peaks.groupby('mode').size().to_dict() == {'Pos':310, 'Neg':195}
    assert tests.loc[tests.Table_II | tests.Table_E4, 'QC'].eq('retained').all()
    assert (tests.Table_II.sum(), tests.Table_E4.sum()) == (50,49)
    for stage in ['raw','final']:
        for group in ['main', 'ics']:
            stem = stage + '_' + group
            for mode, n in [('Pos',310), ('Neg',195)]:
                t = tests.loc[(tests.named == 1) & tests.QC.eq('retained') & tests['mode'].eq(mode)]
                assert len(t) == n
                p = t[stem+'_p'].to_numpy()
                o = np.argsort(p)
                q = np.minimum.accumulate((p[o] * n / np.arange(1,n+1))[::-1])[::-1].clip(max=1)
                assert np.allclose(q,t[stem+'_q_named'].to_numpy()[o],rtol=1e-10,atol=1e-14)
                assert np.array_equal((q < .1) & (p[o] < .05),t[stem+'_named'].to_numpy()[o])
        for model in ('named','named_cat'):
            stem = stage+'_'+model
            vip = tests[[stem+'_vip'+str(j) for j in (1,2,3)]]
            assert vip.notna().all(axis=1).equals(tests[stage+'_main_named'])
            assert tests[stem+'_pass'].equals(vip.max(axis=1).lt(1))

    combined = main[['name','modes','pub32','pubE4','raw_hit','final_hit','raw_named_pass',
                     'final_named_pass','raw_named_cat_pass','final_named_cat_pass','any_mode_hit',
                     'any_mode_pass']].merge(ics[['name','modes','raw_hit','final_hit']],how='left',
                                             on='name',suffixes=('','_e4'),validate='one_to_one')
    assert combined.pubE4.equals(combined.modes_e4.notna())
    assert (len(combined),combined.pub32.sum(),combined.pubE4.sum(),
            (combined.pub32 & combined.pubE4).sum()) == (40,32,29,23)
    for s,target in [('raw',[23,18,17,17]), ('final',[20,15,14,13])]:
        e = combined[s+'_hit_e4'].eq(True)
        m = combined[s+'_hit']
        a = combined.pub32 & combined[s+'_named_pass']
        b = combined.pub32 & combined[s+'_named_cat_pass']
        combined[s+'_both_screens_in_32'] = a & b
        for suffix,flag in [('main',m),('numeric_in_32',a),('categorical_in_32',b),('both_in_32',a & b)]:
            combined[s+'_'+suffix+'_and_e4'] = flag & e
        assert [int((flag & e).sum()) for flag in (m,a,b,a&b)] == target
    assert combined.loc[combined.any_mode_hit & ~combined.final_hit,'name'].tolist()==['Tryptophan']
    assert combined.loc[combined.pub32 & combined.any_mode_pass & ~combined.final_named_pass,'name'].tolist()==['Tryptophan']
    export(combined.fillna('Not listed'),'Joint_support')

    assignments = pd.read_csv(base / 'table_ii.csv')
    rows=[]
    ambiguous=['Galactose/gulose','Ornithine','Hexitol']
    for name in ambiguous:
        q=assignments[assignments.published_name.eq(name)]
        item=q.loc[q['mode'].eq('Neg')].iloc[0]
        pos=tests.loc[tests.Table_II & tests['mode'].eq('Pos') & tests.label.eq(name),'raw_main_log2FC']
        for peak in item.candidate_IDs.split(' / '):
            candidate=tests.loc[tests['mode'].eq('Neg') & tests.feature_id.eq(peak)].iloc[0]
            fc=np.mean([candidate.raw_main_log2FC]+pos.tolist())
            rows.append(dict(name=name,ESI_minus=peak,selected=(peak==item.feature_id),
                             table_II_log2FC=item.published_log2FC,ESI_minus_log2FC=candidate.raw_main_log2FC,
                             ESI_minus_P=candidate.raw_main_p,ESI_minus_AUC=candidate.raw_main_auc,
                             ESI_plus_log2FC=pos.iloc[0] if len(pos) else None,
                             effect_in_reported_modes=fc,abs_difference=abs(fc-item.published_log2FC),
                             ESI_minus_ICS_log2FC=candidate.raw_ics_log2FC))
    candidates=pd.DataFrame(rows)
    assert candidates.selected.sum()==3 and len(candidates)==5
    assert candidates.loc[candidates.selected,'abs_difference'].max()<.008
    export(candidates,'Peak_candidates')

    effect=[]
    for label,t in [('Table II',main),('Table II excluding three reviewed assignments',main[~main.name.isin(ambiguous)]),
                    ('Table E4',ics)]:
        effect.append(dict(comparison=label,n=len(t),same_direction=int(np.sum(np.sign(t.pub_fc)==np.sign(t.final_fc))),
                           rho=spearmanr(t.pub_fc,t.final_fc).statistic,
                           median_abs_log2FC_difference=np.median(np.abs(t.pub_fc-t.final_fc))))
    export(pd.DataFrame(effect),'Effect_agreement')
    print(pd.DataFrame(effect).to_string(index=False))
    print('Joint comparisons, assignments, feature counts, BH adjustments and cohort flags verified.')


if __name__ == "__main__":
    main()
