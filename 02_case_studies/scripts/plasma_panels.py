"""Rebuild the plasma AUTO and sensitivity panels from numeric data in memory."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex, to_rgb
from matplotlib.patches import Polygon, Rectangle, Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import matplotlib as mpl
from math import ceil
import numpy as np
import pandas as pd
from pimqc.plotting.sensitivity import _method_styles
from pimqc.plotting.sensitivity_regions import ternary_winner_regions, TERNARY_VERTICES
from pimqc.statistics.sensitivity_output import export_weight_sensitivity
from plasma_panels_correction import SCORECARD
from plasma_panels_style import dashboard_style, RULE

OUTPUT = Path(__file__).resolve().parents[1] / 'outputs'
TUTORIAL = OUTPUT / 'pi-metaboqc'
SENSITIVITY = OUTPUT / 'tutorial_sensitivity'
W = 7
DARK = '#262626'
GRAY = '#7f7f7f'
BLUE = '#1f77b4'
NAMES = {'Cubic spline correction': 'Cubic spline', 'MEDIAN': 'Median',
         'QUANTILE': 'Quantile', 'ROBUST_LOG_ONLY': 'Robust log₂ only'}
STAGES = {'Correction': '03_Corrected_Data', 'Imputation': '05_Imputation',
          'Normalization': '06_Normalized_Data'}

def require(ok, message):
    if not ok:
        raise ValueError(message)


def wrap_name(name):
    return NAMES.get(name, name)


def face(styles, name):
    return styles[name]['facecolor']


def style_axis(ax, grid=None):
    ax.spines[['top', 'right']].set_visible(False)
    if grid is not None:
        ax.grid(axis=grid, color='.89', lw=.55)
        ax.set_axisbelow(True)


def panel(fig, x, y, letter, text):
    fig.text(x, y, letter, fontsize=10, weight='bold', va='top')
    fig.text(x+.027, y-.002, text, fontsize=8.5, weight='bold', va='top')


def marker(ax, styles, name, x, y, *, scale=15, white=True, z=5):
    ax.scatter(x, y, marker=styles[name]['marker'], s=scale, zorder=z,
               facecolor='white' if white else face(styles,name), edgecolor='.20',
               lw=.45, clip_on=False)


def star(ax, x, y, *, size=60):
    ax.scatter(x,y,marker='*',s=size,fc='white',ec='#171717',lw=.6,zorder=9,clip_on=False)


def mask_data(tutorial):
    d = tutorial / '05_Imputation/Mask_Sensitivity'
    names = ['Candidates','Scenarios','Recovery','Summary']
    src = [d / f'Imputation_Mask_Sensitivity_{name}.csv' for name in names]
    c,s,r,m = [pd.read_csv(p) for p in src]
    ids = ['requested_fraction','mask_seed']
    require(len(c)==240 and len(s)==40 and len(r)==48 and len(m)==8,
            'Mask comparison design changed')
    require(c.scope.eq('all_observed').all() and c.strategy.eq('random').all()
            and c.status.eq('ok').all() and c.model_seed.eq(123).all(),
            'Mask comparison scope changed')
    require(s.selected_method.eq('KNN').all() and s.status.eq('scored').all(), 'Mask winners changed')
    require(s.groupby('requested_fraction').mask_seed.nunique().eq(5).all(), 'Mask replicate count invalid')
    require(s.input_total.eq(110500).all() and s.input_missing.eq(2322).all()
            and s.eligible_observed.eq(108178).all(), 'Mask input size invalid')
    require((c.native_count+c.fallback_count+c.unresolved_count).eq(c.held_out).all()
            and (c.native_count+c.fallback_count).eq(c.predicted).all(), 'Mask counts do not sum')
    benchmark = c.loc[c.method.eq('Median'),ids+['nrmse']].rename(columns={'nrmse':'benchmark'})
    c = c.merge(benchmark,on=ids,validate='many_to_one')
    c['gain'] = 100*(1-c.nrmse/c.benchmark)
    g = c.groupby(['method','requested_fraction']).agg(
        gain=('gain','mean'), nrmse=('nrmse','mean'), held=('held_out','sum'),
        native=('native_count','sum'), fallback=('fallback_count','sum'), missing=('unresolved_count','sum'))
    r = r.set_index(['method','requested_fraction']).sort_index()
    require(np.allclose(g.gain,r.mean_paired_gain_vs_median_pct) and np.allclose(g.nrmse,r.mean_seed_nrmse)
            and np.all(g.held==r.held_out) and np.allclose(g.native/g.held,r.native_coverage)
            and np.allclose(g.fallback/g.held,r.fallback_fraction)
            and np.allclose(g.missing/g.held,r.unresolved_fraction), 'Recovery values disagree with seeds')
    score12 = c.loc[c['rank'].isin([1,2])].pivot(index=ids,columns='rank',values='auto_score')
    require(np.allclose((score12[1]-score12[2]).sort_index(),s.set_index(ids).score_margin.sort_index()),
            'Mask margins disagree with candidates')
    return c,s,r,m,src



IMPUTATION_ORDER = ('KNN','BPCA','Median','LLS','MinProb','QRILC')


def imputation_handles(styles):
    """Share dashboard method colors, hollow symbols and lines in S5 and S6."""
    from matplotlib.lines import Line2D
    return [Line2D([],[],label=name,color=face(styles,name),lw=1.15,
                   ls='--' if j%2 else '-',marker=styles[name]['marker'],
                   markersize=4.30,mfc='white',mec=face(styles,name),mew=.30)
            for j,name in enumerate(IMPUTATION_ORDER)]


def mask_checks(tutorial=SENSITIVITY,styles_fn=_method_styles):
    c,s,r,m,sources = mask_data(tutorial)
    st=styles_fn(IMPUTATION_ORDER)
    handles=imputation_handles(st)
    x=np.sort(s.requested_fraction.unique())*100
    require(np.array_equal(np.round(x,8),[5,10,20,30,40,50,60,70]),'Mask fractions changed')
    # Verify every recorded score against the components actually used. AUTO
    # omits structure for all candidates when its common reference is undefined.
    two=c.requested_fraction.ge(.60)
    calculated=np.where(two,.50*(c.reconstruction_score+c.distribution_score),
                        .40*(c.reconstruction_score+c.distribution_score)+.20*c.structure_score)
    require(np.allclose(c.auto_score,calculated,rtol=0,atol=1.e-12),'AUTO weight pattern changed')
    require(m.modal_method.eq('KNN').all() and m.winner_count.eq(5).all() and m.scored_seeds.eq(5).all(),
            'Mask summary no longer shows 5/5 KNN wins')
    require(c.unresolved_count.eq(0).all(),'Mask coverage after fallback changed')
    winners=c.loc[c.groupby(['requested_fraction','mask_seed']).nrmse.idxmin()]
    counts=winners.groupby('method').size().to_dict()
    require(counts=={'KNN':36,'BPCA':4} and winners.loc[winners.method.eq('BPCA'),'requested_fraction'].eq(.7).all(),
            'Individual NRMSE winners changed')
    require(r.loc['LLS'].query('requested_fraction >= .1').native_coverage.eq(0).all(),
            'LLS native coverage changed')
    require(r.loc['KNN'].native_coverage.eq(1).all(),'KNN native coverage changed')
    require(r.loc['KNN'].mean_paired_gain_vs_median_pct.gt(0).all(),'KNN vs Median result changed')
    require(r.mean_paired_gain_vs_median_pct.unstack().idxmax().tolist()==['KNN']*7+['BPCA'],
            'Mean NRMSE reduction ranking changed')
    require(r.mean_seed_nrmse.unstack().idxmin().tolist()==['KNN']*7+['BPCA'],
            'Mean absolute NRMSE ranking changed')

    return r, counts, c

def mask_panel(data, letter):
    r, counts, c = data
    handles = imputation_handles(_method_styles(IMPUTATION_ORDER))
    x = np.sort(c.requested_fraction.unique()) * 100
    fig = plt.figure(figsize=(6.8,3.7), dpi=145)
    if letter == 'A':
        ax = fig.add_axes([.14,.49,.82,.35])
        axlow = fig.add_axes([.14,.15,.82,.27], sharex=ax)
        ax.set(ylim=(-30,20),yticks=[-30,-20,-10,0,10,20])
        axlow.set(ylim=(-760,-70),yticks=[-700,-500,-300,-100])
        ax.spines['bottom'].set_visible(False)
        ax.tick_params(bottom=False,labelbottom=False)
        fig.text(.025,.50,'NRMSE reduction vs Median (%)',ha='center',va='center',rotation=90)
        ax.axhline(0,ls=':',color='.35',lw=.8)
        for a,y in [(ax,0),(axlow,1)]:
            a.plot([0],[y],marker=[(-1,-.55),(1,.55)],ms=6,ls='none',transform=a.transAxes,color='k',clip_on=False)
        axes_list=[ax,axlow]
    else:
        bx = fig.add_axes([.14,.15,.82,.69])
        bx.set(yticks=[0,25,50,75,100],ylim=(-5,105),ylabel='Native predictions (%)')
        axes_list=[bx]
    axes_list[-1].set(xlim=(2.8,72.2),xticks=x,xticklabels=[str(round(t)) for t in x],
                      xlabel='Additional mask (% of observed entries)')
    for a in axes_list:
        style_axis(a,'y')
    symbols=[]
    for j,h in enumerate(handles):
        name=h.get_label()
        q=r.loc[name]
        vals=q.mean_paired_gain_vs_median_pct.to_numpy()
        require(np.all(((vals>=-30)&(vals<=20))|((vals>=-760)&(vals<=-70))),
                'A plotted point falls outside the broken y-axis')
        opts=dict(color=h.get_color(),ls=h.get_linestyle(),marker=h.get_marker(),
                  ms=h.get_markersize(),mfc='white',mec=h.get_color(),lw=h.get_linewidth(),
                  zorder=(6,5,3,4,4,5)[j])
        # Where traces coincide, alternate symbols at observed x values.
        # Plot each full series in both views so breaks preserve line crossings.
        mark_a={'Median':[0,2,4,6],'LLS':[1,3,5,7]}.get(name,None)
        mark_b={'KNN':[0,4,7],'BPCA':[1],'Median':[2,6],
                'MinProb':[3,5,6,7],'QRILC':[3,4,5,6,7]}.get(name,None)
        for axis,yy,at in ([(ax,vals,mark_a),(axlow,vals,mark_a)] if letter=="A" else [(bx,100*q.native_coverage,mark_b)]):
            axis.plot(x,yy,**{**opts,'marker':None})
            symbols.append((axis,yy,at,{**opts,'lw':0,'ls':'none','zorder':opts['zorder']+6}))
    for axis,yy,at,opts in symbols:
        axis.plot(x,yy,markevery=at,**opts)

    fig.legend(handles=handles, ncol=6, loc="upper center",fontsize=8)
    return fig

LABELS = {
    'qc_performance':'Full-model QC\nperformance',
    'heldout_qc_gain':'Held-out\nQC gain',
    'oof_consistency':'Full/OOF agreement',
    'sample_structure':'Study-sample\nstructure',
    'reconstruction':'Masked-value\nrecovery',
    'distribution':'Distribution\npreservation',
    'rle_alignment_change_score':'Held-out QC\nalignment',
    'variance_stabilization_score':'QC\nrepeatability',
    'qc_structure_change_score':'QC compactness',
    'sample_structure_score':'Study-sample\nstructure',
}
W=7.
def label(m):
    return {'ROBUST_LOG_ONLY':'Robust log₂', 'Cubic spline correction':'Cubic spline'}.get(m,wrap_name(m))

def axes(fig,left,top,width,height):
    h=fig.get_figheight()
    return fig.add_axes([left/W,1-(top+height)/h,width/W,height/h])

def title(fig,left,top,letter,text):
    h=fig.get_figheight()
    fig.text(left/W,1-top/h,letter,va='top',fontsize=10,weight='bold')
    fig.text((left+.198)/W,1-(top+.010)/h,text,va='top',fontsize=8.5,weight='bold')

def rankmap(ax, methods, frequency):
    """Use the native score heatmap palette. Draw vector cells for print."""
    from pimqc.plotting.heatmap import score_heatmap_cmap
    cmap=score_heatmap_cmap('tab:blue')
    p=frequency.loc[methods].to_numpy()
    n=len(methods)
    require(np.allclose(p.sum(axis=0),1),'Missing rank assignments')
    for iy in range(n):
        for ix in range(n):
            v=p[iy,ix]
            ax.add_patch(Rectangle((ix-.5,iy-.5),1,1,facecolor=cmap(float(v)),edgecolor='none'))
            if v>0:
                txt='100' if v==1 else '<0.1' if v<.001 else f'{v*100:.1f}'
                ax.text(ix,iy,txt,va='center',ha='center',fontsize=7.5,
                        color='white' if v>.72 else DARK)
    for i in np.arange(n+1)-.5:
        ax.axvline(i,color='#5c6971',lw=.5)
        ax.axhline(i,color='#5c6971',lw=.5)
    ax.set(xlim=(-.5,n-.5),ylim=(n-.5,-.5),xticks=np.arange(n),xticklabels=np.arange(1,n+1),
           yticks=np.arange(n),yticklabels=[label(m) for m in methods],xlabel='Rank')
    ax.set_frame_on(False)
    ax.tick_params(axis='both',length=0,pad=3)
    ax.xaxis.labelpad=2

def triangle(ax,vertices,components,single=False):
    p=np.vstack([vertices,vertices[0]])
    ax.plot(*p.T,color=DARK,lw=RULE,zorder=6)
    for t in [.2,.4,.6,.8]:
        for j,k,off in [(0,1,(0,-.043)),(1,2,(.058,.013)),(2,0,(-.058,.013))]:
            a,b=[t*vertices[j]+(1-t)*vertices[i] for i in range(3) if i!=j]
            ax.plot(*np.stack([a,b]).T,color='#f5f6f8',alpha=.68,lw=.5,zorder=4)
            r=t*vertices[j]+(1-t)*vertices[k]+np.array(off)*(.8 if single else 1.)
            ax.text(*r,f'{t:.1f}',ha='center',va='center',fontsize=7,zorder=5)
    labs=[LABELS[c] for c in components]
    if single:
        labs[2]=labs[2].replace('\n',' ')
    for i,(x,y) in enumerate([(.056,-.094),(.944,-.094),(.5,.914)]):
        ax.text(x,y,labs[i],va='bottom' if i==2 else 'top',ha='center',fontsize=7.5,linespacing=1.04)
    ax.set(xlim=(0,1),ylim=(0,np.sqrt(3)/2),aspect='equal')
    ax.axis('off')

def legend(fig,methods,styles,top):
    handles=[Line2D([],[],label=label(m),linewidth=5,color=face(styles,m),marker=styles[m]['marker'],
                    markerfacecolor='white',markeredgecolor='.20',markersize=4,markeredgewidth=.6) for m in methods]
    handles.append(Line2D([],[],color='black',marker='*',markerfacecolor='white',ls='',
                          markersize=7,label='Default weights'))
    ncol=5 if len(handles)>5 else len(handles)
    h=fig.get_figheight()
    fig.legend(handles=handles,ncol=ncol,loc='upper center',bbox_to_anchor=(.5,1-top/h),frameon=True,
               columnspacing=1.2,handlelength=1.65,handletextpad=.52,labelspacing=.65,borderaxespad=0)
    
def paths_panel(ax,intervals,components,weights,styles,paths):
    for i,comp in enumerate(components):
        y=3-i
        cuts=intervals.loc[intervals.component.eq(comp)].sort_values('start',kind='stable')
        require(cuts.start.iloc[0]==0 and cuts.end.iloc[-1]==1 and
                np.allclose(cuts.start.iloc[1:],cuts.end.iloc[:-1]),comp)
        require(np.allclose(paths.loc[paths.component.eq(comp),'configured_weight'],weights[comp]),comp)
        for j,r in enumerate(cuts.itertuples()):
            width=r.end-r.start
            if width>1e-12:
                ax.add_patch(Rectangle((r.start,y-.17),width,.34,fc=face(styles,r.winner),
                            ec='.25',lw=.5,clip_on=False,zorder=2))
            if width>.092 or width<1e-12:
                x=(r.start+r.end)/2
                if abs(x-weights[comp])<.055:
                    x=r.start+.68*width
                marker(ax,styles,r.winner,x,y,scale=16,z=4,white=width>1e-12)
            if j and .001<r.start<.999:
                v=r.start
                tx=v
                if v<.05:
                    tx=.004 if j==1 else .090
                if v>.96:
                    tx=.97
                ax.annotate(f'{v:.3f}',xy=(v,y+.165),xytext=(tx,y+.345),fontsize=7,ha='center',
                            va='bottom',arrowprops=dict(arrowstyle='-',lw=.5,color='.25',
                            shrinkA=.7,shrinkB=0),annotation_clip=False)
        star(ax,weights[comp],y,size=52)
    ax.set(xlim=(0,1),ylim=(-.38,3.72),xticks=[0,.25,.5,.75,1],xticklabels=['0','0.25','0.50','0.75','1'],
           yticks=range(4),yticklabels=[LABELS[c].replace('\n',' ') for c in components[::-1]],
           xlabel='Component weight')
    ax.tick_params(axis='y',length=0,pad=4)
    ax.tick_params(axis='x',pad=2)
    ax.xaxis.labelpad=2
    ax.spines[['left','top','right']].set_visible(False)


def stage_data(stage):
    """Reweight fixed components at 0.02 spacing. Retain the core tie rule."""
    if stage == 'Correction':
        card = SCORECARD
    else:
        path = SENSITIVITY / STAGES[stage] / 'Weight_Sensitivity' / f'{stage}_Weight_Sensitivity_Scorecard.json'
        card = json.loads(path.read_text(encoding='utf-8-sig'))
    payload = export_weight_sensitivity(card, step=.02)
    analysis = payload['analysis']
    ranked = pd.DataFrame(analysis['candidate_summary']).sort_values('configured_rank')
    names = ranked.method.tolist()
    expected = {'Correction':(12,'TIGER',13870), 'Imputation':(6,'KNN',1326), 'Normalization':(7,'PQN',19977)}
    assert (len(names),names[0],ranked.wins.iloc[0]) == expected[stage]
    if stage=='Correction':
        assert names[8]=='MetaNorm-rLOESS'
        assert ranked.set_index('method').loc[['RUV-III','WaveICA 2.0'],'wins'].tolist()==[1376,8]
    freq = pd.DataFrame(analysis['rank_frequency']).pivot(index='method',columns='rank',values='fraction')
    freq = freq.reindex(index=names,columns=range(1,len(names)+1)).fillna(0)
    pathset = payload['one_weight_paths']['paths']
    intervals = pd.DataFrame([dict(component=p['component'],**r) for p in pathset for r in p['continuous_intervals']])
    paths = pd.DataFrame([dict(component=p['component'],configured_weight=p['configured_weight'],weight=r['weight'],
                              **{'score_'+k:v for k,v in r['scores'].items()}) for p in pathset for r in p['points']])
    slices = {item['fixed_value']:item['analysis']['candidate_summary'] for item in payload['slices']}
    return dict(stage=stage,card=card,ranked=ranked,frequency=freq,names=names,paths=paths,intervals=intervals,
                slices=slices,n=analysis['point_count'])

def weight_panel(data,letter):
    names,card=data['names'],data['card']
    styles = _method_styles(names)
    comps,weights=card['supported_components'],card['default_weights']
    impute=len(comps)==3
    if letter=='B':
        fig,ax=plt.subplots(figsize=(7 if len(names)>8 else 5,max(2.8,len(names)*.32)),dpi=140)
        rankmap(ax,names,data['frequency'])
        ax.set_title(f"Rank frequency across {data['n']:,} weight combinations (%)",pad=10)
    elif letter=='C' and not impute:
        fig,ax=plt.subplots(figsize=(7,2.55),dpi=145)
        fig.subplots_adjust(left=.24,bottom=.25,top=.86)
        paths_panel(ax,data['intervals'],comps,weights,styles,data['paths'])
        legend(fig,list(dict.fromkeys(data['intervals'].winner)),styles,.01)
    elif letter=='C':
        fig,axes_list=plt.subplots(1,3,figsize=(8,2.9),sharey=True,dpi=145)
        fig.subplots_adjust(top=.74,bottom=.19)
        handles=imputation_handles(styles)
        fig.legend(handles=handles,ncol=6,loc='upper center',fontsize=8)
        for i,(c,a) in enumerate(zip(comps,axes_list)):
            path=data['paths'].query('component == @c')
            a.set_title(LABELS[c].replace('\n',' '),fontsize=8)
            a.set(xlim=(0,1),ylim=(.2,1),xlabel='Component weight')
            if not i: a.set_ylabel('AUTO score')
            style_axis(a,'y')
            a.axvline(weights[c],color='.4',ls=':')
            for j,h in enumerate(handles):
                a.plot(path.weight,path['score_'+names[j]],lw=1.1,color=h.get_color(),ls=h.get_linestyle(),
                       marker=h.get_marker(),ms=4,mfc='white',markevery=(2+5*(j%2),10))
    else:
        vertices=TERNARY_VERTICES
        fig=plt.figure(figsize=(W,3.2 if not impute else 3.45),dpi=145)
        for j,fixed in enumerate([None] if impute else [0,.2,.5]):
            middle = 3.5 if impute else 1.20+2.30*j
            width=2.5 if impute else 1.70
            ax=axes(fig,middle-width/2,.47,width,width*np.sqrt(3)/2)
            regions=ternary_winner_regions(card) if impute else ternary_winner_regions(card,fixed_weights={comps[-1]:fixed})
            for region in regions:
                xy=np.asarray(region['vertices'])
                method=region['method']
                ax.add_patch(Polygon(xy,fc=face(styles,method),ec='.28',lw=.55,zorder=2,clip_on=False))
                if region['area']>.026: marker(ax,styles,method,*xy.mean(axis=0),scale=20)
            if impute or np.isclose(weights[comps[-1]],fixed):
                star(ax,*(np.array([weights[c] for c in comps[:3]])/(1-(fixed or 0)) @ vertices),size=64)
            triangle(ax,vertices,comps[:3],single=impute)
            if not impute:
                row=next(r for r in data['slices'][fixed] if r['method']==names[0])
                fig.text(middle/W,.955,f"{fixed:.2f}   ·   {label(names[0])} first in {row['win_fraction']:.1%}",ha='center',fontsize=8,weight='bold')
        legend(fig,[m for m in names if data['frequency'].loc[m,1]>0],styles,3.10 if impute else 2.40)
    return fig

BLUE, GRAY = "#1f77b4", "#7f7f7f"
SHARED = ("Study-sample structure", GRAY, .50)
PANELS = [
    ("A", "Signal correction", "signal_correction", "03_Corrected_Data/Correction_Auto_Summary.csv", [
        ("qc_performance", "QC performance", "Full-model QC performance", BLUE, 1.),
        ("heldout_qc_gain", "Held-out QC gain", "Held-out QC gain", BLUE, .62),
        ("oof_consistency", "Full/OOF agreement", "Full/OOF agreement", GRAY, .90),
        ("sample_structure", "Study-sample structure", *SHARED),
    ]),
    ("B", "Imputation", "missing_value_imputation", "05_Imputation/Imputation_Auto_Summary.csv", [
        ("reconstruction", "Masked reconstruction", "Masked-value recovery", BLUE, 1.),
        ("distribution", "Distribution preservation", "Distribution preservation", GRAY, .75),
        ("sample_structure", "Study-sample structure", *SHARED),
    ]),
    ("C", "Normalization", "normalization", "06_Normalized_Data/Normalization_Auto_Summary.csv", [
        ("rle_alignment_change_score", "Held-out QC alignment", "Held-out QC alignment", BLUE, 1.),
        ("variance_stabilization_score", "QC repeatability", "QC repeatability", BLUE, .67),
        ("qc_structure_change_score", "QC compactness", "QC compactness", BLUE, .33),
        ("sample_structure_score", "Study-sample structure", *SHARED),
    ]),
]
METHOD_LABELS = {"Cubic spline correction": "Cubic spline", "MEDIAN": "Median",
          "QUANTILE": "Quantile", "ROBUST_LOG_ONLY": "Robust log₂"}


def mix(color, alpha):
    return to_hex(tuple(1 - (1 - v) * alpha for v in to_rgb(color)))


def _score_panel(fig, stage, spec, x, y, left, right, top, bottom):
    W,H=fig.get_size_inches()*72
    """Layout coordinates in points from upper left. Sizes match the Fig. 3 draft."""
    fig.text(x/W, 1-y/H, stage["panel"], fontsize=11, weight="bold", va="center")
    fig.text((x+16)/W, 1-y/H, stage["title"], fontsize=9, weight="bold", va="center")
    ax = fig.add_axes([left/W, 1-bottom/H, (right-left)/W, (bottom-top)/H])
    rows, parts, weights = stage["records"], spec[4], stage["weights"]
    n = len(rows)
    upper = min(1., max(.1, ceil((rows[0]["score"] + .012) * 10) / 10))
    ax.set_xlim(0, upper)
    tick = .1 if upper < .9 else .2
    ax.set_xticks([i*tick for i in range(int(upper/tick + 1e-6)+1)])
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.set_ylim(n-.5, -.5)
    ax.set_yticks(range(n), [METHOD_LABELS.get(r["method"], r["method"]) for r in rows])
    ax.set_xlabel("Weighted AUTO score", fontsize=7.25, labelpad=3)
    ax.tick_params(axis="x", length=2.6, width=.5, pad=2, labelsize=6.8)
    ax.tick_params(axis="y", length=0, pad=4, labelsize=7.1)
    ax.spines[["top","right"]].set_visible(False)
    for i, label in enumerate(ax.get_yticklabels()):
        label.set_verticalalignment("center")
        label.set_linespacing(.98)
        if i == 0:
            label.set_weight("bold")
        elif "₂" in label.get_text():
            label.set_fontfamily([mpl.rcParams["font.sans-serif"][0], "DejaVu Sans"])
        elif "\n" in label.get_text():
            label.set_fontsize(6.7)
            label.set_fontfamily([mpl.rcParams["font.sans-serif"][0], "DejaVu Sans"])
    height = min(.70, 10.4 * n / (bottom-top))
    patches = []
    for j, (key, _, text, base, intensity) in enumerate(parts):
        color = mix(base, intensity)
        ax.barh(range(n), [r["contributions"][j] for r in rows], height=height,
                left=[sum(r["contributions"][:j]) for r in rows],
                color=color, edgecolor="black", linewidth=RULE)
        patches.append(Patch(facecolor=color, linewidth=RULE, edgecolor="black",
                             label=f"{text} ({weights[key]:.0%})"))
    for i, r in enumerate(rows):
        ax.annotate(f'{r["score"]:.3f}', xy=(r["score"], i), xytext=(3,0), textcoords="offset points",
                    va="center", ha="left", fontsize=7.0, weight="bold" if not i else "normal",
                    annotation_clip=False)
    order = (0, 2, 1, 3) if len(parts) == 4 else (0, 2, 1)
    lg = fig.legend(handles=[patches[j] for j in order], loc="upper center", bbox_to_anchor=(
                    .5, 1-(bottom+30)/H),
                    bbox_transform=fig.transFigure, borderaxespad=0, ncols=2, fontsize=7,
                    frameon=True, framealpha=1, edgecolor="black", fancybox=False, borderpad=.5,
                    handlelength=1.2, handleheight=.85, handletextpad=.45, columnspacing=1.1, labelspacing=.52)
    lg.get_frame().set_linewidth(RULE)
    return lg



def score_panel(data):
    card,ranked=data['card'],data['ranked']
    spec=PANELS[list(STAGES).index(data['stage'])]
    weights=card['default_weights']
    candidates={row['method']:row['components'] for row in card['candidates']}
    records=[]
    for row in ranked.itertuples():
        parts=[weights[c]*candidates[row.method][c] for c,*_ in spec[4]]
        np.testing.assert_allclose(sum(parts),row.configured_score,atol=1e-12)
        records.append(dict(method=row.method,score=sum(parts),contributions=parts))
    h=14*len(records)+84
    fig=plt.figure(figsize=(344/72,h/72),dpi=165)
    _score_panel(fig,dict(panel=spec[0],title=spec[1],records=records,weights=weights),spec,5,10,83,311,22,h-62)
    return fig
