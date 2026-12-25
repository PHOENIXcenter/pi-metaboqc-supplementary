"""Three independent, in-memory Figure S9 panels."""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Polygon
import numpy as np
from scipy.stats import spearmanr
from publication_style import dashboard_style, RULE, MARKER, GUIDE

blue,soft,gray,ink,grid='tab:blue','#a5cce6','#bfbfbf','#262626','#e2e2e2'
STYLE = {'font.family':['DejaVu Sans'],'font.size':8,'axes.labelsize':8,
 'axes.labelpad':3,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'pdf.fonttype':42,
 'mathtext.fontset':'custom','mathtext.rm':'Arial','mathtext.it':'Arial:italic',
 'mathtext.bf':'Arial:bold','mathtext.default':'regular','axes.axisbelow':True,
 'svg.fonttype':'none','svg.hashsalt':'ST002251-dashboard','text.color':ink,
 'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.unicode_minus':True,
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':RULE,
 'legend.fontsize':7.5,'legend.frameon':True,'legend.fancybox':False,
 'legend.framealpha':1,'legend.borderpad':.42,'legend.handletextpad':.5,
 'legend.columnspacing':1.,'legend.handlelength':1.15,'legend.labelspacing':.35}


def box(c,label):
    return Patch(facecolor=c,edgecolor='black',lw=RULE,label=label)
def count(ax,x,y,value,reverse=False):
    ax.text(x,y,str(value),ha='center',va='center',weight='bold',size=7.5,
            color='white' if reverse else ink,clip_on=False)


@mpl.rc_context(STYLE)
def panel_a(r):
    fig = plt.figure(figsize=(7, 1.95), dpi=160)
    fig.suptitle("A    QC precision of peaks tested for differential abundance", x=.03, ha="left", fontsize=10, weight="bold")
    for ix,(mode,lab) in enumerate([('Pos','ESI+'),('Neg','ESI−')]):
        m=r[r['mode'].eq(mode)]
        ax=fig.add_axes([.145+ix*.495,.24,.335,.48])
        ax.set(xlim=(0,55),ylim=(-.48,1.48),xticks=np.arange(0,56,10),xlabel='QC-RSD (%)')
        ax.set_title(f'{lab}  (n = {len(m)})',size=8.5,pad=4)
        ax.grid(axis='x',color=grid,lw=RULE)
        for j,(col,base) in enumerate([('raw_rsd',gray),('final_rsd',blue)]):
            v=m[col].to_numpy()*100
            ctr=1-j
            ax.boxplot(v,positions=[ctr],orientation="horizontal",widths=.55,patch_artist=True,manage_ticks=False,
                       boxprops=dict(facecolor=base,edgecolor='k',lw=RULE),
                       medianprops=dict(color='black',lw=1.0),
                       whiskerprops=dict(color='black',lw=RULE),capprops=dict(color='black',lw=RULE),
                       flierprops=dict(marker='o',markersize=2.6,markeredgewidth=MARKER,
                                       markeredgecolor='black',markerfacecolor=base,alpha=.8))
            vmed=np.median(v)
            ax.text(vmed,ctr+.33,f'{vmed:.2f}%',va='bottom',ha='center',size=7.5)
        ax.set_yticks([1,0],['ST002251\npeak table','π-MetaboQC\nnormalized matrix'],
                      ha='center',va='center',linespacing=1.12)
        ax.tick_params(axis='y',pad=33)
    return dashboard_style(fig)


@mpl.rc_context(STYLE)
def panel_b(z, n):
    pub = set(n.name)
    fp = set(z.loc[z.final_hit, "label"])
    ip = set(z.loc[z.raw_hit, "label"])
    fig = plt.figure(figsize=(5, 2.8), dpi=160)
    fig.suptitle("B    Overlap of significant annotations", x=.04, ha="left", fontsize=10, weight="bold")
    b = fig.add_axes([.23, .28, .72, .55])
    b.set_xlim(-1.3,100.5)
    b.set_ylim(-.44,2.43)
    for side in b.spines.values():side.set_visible(False)
    b.set_xticks([])
    b.set_yticks([2,1,0],[f'Published\n(Table II, n = {len(pub)})','Shared',
                           f'π-MetaboQC\nreanalysis (n = {len(fp)})'],
                 ha='center',va='center',linespacing=1.12)
    b.tick_params(axis='y',length=0,pad=35)
    h=.46
    start=(38,19,0)
    shared=len(pub&fp)
    def seg(x,y,w,col,hat=None):
        b.barh(y,w,height=h,left=x,facecolor=col,edgecolor='black',lw=RULE,hatch=hat,zorder=2)
        if col==blue and y!=1:
            return
        if hat:
            b.text(x+w/2,y,str(w),ha='center',va='center',size=7.5,weight='bold',
                   color=ink,bbox=dict(facecolor=col,edgecolor='none',pad=.8))
        elif w>4:
            count(b,x+w/2,y,w,col==blue)
        else:
            count(b,x-3.4,y,w)
    for k,y in enumerate([2,1]):
        mid,low=start[k],start[k+1]
        b.add_patch(Polygon([(mid,y-h/2),(mid+shared,y-h/2),(low+shared,y-1+h/2),(low,y-1+h/2)],
                    closed=True,fc='#e6f1f8',ec='#7a96a8',lw=RULE,zorder=1))
    for x,y in zip(start,[2,1,0]):seg(x,y,shared,blue)
    seg(start[0]-len(pub-fp),2,len(pub-fp),gray)
    seg(shared,0,len((fp-pub)&ip),soft)
    seg(shared+len((fp-pub)&ip),0,len(fp-pub-ip),'white','///')
    b.legend(handles=[box(gray,'Table II only'),box(blue,'Shared with Table II'),
             box(soft,'Additional, also significant before π-MetaboQC'),
             Patch(facecolor='white',edgecolor='k',lw=RULE,hatch='///',label='Additional, significant only after π-MetaboQC')],
             ncol=2,loc='upper center',bbox_to_anchor=(.39,-.07),borderaxespad=0,
             columnspacing=1.1,handletextpad=.45,labelspacing=.65,fontsize=7.5)
    dashboard_style(fig)
    b.yaxis.set_tick_params(length=0)
    return fig


@mpl.rc_context(STYLE)
def panel_c(n):
    rho = spearmanr(n.pub_fc, n.final_fc).statistic
    nd = np.sign(n.pub_fc).eq(np.sign(n.final_fc)).sum()
    fig = plt.figure(figsize=(3.8, 3.6), dpi=160)
    fig.suptitle("C    Effect sizes in the reported ion modes", x=.03, ha="left", fontsize=10, weight="bold")
    c = fig.add_axes([.17,.15,.74,.74])
    c.set_aspect('equal',adjustable='box')
    lo,hi=-1.07,1.89
    ticks=np.arange(-1,1.61,.5)
    c.set(xlim=(lo,hi),ylim=(lo,hi),xticks=ticks,yticks=ticks,
          xlabel='Published log₂ fold change (Table II)',ylabel='Log₂ fold change after π-MetaboQC')
    c.axhline(0,color='#c0c0c0',lw=RULE,zorder=0)
    c.axvline(0,color='#c0c0c0',lw=RULE,zorder=0,ymax=.83)
    c.plot([lo,hi],[lo,hi],ls='--',color='#555555',lw=GUIDE,zorder=1)
    for test,mark,col,sz,lab in [(True,'o',blue,16,'Significant'),(False,'D','white',19,'Not significant')]:
        u=n[n.final_hit==test]
        c.scatter(u.pub_fc,u.final_fc,s=sz,marker=mark,fc=col,ec='black',lw=MARKER if test else RULE,
                  alpha=.83 if test else 1,zorder=3 if test else 4,label=f'{lab} ({len(u)})')
    c.text(.045,.959,
           f'Spearman ρ = {rho:.3f}\nSame direction in {nd}/{len(n)}',
           transform=c.transAxes,ha='left',va='top',fontsize=8,linespacing=1.3)
    c.legend(loc='lower right',borderaxespad=.50)
    return dashboard_style(fig)
