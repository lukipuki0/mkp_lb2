"""Render OLA 27298 previews. Run from any folder with python -B figures.py."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.backends.backend_pdf import PdfPages

OUT = Path(__file__).resolve().parent
RAW = OUT.parents[1] / 'out/ola_27298'
V = ['binary_complex','counter_gain','diagonal','vanilla_exploitation','vanilla_exploration']
N = ['Adaptive','Counter–gain','Diagonal','Fixed exploitation','Fixed exploration']
C = ['#14549c','#79549e','#687882','#047563','#bb490c']
L = ['-','--',':','--',(0,(4,1,1,1))]
D = [f'{m} × {n}' for m in (5,10,30) for n in (100,250,500)]
ink = '#172d41'
mpl.rcParams.update({'font.size':9,'pdf.fonttype':42,'text.color':ink,'axes.labelcolor':ink,
    'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':'#abbac5','axes.spines.top':False,
    'axes.spines.right':False,'axes.titleweight':'bold','axes.titlesize':10,'legend.frameon':False,
    'axes.axisbelow':True,'grid.color':'#dce4ea','grid.linewidth':.6,'lines.linewidth':1.65})

def records(name):
    with (OUT.parent/'results'/name).open(newline='') as f:
        return list(csv.DictReader(f))

def load():
    metrics=records('run_metrics.csv')
    lookup={(r['instance'],r['variant'],int(r['seed'])):r for r in metrics}
    assert len(metrics)==len(lookup)==1395
    gap=np.empty((9,5,31,1000))
    for i,j,k in np.ndindex(gap.shape[:3]):
        name=f'mknapcb{i+1}_inst_00'
        r=lookup[name,V[j],k+1]
        with np.load(RAW/f'{name}_{V[j]}_s{k+1:02d}.npz',allow_pickle=False) as z:
            assert (int(z['family']),int(z['index']),str(z['variant']),int(z['seed']))==(i+1,0,V[j],k+1)
            assert float(z['reference'])==float(r['reference'])>0
            assert np.array_equal(z['evaluations'],30+120*np.arange(1,1001))
            g=100*(1-z['f_star']/float(r['reference']))
            assert g.shape==(1000,) and np.all(np.diff(g)<=0)
            np.testing.assert_allclose([g.mean(),g[-1]],[float(r['auc_gap']),float(r['final_gap'])],atol=1e-10,rtol=0)
            gap[i,j,k]=g
    ps=np.full((2,9,4),np.nan)
    for r in records('comparisons.csv'):
        e=['final_gap','auc_gap'].index(r['endpoint']); i=int(r['instance'][7])-1; j=V.index(r['alternative'])
        y=gap[:,:,:,-1] if e==0 else gap.mean(-1)
        assert int(r['n_pairs'])==31 and np.isnan(ps[e,i,j-1])
        assert abs((y[i,j]-y[i,0]).mean()-float(r['mean_diff']))<1e-9
        ps[e,i,j-1]=float(r['p_holm'])
    assert np.all((0<=ps)&(ps<=1)) and (ps<.05).sum((1,2)).tolist()==[5,8]
    return gap,ps

def heading(ax,s):
    ax.set_title(s,loc='left',pad=10)

def linekey(fig,indices):
    fig.legend([Line2D([],[],color=C[j],ls=L[j],lw=2) for j in indices], [N[j] for j in indices],
               loc='lower center',bbox_to_anchor=(.5,.005),ncol=len(indices),handlelength=3,columnspacing=2)

def forest(ax,auc,ps):
    rng=np.random.default_rng(27298)
    draws=rng.integers(0,31,(10000,31))
    ax.set(yticks=range(9),yticklabels=D,ylim=(8.6,-.6),xlim=(-.31,.83),xticks=[-.2,0,.2,.4,.6,.8])
    ax.tick_params(axis='y',length=0,pad=6)
    ax.grid(axis='x');ax.axvline(0,c=ink,lw=1)
    for y in [2.5,5.5]:ax.axhline(y,c='#d4dee6',lw=.9)
    for j,delta,marker in [(4,-.16,'o'),(3,.16,'s')]:
        for i in range(9):
            d=auc[i,j]-auc[i,0]; lo,hi=np.quantile(d[draws].mean(1),[.025,.975]); y=i+delta
            ax.plot([lo,hi],[y,y],c=C[j],lw=1.2)
            ax.plot(d.mean(),y,marker=marker,ms=5,mec=C[j],mew=1.15,mfc=C[j] if ps[1,i,j-1]<.05 else 'white')
    ax.set_xlabel('Fixed − adaptive AUC (percentage points)')
    ax.spines['left'].set_visible(False)

def combined(gap,auc,ps):
    fig,(a,b)=plt.subplots(1,2,figsize=(8.3,4.45),gridspec_kw={'width_ratios':[1,1.13]})
    fig.subplots_adjust(left=.075,right=.98,bottom=.245,top=.88,wspace=.37)
    heading(a,'(a)  Mean convergence'); heading(b,'(b)  Paired AUC differences')
    x=np.arange(1,1001)
    for j in [4,3,0]:
        values=gap[:,j]; y=values.mean((0,1));se=np.sqrt(values.var(1,ddof=1).sum(0)/31)/9
        a.fill_between(x,y-1.96*se,y+1.96*se,color=C[j],alpha=.16,lw=0)
        a.plot(x,y,ls=L[j],color=C[j],lw=1.5,zorder=3 if j==3 else 2,
               marker='s' if j==3 else None,ms=3,markevery=[1,4,9,24,49,99,249,499,849])
    a.set_xscale('log');a.set_xlim(1,1000);a.set_xticks([1,10,100,1000],['1','10','100','1,000']);a.minorticks_off()
    a.grid(axis='y');a.set(xlabel='Generation (log scale)',ylabel='Mean gap (%)')
    forest(b,auc,ps)
    fig.legend([Line2D([],[],ls=L[j],color=C[j],marker={0:None,3:'s',4:'o'}[j],markersize=5) for j in (0,4,3)],
               [N[j] for j in (0,4,3)],loc='lower center',bbox_to_anchor=(.5,.055),ncol=3,handlelength=3)
    fig.text(.5,.023,'Filled markers: Holm-adjusted p < 0.05     ·     Bands and bars: 95% confidence intervals',ha='center',fontsize=8)
    return fig

def areas(gap,auc):
    fig,axes=plt.subplots(1,3,figsize=(8.4,3.25),sharey=True)
    fig.subplots_adjust(left=.073,right=.98,bottom=.19,top=.85,wspace=.12)
    for ax,j in zip(axes,[0,4,3]):
        y=gap[:,j].mean((0,1));x=np.arange(1001);z=np.r_[y[0],y]
        ax.fill_between(x,z,step='pre',color=C[j],alpha=.23,lw=0)
        ax.step(x,z,where='pre',color=C[j]);ax.set(xlim=(0,1000),ylim=(0,None),xticks=[0,500,1000]);ax.grid(axis='y')
        heading(ax,N[j]);ax.text(.95,.87,f'AUC = {auc[:,j].mean():.3f}%',transform=ax.transAxes,ha='right',color=C[j],weight='bold')
    axes[0].set_ylabel('Mean gap (%)');fig.supxlabel('Generation',fontsize=9,y=.04)
    return fig

def boxes(auc):
    fig,axes=plt.subplots(3,3,figsize=(8.1,6.7));fig.subplots_adjust(left=.09,right=.985,top=.94,bottom=.115,wspace=.25,hspace=.54)
    for i,ax in enumerate(axes.flat):
        heading(ax,D[i]);ax.grid(axis='y')
        bp=ax.boxplot(auc[i].T,patch_artist=True,showfliers=True,widths=.6,medianprops={'color':ink,'linewidth':1.6},
                      flierprops={'markersize':3,'markeredgecolor':ink},whiskerprops={'color':ink},capprops={'color':ink})
        for j,patch in enumerate(bp['boxes']):patch.set(facecolor=mpl.colors.to_rgba(C[j],.28),edgecolor=C[j],linewidth=1.2)
        ax.set_xticks(range(1,6),['A','C','D','X','E']);ax.tick_params(axis='x',length=0)
    fig.supylabel('Normalized gap AUC (%)',fontsize=10,x=.008)
    fig.text(.5,.025,'A  Adaptive      C  Counter–gain      D  Diagonal      X  Fixed exploitation      E  Fixed exploration',ha='center',fontsize=8.5)
    return fig

def heat(ps):
    fig,axes=plt.subplots(1,2,figsize=(8.4,4.8),sharey=True);fig.subplots_adjust(left=.112,right=.985,bottom=.14,top=.80,wspace=.10)
    cmap=LinearSegmentedColormap.from_list('p',['#f4f6f8','#b9dcd8','#337c82','#123c52'])
    for e,ax in enumerate(axes):
        heading(ax,['(a)  Final gap','(b)  Normalized gap AUC'][e]);ax.xaxis.tick_top();ax.tick_params(length=0,pad=5)
        ax.imshow(-np.log10(ps[e]),vmin=0,vmax=3,cmap=cmap,aspect='auto')
        ax.set_xticks(range(4),['Counter–\ngain','Diagonal','Fixed\nexploitation','Fixed\nexploration'],fontsize=8)
        ax.set_yticks(range(9),D);ax.set_xticks(np.arange(.5,4,1),minor=True);ax.set_yticks(np.arange(.5,9,1),minor=True)
        ax.grid(which='minor',color='white',lw=1.5);ax.tick_params(which='minor',length=0);ax.spines[:].set_visible(False)
        for i,j in np.ndindex(9,4):
            p=ps[e,i,j];label=('<0.001' if p<.001 else f'{p:.3f}')+('*' if p<.05 else '')
            ax.text(j,i,label,ha='center',va='center',color='white' if p<.022 else ink,weight='bold' if p<.05 else 'normal',fontsize=8.5)
    fig.text(.5,.047,'Holm-adjusted p values     ·     * p < 0.05',ha='center');return fig

def lines(gap):
    fig,axes=plt.subplots(3,3,figsize=(8.4,6.4),sharex=True,sharey=True);fig.subplots_adjust(left=.08,right=.98,top=.94,bottom=.18,wspace=.14,hspace=.42)
    for i,ax in enumerate(axes.flat):
        heading(ax,D[i]);ax.grid(axis='y')
        for j in (4,0,3):
            y=gap[i,j];avg=y.mean(0);half=1.96*y.std(0,ddof=1)/np.sqrt(31);x=np.arange(1,1001)
            ax.fill_between(x,avg-half,avg+half,color=C[j],alpha=.16,lw=0);ax.plot(x,avg,c=C[j],ls=L[j],lw=1.1 if j==3 else 1.5)
        ax.set_xscale('log');ax.set_xlim(1,1000);ax.set_xticks([1,10,100,1000],['1','10','100','1,000']);ax.minorticks_off()
    fig.supylabel('Mean gap (%)',x=.01,fontsize=10);fig.supxlabel('Generation (log scale)',y=.085,fontsize=9);linekey(fig,[0,4,3]);return fig

if __name__=='__main__':
    gap,ps=load();auc=gap.mean(-1)
    print('Verified 1395 trajectories, 72 contrasts. Mean AUC:',auc.mean((0,2)))
    with PdfPages(OUT/'preview.pdf') as pdf:
        for name,fig in [('01-overview',combined(gap,auc,ps)),('02-area',areas(gap,auc)),('03-boxplots',boxes(auc)),('04-holm',heat(ps)),('05-curves',lines(gap))]:
            pdf.savefig(fig);fig.savefig(OUT/(name+'.pdf'));fig.savefig(OUT/(name+'.png'),dpi=400);plt.close(fig)
