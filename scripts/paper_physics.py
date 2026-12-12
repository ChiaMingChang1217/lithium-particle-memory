"""Mechanistic analysis and journal figures from existing FEM results."""
import json,csv,gzip,sys,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,FancyArrowPatch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.paper_surrogates import load,writecsv,NAMES,predict
RUN=ROOT/'results/ml_scans/20261115T113144_138021Z_scan';OUT=ROOT/'paper_ICHMT';FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
DATA=OUT/'analysis';DATA.mkdir(exist_ok=True)
rows=load();grid=[r for r in rows if r['split']=='surface_grid'];base=min(grid,key=lambda r:abs(r['radius_factor']-1)+abs(r['rate_factor']-1))
for r in rows:
    r['peak_reduction_percent']=100*(1-r['peak_on_MPa']/r['peak_off_MPa'])
    r['contrast_reduction_percent']=100*(1-r['contrast_on']/r['contrast_off'])
writecsv(DATA/'all_points.csv',rows)
qa=json.loads((RUN/'quality_review.json').read_text());qrows=[]
for r in qa['comparisons']:
    vals=[]
    for fid in ['standard','refined']:
        theta=np.load(RUN/'cases'/f"{r['point_id']}_fb{r['feedback']}_{fid}"/'profiles.npz')['theta'][-1]
        vals.append(np.ptp(theta))
    qrows.append(dict(**r,contrast_standard=vals[0],contrast_refined=vals[1],contrast_relative_difference=abs(vals[0]-vals[1])/vals[1]))
writecsv(DATA/'quality_peaks_and_contrasts.csv',qrows)
groups={}
for r in grid:groups.setdefault(round(np.log2(r['radius_factor']**2*r['rate_factor']),8),[]).append(r)
collapse=[]
for key,g in groups.items():
    if len(g)>1:
        collapse.append(dict(log2_relative_beta=key,count=len(g),**{k+'_spread_percent':100*np.ptp([r[k] for r in g])/np.mean([r[k] for r in g]) for k in NAMES}))
writecsv(DATA/'similarity_groups.csv',collapse)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
def save(fig,name):
    for ext in ['png','pdf','svg']:fig.savefig(FIG/f'{name}.{ext}',dpi=400,bbox_inches='tight')
    plt.close(fig)
# Figure 1 is the author-supplied schematic retained in figures/Figure_1.png.
# Do not overwrite it when regenerating numerical plots.
assert (FIG/'Figure_1.png').exists()
fig,axes=plt.subplots(1,2,figsize=(8,3.2),layout='constrained')
for fb,mark in [(0,'o'),(1,'s')]:
    sel=[r for r in qrows if r['feedback']==fb];axes[0].plot(np.arange(1,33),[100*r['peak_relative_difference'] for r in sel],mark,ms=3,label=f'Feedback {"on" if fb else "off"}')
axes[0].axhline(1,color='firebrick',ls='--',lw=1);axes[0].set(xlabel='QA parameter point',ylabel='Peak difference (%)');axes[0].legend(fontsize=8)
axes[1].plot(np.arange(1,65),[100*r['contrast_relative_difference'] for r in qrows],'o',ms=3);axes[1].set(xlabel='QA comparison',ylabel='Final contrast difference (%)')
save(fig,'Figure_2')
xs=sorted({r['radius_factor'] for r in grid});ys=sorted({r['rate_factor'] for r in grid});X,Y=np.meshgrid(xs,ys)
def mat(key):return np.array([[next(r[key] for r in grid if r['radius_factor']==x and r['rate_factor']==y) for x in xs] for y in ys])
def contour_axes(axes,keys,labels):
    for ax,key,label in zip(axes,keys,labels):
        z=mat(key);im=ax.contourf(X,Y,z,levels=12,cmap='viridis');cs=ax.contour(X,Y,z,levels=4,colors='white',linewidths=.6);ax.clabel(cs,fontsize=8,fmt='%.2g')
        ax.scatter(X,Y,s=3,color='black',alpha=.4);ax.set(xscale='log',yscale='log',xlabel=r'$R_0/R_{\rm base}$',ylabel=r'$q/q_{\rm base}$');ax.set_xticks([.5,1,2],labels=['0.5','1','2']);ax.set_yticks([.5,1,2],labels=['0.5','1','2']);ax.minorticks_off();fig.colorbar(im,ax=ax,label=label)
fig,axes=plt.subplots(1,2,figsize=(8,3.3),layout='constrained');contour_axes(axes,['peak_on_MPa','peak_reduction_percent'],['Feedback-on peak (MPa)','Peak reduction (%)']);save(fig,'Figure_3')
fig,axes=plt.subplots(1,2,figsize=(8,3.3),layout='constrained');contour_axes(axes,['contrast_on','contrast_reduction_percent'],[r'Final concentration contrast $\Delta\theta$','Contrast reduction (%)']);save(fig,'Figure_4')
fig,axes=plt.subplots(1,2,figsize=(8,3.3),layout='constrained')
for key,label in [('peak_off_MPa','Feedback off'),('peak_on_MPa','Feedback on')]:
    axes[0].scatter([r['beta'] for r in grid],[r[key] for r in grid],s=15,label=label)
axes[0].set(xscale='log',yscale='log',xlabel=r'$\beta=qR_0^2/D$',ylabel='Window peak (MPa)');axes[0].legend(fontsize=8)
profile_rows=[]
for fb,style in [(0,'--'),(1,'-')]:
    f=np.load(RUN/'cases'/f"{base['point_id']}_fb{fb}_standard"/'profiles.npz')
    for idx,color in [(1,'#327a9b'),(5,'#ba6a36')]:
        axes[1].plot(f['x_reference'][idx],f['theta'][idx],style,color=color,label=f"{f['mean_theta'][idx]:.2f}, {'on' if fb else 'off'}")
        profile_rows.extend(dict(feedback=fb,mean_theta=float(f['mean_theta'][idx]),time_s=float(f['time_s'][idx]),x=float(x),theta=float(y)) for x,y in zip(f['x_reference'][idx],f['theta'][idx]))
axes[1].set(xlabel=r'$R/R_0$',ylabel=r'Reference concentration $\theta$');axes[1].legend(title='Mean fraction, feedback',fontsize=7,title_fontsize=8)
save(fig,'Figure_7');writecsv(DATA/'baseline_profiles.csv',profile_rows)
shutil.copy2(OUT/'ml/test_parity.png',FIG/'Figure_8.png');shutil.copy2(OUT/'ml/test_parity.pdf',FIG/'Figure_8.pdf');shutil.copy2(OUT/'ml/test_parity.svg',FIG/'Figure_8.svg')
metrics=json.loads((OUT/'ml/test_metrics.json').read_text())['metrics']
models=['quadratic_raw','quadratic_dimensionless','rbf_krr_raw','rbf_krr_dimensionless'];summary_rows=[]
for name in models:
    r=[r for r in metrics if r['model']==name and r['split']=='test'];summary_rows.append(dict(model=name,**{r0['target']+'_RMSE':r0['RMSE'] for r0 in r}))
writecsv(DATA/'model_comparison.csv',summary_rows)
summary=dict(baseline=base,dimensionless_ranges={k:[min(r[k] for r in rows),max(r[k] for r in rows)] for k in ['alpha','beta','gamma']},
    contrast_reduction_range=[min(r['contrast_reduction_percent'] for r in rows),max(r['contrast_reduction_percent'] for r in rows)],
    grid_contrast_reduction_range=[min(r['contrast_reduction_percent'] for r in grid),max(r['contrast_reduction_percent'] for r in grid)],
    max_contrast_qa_percent=max(r['contrast_relative_difference'] for r in qrows)*100,
    max_similarity_spread_percent={k:max(r[k+'_spread_percent'] for r in collapse) for k in NAMES},
    similarity_groups=len(groups),repeated_similarity_groups=len(collapse),
    points_peak_reduction_above_10pct=sum(r['peak_reduction_percent']>10 for r in rows),
    points_contrast_reduction_above_10pct=sum(r['contrast_reduction_percent']>10 for r in rows),
    models=summary_rows)
(DATA/'physics_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
