"""Postprocess archived P1 potentials and paired histories; no FEM reruns."""
import csv,gzip,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]; P=ROOT/'paper_ICHMT'
RUN=ROOT/'results/ml_scans/20261115T113144_138021Z_scan/cases'
OUT=P/'analysis/coupling_mechanism';OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
def save(fig,name):
    for ext in ('png','pdf','svg'):fig.savefig(P/f'figures/{name}.{ext}',dpi=400,bbox_inches='tight')
    plt.close(fig)
def csvout(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
hist=[]; prof=[]; hashes={}
for fb in (0,1):
    case=RUN/f'p00760_fb{fb}_standard'
    for name in ('history.csv.gz','profiles.npz','job.json'):
        path=case/name;hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    with gzip.open(case/'history.csv.gz','rt') as f:rows=list(csv.DictReader(f))
    hist.append({k:np.array([float(r[k]) for r in rows]) for k in rows[0]})
    prof.append(np.load(case/'profiles.npz'))
job=json.loads((RUN/'p00760_fb1_standard/job.json').read_text());par=job['parameters']
t=hist[0]['time_s'];assert np.array_equal(t,hist[1]['time_s'])
S=[h['max_abs_stress_Pa']/1e6 for h in hist];H=[h['theta_radial_range'] for h in hist]
snapshot_history_max_error=0.
for fb in (0,1):
    for j,ts in enumerate(prof[fb]['time_s']):
        k=int(np.argmin(abs(t-ts)));assert abs(t[k]-ts)<1e-8
        discrepancy=abs(np.ptp(prof[fb]['theta'][j])-H[fb][k])
        snapshot_history_max_error=max(snapshot_history_max_error,float(discrepancy))
        assert discrepancy<1e-12
valid=(S[0]>0)&(H[0]>0);rs=np.full_like(t,np.nan);rh=rs.copy()
rs[valid]=100*(1-S[1][valid]/S[0][valid]);rh[valid]=100*(1-H[1][valid]/H[0][valid])
csvout('same_time_history.csv',[dict(time_s=t[i],mean_theta=hist[1]['mean_theta'][i],stress_off_MPa=S[0][i],stress_on_MPa=S[1][i],contrast_off=H[0][i],contrast_on=H[1][i],stress_reduction_percent=rs[i],contrast_reduction_percent=rh[i]) for i in range(len(t))])
fig,axes=plt.subplots(2,2,figsize=(8.2,6.2),layout='constrained')
for fb,style in ((0,'--'),(1,'-')):
    label=f'Feedback {"on" if fb else "off"}'
    axes[0,0].plot(t,S[fb],style,label=label)
    axes[0,1].plot(t,H[fb],style,label=label)
    k=np.argmax(S[fb]);axes[0,0].plot(t[k],S[fb][k],'o',color=f'C{fb}')
axes[1,0].plot(t[valid],rs[valid],color='C2');axes[1,1].plot(t[valid],rh[valid],color='C3')
yl=['Instantaneous stress magnitude (MPa)','Concentration contrast','Same-time stress reduction (%)','Same-time contrast reduction (%)']
for ax,title,label in zip(axes.flat,['(a)','(b)','(c)','(d)'],yl):
    ax.set(xlabel='Time (s)',ylabel=label);ax.set_title(title,loc='left');ax.grid(alpha=.15)
for ax in axes[0]:ax.legend(fontsize=8)
for ax,v in zip(axes[1],[rs[-1],rh[-1]]):
    ax.text(.05,.9,f'Endpoint: {v:.2f}%',transform=ax.transAxes,fontsize=9)
save(fig,'Figure_5')

# Saved samples are three sorted Gauss locations in every uniform radial cell.
# z=log(theta) and eta are P1 fields: recover their exact cell slopes.
fluxrows=[];checks=[];snap=[]
for fb in (0,1):
    f=prof[fb]
    for idx in range(1,6):
        x=f['x_reference'][idx].reshape(-1,3);z=np.log(f['theta'][idx]).reshape(-1,3);eta=f['mu_over_RT'][idx].reshape(-1,3)
        xc=x.mean(axis=1);dx=x-xc[:,None]
        def slope(y):
            m=(dx*(y-y.mean(axis=1)[:,None])).sum(axis=1)/(dx*dx).sum(axis=1)
            err=np.max(abs(y-(y.mean(axis=1)[:,None]+m[:,None]*dx)))
            assert err<1e-10
            return m,err
        gz,ez=slope(z);ge,ee=slope(eta)
        theta=f['theta'][idx].reshape(-1,3)[:,1];lr=f['radial_stretch'][idx].reshape(-1,3)[:,1]
        mob=par['diffusivity']*par['cmax']*theta/(par['radius']*lr**2)
        mix=-mob*gz;mech=-mob*(ge-gz);total=-mob*ge
        imposed=job['current_A']/(4*np.pi*par['radius']**2*96485.33212)
        residual=np.max(abs(mix+mech-total))/imposed
        assert residual<1e-12
        if not fb:assert np.max(abs(mech))/imposed<1e-7
        for k in range(len(xc)):
            fluxrows.append(dict(feedback=fb,snapshot=idx,time_s=float(f['time_s'][idx]),x=xc[k],theta=theta[k],radial_stretch=lr[k],eta_mix=z[k,1],eta_mech=eta[k,1]-z[k,1],deta_mix_dx=gz[k],deta_mech_dx=ge[k]-gz[k],N_mix_mol_m2_s=mix[k],N_mech_mol_m2_s=mech[k],N_total_mol_m2_s=total[k],inward_mix_normalized=-mix[k]/imposed,inward_mech_normalized=-mech[k]/imposed,inward_total_normalized=-total[k]/imposed))
        checks.append(dict(feedback=fb,snapshot=idx,P1_fit_max_abs=max(ez,ee),normalized_flux_closure=residual))
        if fb:
            interior=(xc>=.1)&(xc<=.9)
            snap.append(dict(time_s=float(f['time_s'][idx]),mean_theta=float(f['mean_theta'][idx]),mechanical_share_min=float(np.min(mech[interior]/total[interior])),mechanical_share_max=float(np.max(mech[interior]/total[interior])),mechanical_share_mid=float(np.interp(.5,xc,mech/total)),mix_inward_all=bool(np.all(mix<0)),mechanical_inward_all=bool(np.all(mech<0))))
csvout('flux_decomposition.csv',fluxrows)
fig,axes=plt.subplots(2,3,figsize=(8.4,5.8),layout='constrained')
for col,idx in enumerate((1,3,5)):
    rows=[r for r in fluxrows if r['feedback']==1 and r['snapshot']==idx];x=np.array([r['x'] for r in rows])
    ax=axes[0,col]
    for key,label,style in [('eta_mix','Mixing','--'),('eta_mech','Mechanical','-')]:
        v=np.array([r[key] for r in rows]);ax.plot(x,v-v[0],style,label=label)
    ax.set_title(f"({chr(97+col)})  t = {rows[0]['time_s']:.1f} s",fontsize=10)
    ax=axes[1,col]
    ax.set_title(f'({chr(100+col)})',loc='left',fontsize=10)
    for key,label,style in [('inward_mix_normalized','Mixing','--'),('inward_mech_normalized','Mechanical','-'),('inward_total_normalized','Total',':')]:ax.plot(x,[r[key] for r in rows],style,label=label)
    for row in (0,1):axes[row,col].set(xlabel=r'$R/R_0$',xlim=(0,1));axes[row,col].grid(alpha=.15)
axes[0,0].set_ylabel(r'$\eta_i(x)-\eta_i(x_{\min})$');axes[1,0].set_ylabel(r'Inward flux $-N_i/N_{\mathrm{app}}$')
axes[0,0].legend(fontsize=8);axes[1,0].legend(fontsize=8)
save(fig,'Figure_6')
report=dict(source_sha256=hashes,accepted_history_rows=len(t),snapshot_history_max_error=snapshot_history_max_error,time_alignment='identical; no temporal interpolation',zero_time_reductions='undefined 0/0; excluded',endpoint_stress_reduction_percent=float(rs[-1]),endpoint_contrast_reduction_percent=float(rh[-1]),window_peak_reduction_percent=float(100*(1-S[1].max()/S[0].max())),peak_times_s=[float(t[np.argmax(v)]) for v in S],snapshots=snap,reconstruction_checks=checks,method='P1 eta and log(theta) reconstructed cellwise from three saved Gauss samples; flux evaluated at cell centers. eta_mech=eta-log(theta) is the discrete projected mechanical contribution. No derivative across cell interfaces; no extra J in reference flux.')
(OUT/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k not in ('source_sha256','reconstruction_checks')},indent=2))
