"""Summarize right-censored fixed-profile exchanges and plot variance budgets."""
from pathlib import Path
import csv,itertools,re,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder=Path(__file__).resolve().parent/"memory_map"
points=[]
budgets=[]
for p in sorted(folder.glob("map_de*.csv")):
    de,g,n,s=re.fullmatch(r"map_de(.+)_g(.+)_n(\d+)_s(\d+)",p.stem).groups()
    with p.open() as f: records=list(csv.DictReader(f))
    times={}; lower=[]; initial=[]
    for donor,group in itertools.groupby(records,lambda r:r["donor"]):
        rows=list(group)
        def arr(k):return np.array([float(r[k]) for r in rows])
        t=arr("time_s");td=t[-1]/2;v=arr("variance")
        assert len(rows)==int(s)+1 and np.max(abs(arr("mean")-.2001))<1e-7
        initial.append(v[0])
        idx=np.flatnonzero(v<=.05*v[0])
        cross=np.nan
        if idx.size:
            i=idx[0];cross=np.interp(.05*v[0],v[i-1:i+1][::-1],t[i-1:i+1][::-1])
        times[donor]=cross;lower.append(t[-1] if np.isnan(cross) else cross)
        rm=arr("mix_rate_s_inv");rh=arr("mechanical_rate_s_inv")
        # Rates on the first positive rest step satisfy the new boundary condition.
        dt=np.diff(t)
        budget=np.sum(dt*(rm[1:]+rh[1:]))
        budgets.append(dict(De=de,g=g,n=n,donor=donor,V0=v[0],t5=cross,
            mix_first=rm[1],mech_first=rh[1],mix0=rm[0],mech0=rh[0],
            geom0=(rm[0]+rh[0]-arr("mix_unit_stretch_rate_s_inv")[0]-arr("mechanical_unit_stretch_rate_s_inv")[0]),
            closure_relative=abs(budget-(v[-1]-v[0]))/v[0]))
    assert len(times)==3 and np.ptp(initial)<1e-12
    reached=[v for v in times.values() if np.isfinite(v)]
    exact=len(reached)==3
    M=(max(reached)-min(reached))/td if exact else np.nan
    lb=M if exact else (2-min(reached)/td if reached else 0.)
    points.append(dict(De=float(de),g=float(g),n=int(n),steps=int(s),M=M,M_lower=lb,censored=3-len(reached),**times))
def save(name,rows):
    with (folder/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
assert sum(r["n"]==48 for r in points)==75
save("map_summary.csv",points);save("variance_budget.csv",budgets)
grid=[r for r in points if r["n"]==48]
ds=sorted(set(r["De"] for r in grid));gs=sorted(set(r["g"] for r in grid))
val=np.array([[next(r["M"] for r in grid if r["De"]==d and r["g"]==g) for d in ds] for g in gs])
fig,(a,b)=plt.subplots(1,2,figsize=(11,4.0),layout="constrained",width_ratios=[1.35,1])
# Rectangular cells display sampled values without interpolating across censored points.
x=np.log10(ds)
def edges(x):return np.r_[x[0]-(x[1]-x[0])/2,(x[1:]+x[:-1])/2,x[-1]+(x[-1]-x[-2])/2]
mesh=a.pcolormesh(10**edges(x),edges(np.array(gs)),np.ma.masked_invalid(val),cmap="viridis",vmin=0)
a.set_xscale("log")
for r in grid:
    if r["censored"]:a.plot(r["De"],r["g"],"x",color="#a54624",ms=7)
a.set(xlabel="Deborah number, De",ylabel="Equilibrium stiffness fraction, g",yticks=gs,title="A   Waiting-time spread")
fig.colorbar(mesh,ax=a,label="M = (longest − shortest wait) / diffusion time")
for g in gs:
    sel=sorted([r for r in grid if r["g"]==g],key=lambda r:r["De"])
    b.semilogx(ds,[r["M"] for r in sel],"o-",ms=3,label=f"{g:g}")
b.set(xlabel="Deborah number, De",ylabel="M",title="B   Sections at fixed stiffness fraction");b.legend(title="g",fontsize=8)
fig.savefig(folder/"memory_map.png",dpi=300);fig.savefig(folder/"memory_map.pdf")
fig,axes=plt.subplots(1,2,figsize=(9.6,3.8),layout="constrained")
for j,(donor,color) in enumerate(zip(["fast_slow","constant","slow_fast"],["#00796d","#536889","#b25324"])):
    p=folder/"map_de1_g0.5_n96_s640.csv"
    rows=[r for r in csv.DictReader(p.open()) if r["donor"]==donor]
    t=np.array([float(r["time_s"]) for r in rows])/td
    for ax,field in zip(axes,["mix_rate_s_inv","mechanical_rate_s_inv"]):
        ax.plot(t,[float(r[field])*td/float(rows[0]["variance"]) for r in rows],color=color,label=donor.replace("_","–"))
        ax.set(xlim=(0,.5),xlabel="Rest time / diffusion time",yscale="symlog",ylabel="Rate × diffusion time / initial variance")
for ax,title in zip(axes,["A   Mixing contribution","B   Mechanical contribution"]):
    ax.axhline(0,color=".6",lw=.7);ax.set_title(title,loc="left")
axes[1].legend(fontsize=8)
fig.savefig(folder/"variance_budget.png",dpi=300);fig.savefig(folder/"variance_budget.pdf")
print("exact",sum(r["censored"]==0 for r in grid),"largest resolved",max((r for r in grid if np.isfinite(r["M"])),key=lambda r:r["M"]))
