"""Extend the original censored map and audit time integration and charge rate."""
from pathlib import Path
import csv,re,itertools,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
base=Path(__file__).resolve().parent
out=base/"mechanics_checks"
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(name,rs):
    with (out/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rs[0]);w.writeheader();w.writerows(rs)
grid={(float(r["De"]),float(r["g"])):dict(De=float(r["De"]),g=float(r["g"]),M=float(r["M"]),horizon=2,censored=int(r["censored"])) for r in read(base/"memory_map/map_summary.csv") if r["n"]=="48"}
rate_rows=[];audits=[]
for p in sorted(out.glob("map_*.csv")):
    de,g,h,rate,b,n,s=re.fullmatch(r"map_de(.+)_g(.+)_T(\d+)_rate([\d.]+)_budget(\d)_n(\d+)_s(\d+)",p.stem).groups()
    de,g,rate=map(float,(de,g,rate));h=int(h)
    times=[]
    for donor,gr in itertools.groupby(read(p),lambda a:a["donor"]):
        rows=list(gr)
        def arr(k):return np.array([float(r[k]) for r in rows])
        t=arr("time_s");v=arr("variance");td=t[-1]/h
        k=np.flatnonzero(v<=.05*v[0])
        times.append(float(np.interp(.05*v[0],v[k[0]-1:k[0]+1][::-1],t[k[0]-1:k[0]+1][::-1])) if len(k) else np.nan)
        if b=="1":
            rate_v=arr("mix_rate_s_inv")+arr("mechanical_rate_s_inv")
            right=np.dot(np.diff(t),rate_v[1:]); change=v[-1]-v[0]
            mech=arr("mechanical_rate_s_inv");ix=np.flatnonzero((mech[1:]>0)&(mech[:-1]<=0))[0]
            audits.append(dict(donor=donor,t5=times[-1],right_percent=100*abs(right-change)/v[0],
                corrected_percent=100*abs(right-arr("squared_increment").sum()-change)/v[0],
                mass_error=max(abs(arr("mean")-.2001)),sign_change_s=np.interp(0,mech[ix:ix+2],t[ix:ix+2])))
    M=np.ptp(times)/td
    if rate==1 and b=="0":
        assert grid[de,g]["censored"]
        grid[de,g].update(M=M,horizon=h,censored=sum(np.isnan(times)))
    elif rate!=1:
        rate_rows.append(dict(De=de,g=g,rate=rate,M=M,constant=times[0],fast_slow=times[1],slow_fast=times[2]))
assert len(audits)==3 and len(rate_rows)==12 and sum(r["horizon"]==10 for r in grid.values())==8
write("extended_map.csv",list(grid.values()));write("rate_sensitivity.csv",rate_rows);write("budget_check.csv",audits)
fig,(a,b)=plt.subplots(1,2,figsize=(10,3.9),layout="constrained")
ds=sorted({d for d,g in grid});gs=sorted({g for d,g in grid})
def edges(x):return np.r_[x[0]-(x[1]-x[0])/2,(x[1:]+x[:-1])/2,x[-1]+(x[-1]-x[-2])/2]
v=np.array([[grid[d,g]["M"] for d in ds] for g in gs])
obj=a.pcolormesh(10**edges(np.log10(ds)),edges(np.array(gs)),np.ma.masked_invalid(v),cmap="viridis")
for (d,g),r in grid.items():
    if r["horizon"]==10:a.plot(d,g,"o",ms=4,mfc="none",mec="white" if np.isfinite(r["M"]) else "black")
for rate in (.5,1,2):
    xs=sorted({k["De"] for k in rate_rows})
    ys=[grid[d,.5]["M"] if rate==1 else next(k["M"] for k in rate_rows if k["De"]==d and k["rate"]==rate) for d in xs]
    b.semilogx(xs,ys,"o-",label=f"{rate:g} × baseline current")
a.set(xscale="log",xlabel="Deborah number, De",ylabel="Equilibrium stiffness fraction, g",title="A   Matched-profile memory intensity")
fig.colorbar(obj,ax=a,label="Waiting-time spread / diffusion time")
b.set(xlabel="Deborah number, De",ylabel="Memory intensity, M",title="B   Equal dose, g = 0.5");b.legend(fontsize=8)
for ext in ("png","pdf"):fig.savefig(out/f"extended_map.{ext}",dpi=300)
print("peak",max(grid.values(),key=lambda r:r["M"] if np.isfinite(r["M"]) else -1),"missing",np.isnan(v).sum())
print("audits",audits)
for rate in (.5,2):print(rate,[r for r in rate_rows if r["rate"]==rate])

