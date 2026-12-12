from pathlib import Path
import csv,itertools,numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent
rows=[]
fig,(a,b)=plt.subplots(1,2,figsize=(9,3.7),layout="constrained")
for p in sorted([*out.glob("memory_*.csv"),*out.glob("scan_de*.csv")]):
    import re
    de=re.search(r"de([\d.]+)",p.name)
    for (rec,don),grp in itertools.groupby(csv.DictReader(p.open()),lambda r:(r["recipient"],r["donor"])):
        data=list(grp)
        v=np.array([float(r["variance"]) for r in data]);t=np.array([float(r["time_s"]) for r in data])
        r=dict(source=p.name,recipient=rec,donor=don)
        for f in (.1,.05):
            ix=np.flatnonzero(v<=f*v[0])
            r[f"time_{int(f*100)}pct_s"]=np.nan if not len(ix) else np.interp(f*v[0],v[ix[0]-1:ix[0]+1][::-1],t[ix[0]-1:ix[0]+1][::-1])
        rows.append(r)
        if rec=="constant" and p.name=="memory_n96_s640.csv":
            a.semilogy(t/60,v/v[0],label=don.replace("_","–"))
        if rec=="constant" and "memory_" in p.name and "_n48" in p.name:
            print(p.name,don, r["time_5pct_s"])
for g in (.2,.5,.8):
    selected=[r for r in rows if r["recipient"]=="constant" and r["source"].startswith("scan_") and f"_g{g}_" in r["source"]]
    selected.sort(key=lambda r:float(r["source"].split("_")[1][2:]))
    b.semilogx([float(r["source"].split("_")[1][2:]) for r in selected],[r["time_5pct_s"]/60 for r in selected],"o-",label=f"g = {g}")
a.axhline(.05,ls=":",color="black")
a.set(xlabel="Rest time (min)",ylabel="Variance / initial rest variance",title="A   Fixed concentration profile")
b.set(xlabel="Deborah number",ylabel="Time to 5% variance (min)",title="B   Constant-current history")
for ax in (a,b): ax.legend(frameon=False)
fig.savefig(out/"rest_time.png",dpi=220)
with (out/"rest_times.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
