from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent
rev=out.parent
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
rows=read(rev.parent/"analysis/all_points.csv")
times={r["point_id"]:r for r in read(rev/"matched_time_801.csv")}
assert len(rows)==len(times)==801
x=np.array([float(r["contrast_reduction_percent"]) for r in rows])
y=np.array([float(times[r["point_id"]]["reduction_percent"]) for r in rows])
z=np.array([float(r["peak_reduction_percent"]) for r in rows])
fig,axes=plt.subplots(1,2,figsize=(9.4,3.9),sharex=True,sharey=True,layout="constrained")
for a,t,c,title in zip(axes,(y,z),("#00796d","#b25324"),("A   Stress at interruption","B   Highest stress during insertion")):
    a.plot([0,80],[0,80],ls=":",color="#7c8790")
    a.scatter(x,t,s=12,alpha=.45,color=c,linewidths=0)
    a.set(xlabel="Reduction in endpoint contrast (%)",xlim=(44,79),ylim=(0,80))
    a.set_title(title,loc="left",fontsize=12)
    a.spines[["top","right"]].set_visible(False)
axes[0].set_ylabel("Reduction in stress magnitude (%)")
for ext in ("png","pdf"):fig.savefig(out/f"Matched_observables.{ext}",dpi=300,bbox_inches="tight")
(out/"matched_summary.json").write_text(json.dumps({"median_endpoint_gap_pp":float(np.median(abs(x-y))),"median_window_gap_pp":float(np.median(abs(x-z))),"n":len(x)},indent=2))
