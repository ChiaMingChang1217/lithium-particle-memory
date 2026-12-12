"""Summarize sampled rest events. Duration uses right-endpoint quadrature."""
import csv
from itertools import groupby
from pathlib import Path
import re
import numpy as np

out = Path(__file__).resolve().parent
summary = []
for path in sorted(out.glob("scan_de*_g*_n*_s*.csv")):
    de,g,n,s = re.fullmatch(r"scan_de(.+)_g(.+)_n(\d+)_s(\d+)",path.stem).groups()
    with path.open() as f:
        for history, group in groupby(csv.DictReader(f),lambda r:r["recipient"]):
            rows=list(group)
            def values(key):
                return np.array([float(r[key]) for r in rows])
            t=values("time_s")
            v=values("variance")
            fraction=values("uphill_1e6")[1:]
            summary.append(dict(De=de,g=g,cells=n,steps=s,history=history,
                max_uphill_volume_fraction=max(fraction),
                sampled_duration_s=np.sum(np.diff(t)*(fraction>0)),
                max_opposing_strength=max(values("max_opposing")[1:]),
                variance_start=v[0],variance_end=v[-1],variance_max=max(v),
                largest_stepwise_variance_rise=max(0,max(np.diff(v))),
                max_mass_error=max(abs(values("mean")-.2001)),
                min_diff_entropy=min(values("diffusion_entropy_W_K")[1:]),
                min_visc_entropy=min(values("viscous_entropy_W_K")[1:])))
with (out/"stage5_summary.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=summary[0])
    w.writeheader()
    w.writerows(summary)
for r in summary:
    if r["max_uphill_volume_fraction"]>0:
        print(r["De"],r["g"],r["history"],r["cells"],r["max_uphill_volume_fraction"],r["max_opposing_strength"])
print("count",len(summary),"max strength",max(r["max_opposing_strength"] for r in summary))
