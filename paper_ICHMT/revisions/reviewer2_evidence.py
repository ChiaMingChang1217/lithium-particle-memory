"""Assemble Reviewer 2 evidence from the archived fluxes, nodal ranges and snapshots."""
import csv
from pathlib import Path
import numpy as np

out=Path(__file__).resolve().parent
analysis=out.parent/"analysis"
cases=out.parents[1]/"results/ml_scans/20261115T113144_138021Z_scan/cases"
def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
flux=read(analysis/"coupling_mechanism/flux_decomposition.csv")
print("Volume-weighted inward shares")
for stage in range(1,6):
    subset=[r for r in flux if int(r["feedback"])==1 and int(r["snapshot"])==stage]
    x=np.array([float(r["x"]) for r in subset])
    edges=np.linspace(0,1,len(x)+1)
    assert np.allclose(x,(edges[1:]+edges[:-1])/2)
    wt=np.diff(edges**3)
    def weighted(name):
        return sum(wt*np.array([-float(r[name]) for r in subset]))
    print(subset[0]["time_s"],100*weighted("N_mech_mol_m2_s")/weighted("N_total_mol_m2_s"))
quality=read(analysis/"quality_peaks_and_contrasts.csv")
print("worst mesh/time differences",*[100*max(float(r[k]) for r in quality) for k in ("contrast_relative_difference","peak_relative_difference")])
err=[]
for r in quality:
    for mesh in ("standard","refined"):
        tag=r["point_id"]+"_fb"+r["feedback"]+"_"+mesh
        with np.load(cases/tag/"profiles.npz") as data:
            interior=np.ptp(data["theta"][-1])
            samples=data["theta"][-1].reshape(-1,3)
            z=np.log(samples)
            half=(z[:,2]-z[:,0])/(2*np.sqrt(3/5))
            left=np.exp(z[:,1]-half)
            right=np.exp(z[:,1]+half)
            assert np.allclose(left[1:],right[:-1],rtol=1e-10)
            nodal=np.ptp(np.r_[left[0],right])
        assert np.isclose(interior,float(r["contrast_"+mesh]),rtol=1e-12)
        err.append((100*(1-interior/nodal),tag))
print("Interior versus nodal contrast decrease range (%)",min(err),max(err))
v=[float(r["reduction_percent"]) for r in read(out/"matched_time_801.csv")]
print("endpoint quartiles",np.percentile(v,[25,50,75]))

