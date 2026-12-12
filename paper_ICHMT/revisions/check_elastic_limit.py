"""Compare both FE solvers on identical charge/rest grids, using first-paper inputs."""
from pathlib import Path
import sys,json
import numpy as np
out=Path(__file__).resolve().parent
paper=out.parents[1]
sys.path[:0]=[str(paper),str(paper)]
from finite_model import FiniteSphere,Parameters
from visco_model import ViscoSphere
job=json.loads((paper/"results/ml_scans/20261115T113144_138021Z_scan/cases/p00760_fb1_standard/job.json").read_text())
p=Parameters(**job["parameters"])
td=p.radius**2/p.diffusivity
a=FiniteSphere(32,p)
b=ViscoSphere(32,p,equilibrium_ratio=1.,relaxation_s=td)
err=np.zeros(3)
peaks=np.zeros(3)
for period,current in [(job["end_s"],job["current_A"]),(2*td,0.)]:
    elapsed=0.
    while period-elapsed>1e-9:
        dt=min(period-elapsed,period/160) if elapsed else job["dt_s"]
        for m in (a,b): m.step(dt,current)
        elapsed+=dt
        q=a.profile()
        v=b.profile()
        x=q["x_reference"].reshape(-1,3)
        eta=q["mu_over_RT"].reshape(-1,3)
        grad=(eta[:,2]-eta[:,0])/(x[:,2]-x[:,0])
        flux=-p.diffusivity*p.cmax/p.radius*q["theta"]/q["radial_stretch"]**2*np.repeat(grad,3)
        for k,(u,w) in enumerate([(q["theta"],v["theta"]),(np.r_[q["sigma_r_Pa"],q["sigma_t_Pa"]],np.r_[v["sigma_r_Pa"],v["sigma_t_Pa"]]),(flux,v["flux_total_mol_m2_s"])]):
            err[k]=max(err[k],max(abs(u-w)))
            peaks[k]=max(peaks[k],max(abs(u)))
result=dict(zip(["concentration","stress","flux"],(err/peaks).tolist()))
(out/"elastic_limit.json").write_text(json.dumps(result,indent=2))
assert max(result.values())<1e-5,result
