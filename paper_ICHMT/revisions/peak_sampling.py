"""Replay archived accepted steps up to the stored peak; compare spatial samplers."""
import csv
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

out = Path(__file__).resolve().parent
paper = out.parents[1]
sys.path.insert(0, str(paper))
cases = paper / "results/ml_scans/20261115T113144_138021Z_scan/cases"


def replay(path):
    from dolfinx import fem
    from finite_model import FiniteSphere, Parameters

    job = json.loads((path / "job.json").read_text())
    result = json.loads((path / "result.json").read_text())
    model = FiniteSphere(job["cells"], Parameters(**job["parameters"]), job["feedback"])
    p = model.p
    # Only solve the archived accepted trajectory. Evaluate and validate the peak below.
    with gzip.open(path / "history.csv.gz", "rt") as stream:
        for row in csv.DictReader(stream):
            t = float(row["time_s"])
            if t:
                model.old.x.array[:] = model.state.x.array
                model.dt.value = float(row["dt_s"])*p.diffusivity/p.radius**2
                model.flux.value = job["current_A"]/(4*np.pi*p.radius*96485.33212*p.diffusivity*p.cmax)
                model.problem.solve()
                if model.problem.solver.getConvergedReason() <= 0:
                    raise RuntimeError(f"Peak replay failed at {t} s")
            if t == result["peak_time_s"]:
                break
        else:
            raise ValueError("Missing peak time")
    def sample(points):
        cells = np.arange(job["cells"], dtype=np.int32)
        pts = np.asarray(points).reshape(-1, 1)
        fields = [fem.Expression(expr, pts).eval(model.domain, cells).ravel()
                  for expr in [model.x, model.expressions["sigma_r_Pa"], model.expressions["sigma_t_Pa"]]]
        stresses = np.asarray(fields[1:])
        comp, idx = np.unravel_index(np.abs(stresses).argmax(), stresses.shape)
        return fields[0][idx], ["radial","hoop"][comp], stresses[comp, idx]
    x, comp, stress = sample([.1127016653792583,.5,.8872983346207417])
    if not np.isclose(abs(stress),result["peak_abs_stress_Pa"],rtol=1e-6):
        raise ValueError(f"Replay mismatch {path.name} {stress}")
    dense = sample((np.polynomial.legendre.leggauss(9)[0]+1)/2)
    return dict(case=path.name,time_s=t,x=x,component=comp,signed_stress_Pa=stress,
                nine_point_x=dense[0],nine_point_component=dense[1],nine_point_Pa=dense[2])


if __name__ == "__main__":
    paths = sorted(cases.glob("*_refined"))
    paths += [p.with_name(p.name.replace("_refined","_standard")) for p in paths]
    paths += list(cases.glob("p00760_*_standard"))
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(replay, sorted(set(paths))))
    with (out/"peak_sampling.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

