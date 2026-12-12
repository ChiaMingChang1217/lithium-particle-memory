"""Matched charge histories and frozen-concentration memory exchanges at De=1, g=0.5."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from dolfinx import fem

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parents[1]))
from visco_model import Parameters, ViscoSphere

parser = argparse.ArgumentParser()
parser.add_argument("cells", type=int)
parser.add_argument("steps", type=int)
parser.add_argument("--de", type=float, default=1.)
parser.add_argument("--g", type=float, default=0.5)
parser.add_argument("--natural", action="store_true")
parser.add_argument("--map", action="store_true", help="Three memory donors at a fixed constant-current concentration profile")
parser.add_argument("--horizon",type=int,default=2)
parser.add_argument("--rate",type=float,default=1.)
parser.add_argument("--budget",action="store_true")
args = parser.parse_args()
job = json.loads((out.parents[1] / "results/ml_scans/20261115T113144_138021Z_scan/cases/p00760_fb1_standard/job.json").read_text())
p = Parameters(**job["parameters"])
td = p.radius**2/p.diffusivity
m = ViscoSphere(args.cells, p, equilibrium_ratio=args.g, relaxation_s=args.de*td)
current = job["current_A"]
scale = current/(4*np.pi*p.radius**2*96485.33212)
mean = fem.Constant(m.domain, float(p.theta0))
variance = fem.form(3*(m.theta-mean)**2*m.x**2*m.dx)
maps = [m.V.sub(k).collapse()[1] for k in (1,3,4)]
histories = {"constant": (1.,1.), "fast_slow": (1.5,.5), "slow_fast": (.5,1.5)}
charged = {}
for name, rates in histories.items():
    m.set_uniform(p.theta0)
    for rate in rates:
        elapsed = 0.
        half = job["end_s"]/(2*args.rate)
        while half-elapsed > 1e-9:
            dt = min(2*half/args.steps, half-elapsed)
            if elapsed == 0:
                dt = min(dt, job["dt_s"])
            while True:
                try:
                    m.step(dt, rate*args.rate*current)
                    break
                except RuntimeError:
                    dt /= 2
                    if dt < job["min_dt_s"]:
                        raise
            elapsed += dt
    charged[name] = m.state.x.array.copy()

rows = []
for recipient, base in charged.items():
    if args.map and recipient != "constant":
        continue
    for donor, memory in charged.items():
        if args.natural and recipient != donor:
            continue
        m.state.x.array[:] = base
        for indices in maps[1:]:
            m.state.x.array[indices] = memory[indices]
        m.old.x.array[:] = m.state.x.array
        m.dt.value = 0.
        m.flux.value = 0.
        m.problem.solve()
        assert m.problem.solver.getConvergedReason() > 0
        assert np.allclose(m.state.x.array[maps[0]],base[maps[0]],atol=1e-10,rtol=0)
        for indices in maps[1:]:
            assert np.allclose(m.state.x.array[indices],memory[indices],atol=1e-10,rtol=0)
        rest_times = np.arange(args.steps*args.horizon//2+1)*2*td/args.steps
        if args.budget:
            split = args.steps//4
            rest_times = np.r_[np.linspace(0,rest_times[split],16*split+1),rest_times[split+1:]]
        previous_theta = None
        for i,time_s in enumerate(rest_times):
            metrics = m.metrics() if i == 0 else m.step(float(time_s-rest_times[i-1]),0.)
            mean.value = metrics["mean_theta"]
            assert abs(mean.value-.2001) < job["mass_tolerance"]
            prof = m.profile()
            total = prof["flux_total_mol_m2_s"]/scale
            mix = prof["flux_mixing_mol_m2_s"]/scale
            strength = np.where(total*mix < 0, np.minimum(abs(total),abs(mix)),0.)
            weights = prof["x_reference"]**2*np.tile([5/18,4/9,5/18], args.cells)
            rates = {}
            if args.budget:
                centered = prof["theta"]-mean.value
                rates["squared_increment"] = 0. if previous_theta is None else float(3/args.cells*(weights @ ((centered-previous_theta)**2)))
                previous_theta = centered.copy()
            if args.map:
                theta_x = -prof["flux_mixing_mol_m2_s"]*p.radius*prof["radial_stretch"]**2/(p.diffusivity*p.cmax)
                # Gauss integration of the continuous variance identity on the discrete fields.
                quadrature = weights/args.cells
                for key, flux in (("mix", "flux_mixing_mol_m2_s"), ("mechanical", "flux_mechanical_mol_m2_s")):
                    integrand = 6*theta_x*prof[flux]/(p.radius*p.cmax)
                    rates[key+"_rate_s_inv"] = float(quadrature @ integrand)
                    rates[key+"_unit_stretch_rate_s_inv"] = float(quadrature @ (integrand*prof["radial_stretch"]**2))
            rows.append(dict(**rates,recipient=recipient,donor=donor,time_s=time_s,
                mean=float(mean.value),variance=float(fem.assemble_scalar(variance)),
                diffusion_entropy_W_K=metrics["diffusion_dissipation_W"]/p.temperature,
                viscous_entropy_W_K=metrics["viscous_dissipation_W"]/p.temperature,
                min_local_diff_entropy_W_m3_K=float(np.min((prof["flux_total_mol_m2_s"]**2)*8.314462618*prof["radial_stretch"]**2/(p.diffusivity*p.cmax*prof["theta"]))),
                energy_J=metrics["energy_J"],max_opposing=float(max(strength)),
                uphill_1e8=np.average(strength>1e-8,weights=weights),
                uphill_1e6=np.average(strength>1e-6,weights=weights),
                uphill_1e4=np.average(strength>1e-4,weights=weights)))
prefix = f"scan_de{args.de:g}_g{args.g:g}" if args.natural else ("memory" if (args.de,args.g)==(1.,.5) else f"memory_de{args.de:g}_g{args.g:g}")
if args.map:
    out = out/"memory_map"
    out.mkdir(exist_ok=True)
    prefix = f"map_de{args.de:g}_g{args.g:g}"
if args.horizon != 2 or args.rate != 1 or args.budget:
    out = out.parent/"mechanics_checks"
    out.mkdir(exist_ok=True)
    prefix += f"_T{args.horizon}_rate{args.rate:g}_budget{int(args.budget)}"
with (out/f"{prefix}_n{args.cells}_s{args.steps}.csv").open("w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)







