"""Charge/rest screen using the archived first-paper baseline and the existing sphere solver."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from dolfinx import fem

folder = Path(__file__).resolve().parent
root = folder.parents[1]
sys.path.insert(0, str(root))
from visco_model import Parameters, ViscoSphere

parser = argparse.ArgumentParser()
parser.add_argument("--cells", type=int, default=24)
parser.add_argument("--steps", type=int, default=80)
args = parser.parse_args()
jobfile = root / "results/ml_scans/20261115T113144_138021Z_scan/cases/p00760_fb1_standard/job.json"
job = json.loads(jobfile.read_text())
p = Parameters(**job["parameters"])
td = p.radius**2 / p.diffusivity
records = []
for g in (1., 0.5):
    model = ViscoSphere(args.cells, p, equilibrium_ratio=g, relaxation_s=td)
    mean_field = fem.Constant(model.domain, float(p.theta0))
    variance_form = fem.form(3*(model.theta-mean_field)**2*model.x**2*model.dx)
    for phase, duration, current in (("charge", job["end_s"], job["current_A"]), ("rest", 2*td, 0.)):
        elapsed = 0.
        nominal = duration / args.steps
        step = min(nominal, job["dt_s"])
        while elapsed < duration - 1e-9:
            dt = min(step, duration - elapsed)
            try:
                m = model.step(dt, current)
            except RuntimeError:
                if dt < 0.01:
                    raise
                step = dt/2
                continue
            elapsed += dt
            prof = model.profile()
            # Mixing flux has the opposite sign to the concentration gradient.
            total = prof["flux_total_mol_m2_s"]
            mixing = prof["flux_mixing_mol_m2_s"]
            scale = abs(job["current_A"])/(4*np.pi*p.radius**2*96485.33212)
            both = (np.abs(total)>1e-6*scale) & (np.abs(mixing)>1e-6*scale)
            uphill = both & (total*mixing < 0)
            x = prof["x_reference"]
            weights = x*x*np.tile([5/18,4/9,5/18], args.cells)
            mean_field.value = m["mean_theta"]
            opposing = total*mixing < 0
            amplitude = np.minimum(np.abs(total), np.abs(mixing))/scale
            records.append(dict(g=g,phase=phase,phase_time_s=elapsed,mean=m["mean_theta"],
                variance=float(fem.assemble_scalar(variance_form)), max_opposing_relative_flux=float(np.max(amplitude, where=opposing, initial=0.)), diffusion_dissipation_W=m["diffusion_dissipation_W"], viscous_dissipation_W=m["viscous_dissipation_W"],energy_J=m["energy_J"],
                uphill_volume_fraction=np.average(uphill,weights=weights)))
            step = min(2*dt,nominal)
path = folder / f"pilot_n{args.cells}_s{args.steps}.csv"
with path.open("w", newline="") as stream:
    writer = csv.DictWriter(stream,fieldnames=records[0])
    writer.writeheader()
    writer.writerows(records)

