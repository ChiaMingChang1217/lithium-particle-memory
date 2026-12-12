"""One isolated serial FEM case, invoked by ml_scan.py."""
import csv
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from finite_model import FiniteSphere
from model import Parameters

class RecordedSphere(FiniteSphere):
    def profile(self):
        self.last_profile=super().profile()
        return self.last_profile
    def metrics(self):
        m=super().metrics(); p=self.last_profile
        sr,st=p['sigma_r_Pa'],p['sigma_t_Pa']
        m.update(max_tensile_principal_Pa=float(max(0.,max(sr),max(st))),
                 max_compressive_principal_Pa=float(max(0.,-min(sr),-min(st))),
                 max_von_mises_Pa=float(max(abs(sr-st))),
                 theta_radial_range=float(max(p['theta'])-min(p['theta'])))
        return m

def main(directory,job_id):
    out=Path(directory); manifest=json.loads((out/'design.json').read_text())
    job=next(j for j in manifest['jobs'] if j['job_id']==job_id)
    dest=out/'cases'/job_id; dest.mkdir(parents=True,exist_ok=True)
    (dest/'job.json').write_text(json.dumps(job,indent=2))
    start=time.monotonic(); rows=[]; profiles=[]; rejected=[]; status='FAILED'; error=None
    try:
        s=RecordedSphere(job['cells'],Parameters(**job['parameters']),job['feedback'])
        m=s.metrics(); initial=m['mean_theta']; t=0.
        rows.append(dict(time_s=0.,dt_s=0.,mass_balance_error=0.,**m))
        def snapshot():
            profiles.append(dict(time_s=t,mean_theta=m['mean_theta'],**{k:v.copy() for k,v in s.last_profile.items()}))
        snapshot(); next_profile=1
        while t<job['end_s']-1e-8:
            dt=min(job['dt_s'],job['end_s']-t)
            while True:
                try:
                    m=s.step(dt,job['current_A']*job['insertion_efficiency']);break
                except RuntimeError as exc:
                    rejected.append(dict(time_s=t,dt_s=dt,error=str(exc)))
                    dt/=2
                    if dt<job['min_dt_s']: raise
            t+=dt
            err=m['mean_theta']-initial-job['mean_theta_rate_s_inv']*t
            rows.append(dict(time_s=t,dt_s=dt,mass_balance_error=err,**m))
            if abs(err)>job['mass_tolerance']: raise RuntimeError('Charge balance exceeds tolerance')
            if t>=next_profile*job['end_s']/5-1e-8:
                snapshot();next_profile+=1
            if len(rows)%100==0:
                (dest/'progress.json').write_text(json.dumps(dict(time_s=t,end_s=job['end_s'],steps=len(rows)-1)))
        status='COMPLETED'
    except Exception as exc:
        error=repr(exc)
    finally:
        if rows:
            with gzip.open(dest/'history.csv.gz','wt',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            peak=max(rows,key=lambda r:r['max_abs_stress_Pa'])
            result=dict(status=status,error=error,job_id=job_id,point_id=job['point_id'],
                elapsed_s=time.monotonic()-start,accepted_steps=len(rows)-1,rejected_steps=len(rejected),
                actual_end_s=rows[-1]['time_s'],peak_abs_stress_Pa=peak['max_abs_stress_Pa'],
                peak_time_s=peak['time_s'],peak_at_endpoint=peak is rows[-1],
                final_to_peak_stress_ratio=rows[-1]['max_abs_stress_Pa']/max(peak['max_abs_stress_Pa'],1e-30),
                peak_tensile_Pa=max(r['max_tensile_principal_Pa'] for r in rows),
                peak_compressive_Pa=max(r['max_compressive_principal_Pa'] for r in rows),
                peak_von_mises_Pa=max(r['max_von_mises_Pa'] for r in rows),
                final_volume_ratio=rows[-1]['volume_ratio'],final_mean_theta=rows[-1]['mean_theta'],
                max_charge_error=max(abs(r['mass_balance_error']) for r in rows),
                min_J=min(r['min_J'] for r in rows),max_theta=max(r['max_theta'] for r in rows),
                numerical_quality='PENDING_DESIGN_QA',experimental_validation='NOT_VALIDATED')
            if status=='COMPLETED':
                curves=[]
                for target in np.linspace(0,job['end_s'],21):
                    curves.append(dict(time_s=float(target),mean_theta_target=initial+job['mean_theta_rate_s_inv']*target,
                        **{k:float(np.interp(target,[r['time_s'] for r in rows],[r[k] for r in rows]))
                           for k in ('max_abs_stress_Pa','max_tensile_principal_Pa','max_compressive_principal_Pa','max_von_mises_Pa','volume_ratio','theta_radial_range')}))
                with (dest/'curve.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(curves[0]));w.writeheader();w.writerows(curves)
        else: result=dict(status=status,error=error,job_id=job_id,point_id=job['point_id'],elapsed_s=time.monotonic()-start)
        if profiles:
            np.savez_compressed(dest/'profiles.npz',**{k:np.asarray([p[k] for p in profiles]) for k in profiles[0]})
        (dest/'rejected_steps.json').write_text(json.dumps(rejected))
        temporary=dest/'result.tmp'
        temporary.write_text(json.dumps(result,indent=2));temporary.replace(dest/'result.json')
        (dest/'sha256.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest()
            for p in dest.iterdir() if p.is_file() and p.name not in ('sha256.json','worker.log')},indent=2))
    return 0 if status=='COMPLETED' else 1

if __name__=='__main__': raise SystemExit(main(*sys.argv[1:]))
