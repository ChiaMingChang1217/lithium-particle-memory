"""Fixed, reproducible grouped LHS design; no FEM execution on import."""
import csv
import hashlib
import itertools
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scipy.stats import qmc

ROOT=Path(__file__).resolve().parents[1]
SOURCES=['finite_model.py','model.py','scripts/ml_design.py','scripts/ml_worker.py',
         'scripts/ml_scan.py','scripts/ml_export.py','configs/ml_scan.json','configs/finite.json',
         'Run-MLScan.ps1','reports/ML_SCAN_DESIGN.md']

def create(smoke=False):
    cfg=json.loads((ROOT/'configs/ml_scan.json').read_text())
    base=json.loads((ROOT/'configs/finite.json').read_text())
    keys=list(cfg['bounds']); bounds=np.array([cfg['bounds'][k] for k in keys])
    points=[]
    def add(values,split,stage):
        point=dict(zip(keys,map(float,values)))
        points.append(dict(point_id=f'p{len(points):05d}',split=split,stage=stage,**point))
    for vals in itertools.product(*[list(b) for b in bounds]): add(vals,'boundary','quality')
    for block,counts in enumerate((cfg['core_counts'],cfg['extension_counts'])):
        for offset,(split,n) in enumerate(counts.items()):
            sampler=qmc.LatinHypercube(d=4,seed=cfg['seed']+block*100+offset)
            u=sampler.random(n)
            values=bounds[:,0]+u*(bounds[:,1]-bounds[:,0])
            values[:,:2]=np.exp(np.log(bounds[:2,0])+u[:,:2]*np.log(bounds[:2,1]/bounds[:2,0]))
            for v in values: add(v,split,'core' if block==0 else 'extension')
    for r in np.geomspace(*cfg['bounds']['radius_factor'],cfg['grid_side']):
        for rate in np.geomspace(*cfg['bounds']['rate_factor'],cfg['grid_side']):
            add([r,rate,1.,1.],'surface_grid','surface_grid')
    rng=np.random.default_rng(cfg['seed'])
    candidates=[p['point_id'] for p in points if p['stage']=='core' and p['split']=='train']
    quality=set(p['point_id'] for p in points if p['split']=='boundary')
    quality.update(rng.choice(candidates,size=cfg['quality_random_train_points'],replace=False).tolist())
    if smoke:
        points=[dict(point_id='p00000',split='train',stage='core',radius_factor=1.,rate_factor=1.,young_factor=1.,omega_factor=1.)]
        quality={'p00000'}
    jobs=[]
    for point in points:
        params={**base['parameters']}
        params.update(radius=params['radius']*point['radius_factor'],
                      young=params['young']*point['young_factor'],omega=params['omega']*point['omega_factor'])
        current=base['current_A']*point['radius_factor']**3*point['rate_factor']
        rate=current*base['insertion_efficiency']/(96485.33212*params['cmax']*4*np.pi*params['radius']**3/3)
        end=cfg['mean_theta_increment']/rate
        dt_cap=min(cfg['reference_dt_s']/max(1.,point['rate_factor']/2),
                   params['radius']**2/params['diffusivity']/cfg['diffusion_step_divisor'])
        dt=end/np.ceil(end/dt_cap)
        if smoke: end,dt=2.,.05
        for fidelity in (['standard','refined'] if point['point_id'] in quality else ['standard']):
            for fb in (False,True):
                jobs.append(dict(**point,job_id=f"{point['point_id']}_fb{int(fb)}_{fidelity}",
                    feedback=fb,fidelity=fidelity,quality_point=point['point_id'] in quality,
                    parameters=params,current_A=current,insertion_efficiency=base['insertion_efficiency'],
                    mean_theta_rate_s_inv=rate,end_s=end,dt_s=dt/(2 if fidelity=='refined' else 1),
                    cells=cfg['cells']*(2 if fidelity=='refined' else 1),
                    min_dt_s=base['min_dt_s'],mass_tolerance=cfg['mass_absolute_tolerance']))
    # Refined/check jobs first, balanced core ordering next, then grid and extension.
    def priority(job):
        if job['quality_point']: return 0
        return {'core':1,'surface_grid':2,'extension':3}[job['stage']]
    rng.shuffle(jobs); jobs.sort(key=priority)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out=ROOT/'results/ml_scans'/(stamp+('_smoke' if smoke else '_scan'))
    out.mkdir(parents=True)
    for src in SOURCES:
        dest=out/'inputs'/src; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(ROOT/src,dest)
    hashes={str(p.relative_to(out/'inputs')):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (out/'inputs').rglob('*') if p.is_file()}
    (out/'input_hashes.json').write_text(json.dumps(hashes,indent=2))
    manifest=dict(schema_version=1,smoke=smoke,created_utc=datetime.now(timezone.utc).isoformat(),
        config=cfg,base=base,points=points,jobs=jobs,quality_point_ids=sorted(quality))
    (out/'design.json').write_text(json.dumps(manifest,indent=2))
    (out/'design_sha256.txt').write_text(hashlib.sha256((out/'design.json').read_bytes()).hexdigest())
    with (out/'design_points.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(points[0]));writer.writeheader();writer.writerows(points)
    return out

if __name__=='__main__': print(create())
