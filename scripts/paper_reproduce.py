"""Read-only verification of archived cases and frozen surrogate predictions.
Writes only paper_ICHMT/analysis/reproduction_check.json. No fitting or FEM runs.
"""
import sys,json,hashlib,csv
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.paper_surrogates import load,predict,NAMES
P=ROOT/'paper_ICHMT';RUN=ROOT/'results/ml_scans/20261115T113144_138021Z_scan'
design=json.loads((RUN/'design.json').read_text());verified=0
for j in design['jobs']:
    case=RUN/'cases'/j['job_id'];r=json.loads((case/'result.json').read_text())
    assert r['status']=='COMPLETED',j['job_id']
    for name,h in json.loads((case/'sha256.json').read_text()).items():
        assert hashlib.sha256((case/name).read_bytes()).hexdigest()==h,(j['job_id'],name)
        verified+=1
rows=load();byid={r['point_id']:r for r in rows}
with (P/'ml/predictions.csv').open() as f:saved=list(csv.DictReader(f))
maxdiff=0
for model in sorted({r['model'] for r in saved}):
    records=[r for r in saved if r['model']==model];m=np.load(P/f'ml/{model}.npz')
    yp=predict(m,[byid[r['point_id']] for r in records])
    old=np.array([[float(r[k+'_pred']) for k in NAMES] for r in records])
    err=float(np.max(np.abs(yp-old)/np.maximum(np.abs(old),1e-15)));maxdiff=max(maxdiff,err)
    assert err<1e-8,(model,err)
audit=json.loads((P/'verification/half_step/comparison.json').read_text());assert audit['passed']
report=dict(passed=True,completed_jobs=len(design['jobs']),independent_points=len(rows),verified_case_files=verified,maximum_frozen_prediction_relative_difference=maxdiff,half_step_passed=audit['passed'])
(P/'analysis/reproduction_check.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
