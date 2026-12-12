"""Export grouped supervised-learning tables; no fitting or test-set tuning."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

def write_csv(path,rows):
    if not rows:
        path.unlink(missing_ok=True)
        return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def quality(out,design):
    rows=[]; complete=True
    for point in design['quality_point_ids']:
        for fb in (0,1):
            pair=[]
            for fidelity in ('standard','refined'):
                path=out/'cases'/f'{point}_fb{fb}_{fidelity}'/'result.json'
                pair.append(json.loads(path.read_text()) if path.exists() else None)
            if any(r is None for r in pair): complete=False;continue
            if any(r['status']!='COMPLETED' for r in pair):
                rows.append(dict(point_id=point,feedback=fb,passed=False,error='Incomplete/failed solver case'));continue
            a,b=pair
            err=abs(a['peak_abs_stress_Pa']-b['peak_abs_stress_Pa'])/max(abs(b['peak_abs_stress_Pa']),1.)
            rows.append(dict(point_id=point,feedback=fb,passed=err<design['config']['quality_relative_tolerance'],
                peak_relative_difference=err,peak_time_difference_s=abs(a['peak_time_s']-b['peak_time_s']),
                standard_rejected_steps=a['rejected_steps'],refined_rejected_steps=b['rejected_steps']))
            if a['rejected_steps'] or b['rejected_steps']: rows[-1]['passed']=False
    status='PENDING' if not complete else ('PASS' if all(r['passed'] for r in rows) else 'FAIL')
    result=dict(status=status,criterion='Combined mesh x2 and timestep /2; peak difference <1%; no rejected steps',comparisons=rows)
    return result

def export(directory,plots=True):
    out=Path(directory); design=json.loads((out/'design.json').read_text())
    dest=out/'dataset';dest.mkdir(exist_ok=True)
    qa=quality(out,design); (out/'quality_review.json').write_text(json.dumps(qa,indent=2))
    rows=[]; curves=[]; counts={}; jobs={j['job_id']:j for j in design['jobs']}
    for job in design['jobs']:
        case=out/'cases'/job['job_id']; path=case/'result.json'
        if not path.exists(): continue
        result=json.loads(path.read_text());counts[result['status']]=counts.get(result['status'],0)+1
        p=job['parameters']
        features=dict(job_id=job['job_id'],point_id=job['point_id'],split=job['split'],stage=job['stage'],
            fidelity=job['fidelity'],feedback=int(job['feedback']),radius_m=p['radius'],
            mean_theta_rate_s_inv=job['mean_theta_rate_s_inv'],young_Pa=p['young'],omega_m3_mol=p['omega'],
            alpha=p['omega']*p['cmax'],gamma=p['young']/(8.314462618*p['temperature']*p['cmax']),
            diffusion_loading=job['mean_theta_rate_s_inv']*p['radius']**2/p['diffusivity'],
            radius_factor=job['radius_factor'],rate_factor=job['rate_factor'],
            young_factor=job['young_factor'],omega_factor=job['omega_factor'],
            current_A=job['current_A'],cells=job['cells'],dt_s=job['dt_s'],end_s=job['end_s'])
        eligible=qa['status']=='PASS' and result['status']=='COMPLETED' and job['fidelity']=='standard' and not design['smoke']
        row={**features,**result,'design_quality_status':qa['status'],'eligible_window_peak':eligible}
        rows.append(row)
        if eligible and (case/'curve.csv').exists():
            with (case/'curve.csv').open() as f:
                curves.extend({**features,**r,'interpolated_charge_grid':True} for r in csv.DictReader(f))
    write_csv(dest/'all_results.csv',rows)
    for split in ('train','validation','test','surface_grid','boundary'):
        write_csv(dest/f'{split}.csv',[r for r in rows if r['eligible_window_peak'] and r['split']==split])
    write_csv(dest/'curves.csv',curves)
    pairs=[]
    indexed={r['job_id']:r for r in rows}
    for point in design['points']:
        a=indexed.get(point['point_id']+'_fb0_standard');b=indexed.get(point['point_id']+'_fb1_standard')
        if a and b and a['eligible_window_peak'] and b['eligible_window_peak']:
            pairs.append(dict(**point,peak_off_Pa=a['peak_abs_stress_Pa'],peak_on_Pa=b['peak_abs_stress_Pa'],
                window_peak_reduction=1-b['peak_abs_stress_Pa']/a['peak_abs_stress_Pa'],
                either_peak_at_endpoint=a['peak_at_endpoint'] or b['peak_at_endpoint']))
    write_csv(dest/'paired_feedback.csv',pairs)
    report=dict(planned_jobs=len(design['jobs']),finished_by_status=counts,quality_status=qa['status'],
        eligible_standard_runs=sum(r['eligible_window_peak'] for r in rows),eligible_parameter_pairs=len(pairs),
        curve_rows=len(curves),independent_parameter_points=len({r['point_id'] for r in rows if r['eligible_window_peak']}),
        note='Time rows and paired feedback/fidelity runs are not independent parameter samples. Split by point_id.')
    (dest/'summary.json').write_text(json.dumps(report,indent=2))
    (dest/'README.md').write_text('# ML dataset\n\n'+json.dumps(report,indent=2)+
        '\n\nTrain/validation/test point IDs were assigned before simulation. Fit preprocessing on train only. '
        'Do not mix surface_grid, boundary, or refined QA cases into random train/test splits. '
        'The target is the maximum within the prescribed insertion window, not a failure stress or full-cycle peak. '
        'A passed design QA does not prove every row converged. This is a surrogate for an assumed elastic model, not experimental material data.\n')
    if plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for split in ('train','validation','test'):
            pp=[p for p in design['points'] if p['split']==split]
            axes[0].scatter([p['radius_factor'] for p in pp],[p['rate_factor'] for p in pp],s=5,alpha=.4,label=split)
            axes[1].scatter([p['young_factor'] for p in pp],[p['omega_factor'] for p in pp],s=5,alpha=.4)
        axes[0].set(xscale='log',yscale='log',xlabel='Radius / baseline',ylabel='Insertion rate / baseline')
        axes[1].set(xlabel='E / baseline',ylabel='Omega / baseline');axes[0].legend(fontsize=8)
        fig.tight_layout()
        for ext in ('png','svg'):fig.savefig(dest/f'design_coverage.{ext}',dpi=300)
        plt.close(fig)
        grid=[p for p in pairs if p['split']=='surface_grid']
        if len(grid)==design['config']['grid_side']**2:
            rs=sorted({p['radius_factor'] for p in grid}); rates=sorted({p['rate_factor'] for p in grid})
            fig,axes=plt.subplots(1,3,figsize=(13,4))
            for ax,key,scale,title in zip(axes,['peak_off_Pa','peak_on_Pa','window_peak_reduction'],[1e-6,1e-6,100],['Feedback off (MPa)','Feedback on (MPa)','Reduction (%)']):
                z=np.array([[next(p[key]*scale for p in grid if p['radius_factor']==r and p['rate_factor']==v) for r in rs] for v in rates])
                im=ax.pcolormesh(rs,rates,z,shading='auto');fig.colorbar(im,ax=ax)
                ax.set(title=title,xlabel='Radius / baseline',ylabel='Insertion rate / baseline',xscale='log',yscale='log')
            fig.suptitle('Direct FEM grid at baseline E and Omega; window maxima, not an ML fit')
            fig.tight_layout()
            for ext in ('png','svg'):fig.savefig(dest/f'fem_surface_grid.{ext}',dpi=300)
            plt.close(fig)
    (dest/'sha256.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in dest.iterdir() if p.is_file() and p.name!='sha256.json'},indent=2))
    return report
