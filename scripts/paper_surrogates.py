"""Predefined grouped train/validation selection, followed by one test evaluation.
NumPy/SciPy kernel ridge and quadratic regression; no external ML dependency.
"""
import argparse,csv,hashlib,json,time,platform
from pathlib import Path
import numpy as np
import scipy
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'results/ml_scans/20261115T113144_138021Z_scan'
OUT=ROOT/'paper_ICHMT/ml';OUT.mkdir(parents=True,exist_ok=True)
NAMES=['peak_off_MPa','peak_on_MPa','contrast_off','contrast_on']
def writecsv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load():
    d=json.loads((RUN/'design.json').read_text());jj={j['job_id']:j for j in d['jobs']};rows=[]
    for p in d['points']:
        vals=[]
        for fb in (0,1):
            case=RUN/'cases'/f"{p['point_id']}_fb{fb}_standard"
            r=json.loads((case/'result.json').read_text());assert r['status']=='COMPLETED'
            f=np.load(case/'profiles.npz');theta=f['theta'][-1]
            vals.append((r['peak_abs_stress_Pa']/1e6,float(np.ptp(theta))))
        j=jj[p['point_id']+'_fb0_standard'];par=j['parameters']
        rows.append(dict(**p,E_MPa=par['young']/1e6,alpha=par['omega']*par['cmax'],
            gamma=par['young']/(8.314462618*par['temperature']*par['cmax']),
            beta=j['mean_theta_rate_s_inv']*par['radius']**2/par['diffusivity'],
            **dict(zip(NAMES,[vals[0][0],vals[1][0],vals[0][1],vals[1][1]]))))
    return rows
def inputs(rows,kind):
    keys=['radius_factor','rate_factor','young_factor','omega_factor'] if kind=='raw' else ['beta','alpha','gamma']
    return np.log(np.array([[r[k] for k in keys] for r in rows]))
def targets(rows):
    y=np.array([[r[k] for k in NAMES] for r in rows]);return y
def scales(rows):return np.array([[r['E_MPa'],r['E_MPa'],1,1] for r in rows])
def poly(x):
    return np.column_stack([np.ones(len(x)),x]+[x[:,i]*x[:,j] for i in range(x.shape[1]) for j in range(i,x.shape[1])])
def predict(m,rows):
    x=(inputs(rows,str(m['features']))-m['xm'])/m['xs']
    A=poly(x) if str(m['kind'])=='quadratic' else np.exp(-cdist(x,m['train_x'],'sqeuclidean')/(2*float(m['length'])**2))
    z=(A@m['coef'])*m['ys']+m['ym']
    return np.exp(z)*scales(rows)
def fit(rows,kind,features,length=1.,ridge=0.):
    x=inputs(rows,features);xm=x.mean(0);xs=x.std(0);x=(x-xm)/xs
    y=np.log(targets(rows)/scales(rows));ym=y.mean(0);ys=y.std(0);y=(y-ym)/ys
    if kind=='quadratic':coef=np.linalg.lstsq(poly(x),y,rcond=None)[0]
    else:
        K=np.exp(-cdist(x,x,'sqeuclidean')/(2*length**2));K.flat[::len(x)+1]+=ridge
        coef=cho_solve(cho_factor(K,lower=True),y)
    return dict(kind=kind,features=features,length=length,ridge=ridge,xm=xm,xs=xs,ym=ym,ys=ys,coef=coef,train_x=x)
def sanity():
    rng=np.random.default_rng(7);x=rng.normal(size=(40,3));coef=rng.normal(size=(10,4));y=poly(x)@coef
    assert np.max(abs(poly(x)@np.linalg.lstsq(poly(x),y,rcond=None)[0]-y))<1e-11
    K=np.exp(-cdist(x,x,'sqeuclidean')/2)+1e-6*np.eye(len(x));b=rng.normal(size=(40,4))
    assert np.max(abs(K@cho_solve(cho_factor(K,lower=True),b)-b))<1e-9
def select():
    assert not (OUT/'test_metrics.json').exists(),'Do not tune after test evaluation'
    sanity();rows=load();train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='validation']
    protocol=dict(train_points=512,validation_points=64,test_points=128,
        targets=NAMES,feature_sets=['raw','dimensionless'],target_transform='ln(stress/E), ln(final concentration contrast)',
        lengths=[.5,1.,2.,4.],ridges=[1e-10,1e-8,1e-6],selection='minimum validation RMSE in training-standardized transformed targets, averaged over four outputs',
        test_policy='Frozen selection before evaluation; no refit on validation; evaluate test once',seed=20261117,
        software=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__))
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    validation=[];selected={}
    for features in protocol['feature_sets']:
        for kind in ['quadratic','rbf_krr']:
            best=None
            candidates=[(1.,0.)] if kind=='quadratic' else [(l,a) for l in protocol['lengths'] for a in protocol['ridges']]
            for length,ridge in candidates:
                start=time.perf_counter();m=fit(train,kind,features,length,ridge);elapsed=time.perf_counter()-start
                yp=predict(m,val);error=(np.log(yp/targets(val)))/m['ys'];score=float(np.sqrt(np.mean(error**2)))
                rec=dict(model=kind+'_'+features,length=length,ridge=ridge,validation_score=score,training_s=elapsed)
                validation.append(rec)
                if best is None or score<best[0]:best=(score,m,rec)
            name=kind+'_'+features;np.savez_compressed(OUT/(name+'.npz'),**best[1]);selected[name]=best[2]
            print(name,best[2],flush=True)
    winner=min(selected,key=lambda k:selected[k]['validation_score'])
    selected['primary_model']=winner
    (OUT/'selection.json').write_text(json.dumps(selected,indent=2));writecsv(OUT/'validation_candidates.csv',validation)
    writecsv(OUT/'training_labels.csv',train);writecsv(OUT/'validation_labels.csv',val)
    (OUT/'selection_sha256.txt').write_text(hashlib.sha256((OUT/'selection.json').read_bytes()).hexdigest())
def evaluate():
    assert not (OUT/'test_metrics.json').exists(),'Test results already exist; do not overwrite'
    sel=json.loads((OUT/'selection.json').read_text());assert hashlib.sha256((OUT/'selection.json').read_bytes()).hexdigest()==(OUT/'selection_sha256.txt').read_text()
    rows=load();train=[r for r in rows if r['split']=='train'];test=[r for r in rows if r['split']=='test'];ytrain=targets(train)
    metrics=[];allpred=[];predictions={};rng=np.random.default_rng(20261117);boot=rng.integers(0,len(test),(2000,len(test)))
    for name in sel:
        if name=='primary_model':continue
        m=dict(np.load(OUT/(name+'.npz')))
        for split in ['test','boundary','surface_grid']:
            subset=[r for r in rows if r['split']==split];y=targets(subset);yp=predict(m,subset)
            if split=='test':predictions[name]=yp
            for k,target in enumerate(NAMES):
                e=yp[:,k]-y[:,k];den=np.ptp(ytrain[:,k]);rmse=float(np.sqrt(np.mean(e**2)))
                rec=dict(model=name,split=split,target=target,MAE=float(np.mean(abs(e))),RMSE=rmse,
                    NRMSE_train_range_percent=100*rmse/den,R2=float(1-np.sum(e**2)/np.sum((y[:,k]-y[:,k].mean())**2)),
                    median_relative_error_percent=float(np.median(abs(e)/y[:,k])*100),
                    p95_relative_error_percent=float(np.percentile(abs(e)/y[:,k],95)*100),max_relative_error_percent=float(np.max(abs(e)/y[:,k])*100))
                if split=='test':
                    ci=np.percentile(np.sqrt(np.mean(e[boot]**2,axis=1))/den*100,[2.5,97.5]);rec.update(NRMSE_CI_low=ci[0],NRMSE_CI_high=ci[1])
                metrics.append(rec)
            true_red=100*(1-y[:,1]/y[:,0]);pred_red=100*(1-yp[:,1]/yp[:,0])
            metrics.append(dict(model=name,split=split,target='peak_reduction_percentage_points',MAE=float(np.mean(abs(true_red-pred_red))),RMSE=float(np.sqrt(np.mean((true_red-pred_red)**2)))))
            for i,r in enumerate(subset):allpred.append(dict(model=name,split=split,point_id=r['point_id'],**{f'{k}_FEM':y[i,n] for n,k in enumerate(NAMES)},**{f'{k}_pred':yp[i,n] for n,k in enumerate(NAMES)}))
    primary=sel['primary_model'];m=dict(np.load(OUT/(primary+'.npz')));predict(m,test)
    timing=[]
    for _ in range(50):
        start=time.perf_counter();predict(m,test);timing.append((time.perf_counter()-start)/len(test))
    y=targets(test);yp=predictions[primary]
    fig,axes=plt.subplots(2,2,figsize=(9,8),layout='constrained')
    for k,ax in enumerate(axes.flat):
        ax.scatter(y[:,k],yp[:,k],s=12,alpha=.65);lo=min(y[:,k].min(),yp[:,k].min());hi=max(y[:,k].max(),yp[:,k].max());ax.plot([lo,hi],[lo,hi],'k--',lw=1)
        ax.set(title=NAMES[k].replace('_',' '),xlabel='FEM',ylabel='Surrogate')
    fig.suptitle('Locked test set: 128 independent parameter points')
    for ext in ['png','svg','pdf']:fig.savefig(OUT/f'test_parity.{ext}',dpi=300)
    plt.close(fig)
    report=dict(primary_model=primary,selection_sha256=(OUT/'selection_sha256.txt').read_text(),
        median_prediction_seconds_per_pair=float(np.median(timing)),
        bootstrap='2000 point-level resamples; conditional on fixed trained model; 95% percentile intervals',metrics=metrics)
    (OUT/'test_metrics.json').write_text(json.dumps(report,indent=2));
    keys=list(dict.fromkeys(k for r in metrics for k in r))
    with (OUT/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(metrics)
    writecsv(OUT/'predictions.csv',allpred);writecsv(OUT/'test_labels.csv',test)
    print(json.dumps({**{k:v for k,v in report.items() if k!='metrics'},'test_metrics':[r for r in metrics if r['model']==primary and r['split']=='test']},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['select','evaluate']);args=p.parse_args()
    select() if args.mode=='select' else evaluate()
