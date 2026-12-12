"""Resumable, time-budgeted scheduler. Each child process owns one serial FEM case."""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.ml_design import create, ROOT
from scripts.ml_export import export, quality

def atomic(path,data):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2));temp.replace(path)

def scan(out,workers,hours):
    if hashlib.sha256((out/'design.json').read_bytes()).hexdigest()!=(out/'design_sha256.txt').read_text().strip():
        raise RuntimeError('Design manifest changed; create a new design instead of mixing runs')
    design=json.loads((out/'design.json').read_text()); jobs=design['jobs']
    # Run from immutable copies and refuse damaged inputs, including on resume.
    hashes=json.loads((out/'input_hashes.json').read_text())
    for name,digest in hashes.items():
        if hashlib.sha256((out/'inputs'/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Input snapshot changed: '+name)
    if not 1<=workers<=8: raise ValueError('Use 1..8 workers; default 4 for 8 GB WSL')
    state_path=out/'scheduler.json'
    state=json.loads(state_path.read_text()) if state_path.exists() else {'used_wall_s':0.}
    used=state['used_wall_s'];start=time.monotonic();remaining=max(0.,hours*3600-used)
    deadline=start+remaining; active={}; finished={}; stop_reason='COMPLETED';last_print=start-30.
    for j in jobs:
        f=out/'cases'/j['job_id']/'result.json'
        if f.exists(): finished[j['job_id']]=json.loads(f.read_text())
    # Dead scheduler locks are identified by OS process existence; never run two schedulers.
    lock=out/'scheduler.lock'
    if lock.exists():
        pid=int(lock.read_text())
        try: os.kill(pid,0)
        except ProcessLookupError: lock.unlink()
        else: raise RuntimeError(f'Scheduler {pid} is already running')
    lock.write_text(str(os.getpid()))
    pending=[j for j in jobs if j['job_id'] not in finished]
    try:
        while pending or active:
            now=time.monotonic()
            if now>=deadline:
                stop_reason='BUDGET_LIMIT';break
            qa=quality(out,design)
            if qa['status']=='FAIL': stop_reason='QUALITY_GATE_FAILED';break
            for jid,(proc,handle,launch,j) in list(active.items()):
                timeout=now-launch>design['config']['job_timeout_minutes']*60
                if timeout:
                    proc.terminate()
                    try:proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:proc.kill();proc.wait()
                if proc.poll() is None: continue
                handle.close();f=out/'cases'/jid/'result.json'
                if not f.exists():
                    atomic(f,dict(status='TIMEOUT' if timeout else 'PROCESS_FAILED',job_id=jid,point_id=j['point_id'],elapsed_s=now-launch,error=f'Child exit {proc.returncode}'))
                finished[jid]=json.loads(f.read_text());del active[jid]
            qa=quality(out,design)
            if qa['status']=='FAIL': stop_reason='QUALITY_GATE_FAILED';break
            while pending and len(active)<workers:
                eligible=next((i for i,j in enumerate(pending) if j['quality_point'] or qa['status']=='PASS'),None)
                if eligible is None: break
                j=pending.pop(eligible);jid=j['job_id'];dest=out/'cases'/jid;dest.mkdir(parents=True,exist_ok=True)
                handle=(dest/'worker.log').open('w')
                env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
                     'NUMEXPR_NUM_THREADS':'1'}
                proc=subprocess.Popen([sys.executable,str(out/'inputs/scripts/ml_worker.py'),str(out),jid],
                    stdout=handle,stderr=subprocess.STDOUT,env=env,start_new_session=True)
                active[jid]=(proc,handle,time.monotonic(),j)
            if now-last_print>=30:
                timings=[r['elapsed_s'] for r in finished.values() if r['status']=='COMPLETED']
                median=statistics.median(timings) if timings else None
                jobmap={j['job_id']:j for j in jobs}
                costs=[r['elapsed_s']/(max(r.get('accepted_steps',1),1)*jobmap[jid]['cells']/160)
                       for jid,r in finished.items() if r['status']=='COMPLETED']
                unfinished=pending+[v[3] for v in active.values()]
                weighted_remaining=sum(j['end_s']/j['dt_s']*j['cells']/160 for j in unfinished)
                state=dict(used_wall_s=used+now-start,status='RUNNING',workers=workers,
                    completed=sum(r['status']=='COMPLETED' for r in finished.values()),finished=len(finished),
                    planned=len(jobs),active=list(active),quality_status=qa['status'],
                    median_case_seconds=median,
                    rough_remaining_hours=weighted_remaining*statistics.median(costs)/workers/.8/3600 if costs else None)
                atomic(state_path,state)
                print(json.dumps(state),flush=True);last_print=now
            time.sleep(1)
    except KeyboardInterrupt:
        stop_reason='INTERRUPTED'
    except Exception as exc:
        stop_reason='SCHEDULER_FAILED'
        state['error']=repr(exc)
        raise
    finally:
        for jid,(proc,handle,launch,j) in active.items():
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
            handle.close()
            # No fabricated result: incomplete jobs will restart on Resume.
        finished={j['job_id']:json.loads((out/'cases'/j['job_id']/'result.json').read_text())
                  for j in jobs if (out/'cases'/j['job_id']/'result.json').exists()}
        if stop_reason=='COMPLETED' and any(r['status']!='COMPLETED' for r in finished.values()):
            stop_reason='COMPLETED_WITH_FAILURES'
        state.update(used_wall_s=used+time.monotonic()-start,status=stop_reason,active=[],
                     completed=sum(r['status']=='COMPLETED' for r in finished.values()),finished=len(finished),planned=len(jobs))
        atomic(state_path,state);lock.unlink(missing_ok=True)
        report=export(out)
        print(json.dumps(dict(status=stop_reason,directory=str(out),report=report),indent=2),flush=True)
    return 2 if stop_reason=='QUALITY_GATE_FAILED' else 0

def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','run','export','smoke'])
    ap.add_argument('--directory');ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--hours',type=float,default=44.)
    args=ap.parse_args()
    if not 0<args.hours<=48: raise ValueError('Budget must be >0 and <=48 hours')
    if args.mode in ('prepare','smoke'):
        out=create(smoke=args.mode=='smoke'); print('DESIGN:',out,flush=True)
        export(out)
        if args.mode=='prepare': return 0
        return scan(out,min(args.workers,2),min(args.hours,1))
    if args.directory: out=Path(args.directory).resolve()
    else:
        candidates=sorted((ROOT/'results/ml_scans').glob('*_scan'))
        if not candidates: raise RuntimeError('Run -Mode Prepare first')
        out=candidates[-1]
    if args.mode=='export': print(json.dumps(export(out),indent=2));return 0
    return scan(out,args.workers,args.hours)

if __name__=='__main__': raise SystemExit(main())
