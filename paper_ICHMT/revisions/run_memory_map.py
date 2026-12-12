"""Generate the matched-profile De–g grid; each job uses one MPI rank."""
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

folder = Path(__file__).resolve().parent
def run(point):
    de,g,n,steps=point
    subprocess.run([sys.executable,str(folder/"memory_exchange.py"),str(n),str(steps),
                    "--map","--de",str(de),"--g",str(g)],check=True)
if __name__=="__main__":
    points=[(d,g,48,320) for d in (.01,.03,.1,.2,.3,.5,.7,1,1.5,2,3,5,10,30,100)
            for g in (.2,.35,.5,.65,.8)]
    points += [(d,.5,96,640) for d in (.1,1,1.5,10)]
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(run,points))

