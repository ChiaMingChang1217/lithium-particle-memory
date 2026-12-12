"""Extend censored histories, test two rates and resolve the early variance budget."""
import csv,subprocess,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
folder=Path(__file__).resolve().parent
def run(args):
    subprocess.run([sys.executable,str(folder/"memory_exchange.py"),*map(str,args)],check=True)
if __name__=="__main__":
    rows=list(csv.DictReader((folder/"memory_map/map_summary.csv").open()))
    jobs=[[48,320,"--map","--de",r["De"],"--g",r["g"],"--horizon",10] for r in rows if r["n"]=="48" and int(r["censored"])]
    jobs += [[48,320,"--map","--de",d,"--g",.5,"--rate",rate,"--horizon",10] for d in (.1,.5,1,1.5,3,10) for rate in (.5,2)]
    jobs += [[96,640,"--map","--de",1,"--g",.5,"--budget"]]
    with ProcessPoolExecutor(4) as pool:list(pool.map(run,jobs))
