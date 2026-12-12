"""Run independent material points, each with three physical histories."""
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

folder = Path(__file__).resolve().parent
def run(point):
    de, g, cells, steps = point
    subprocess.run([sys.executable, str(folder/"memory_exchange.py"), str(cells), str(steps),
                    "--natural", "--de", str(de), "--g", str(g)],check=True)
if __name__ == "__main__":
    points = [(de,g) for de in (.01,.1,1,10,100) for g in (.2,.5,.8)] + [(1,1)]
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(run, [(de,g,48,320) for de,g in points]))
