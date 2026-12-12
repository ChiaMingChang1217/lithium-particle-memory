"""Restore the byte-identical campaign cases into the path used by the solvers."""
import json
from pathlib import Path
from zipfile import ZipFile

root=Path(__file__).resolve().parent
run=root/"results/ml_scans/20261115T113144_138021Z_scan"
jobs={j["job_id"] for j in json.loads((run/"design.json").read_text())["jobs"]}
seen=set()
for archive in sorted((root/"elastic_cases").glob("cases_*.zip")):
    with ZipFile(archive) as z:
        for name in z.namelist():
            job,filename=name.split("/")
            if job not in jobs or Path(filename).name!=filename:
                raise ValueError(name)
            dest=run/"cases"/job/filename
            dest.parent.mkdir(parents=True,exist_ok=True)
            data=z.read(name)
            if dest.exists() and dest.read_bytes()!=data:
                raise ValueError(f"An existing file differs: {dest}")
            if not dest.exists():dest.write_bytes(data)
            seen.add(job)
assert seen==jobs
print(f"Restored {len(seen)} cases.")
