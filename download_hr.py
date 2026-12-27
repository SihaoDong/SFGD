"""Resolve HRSID parquet image references at their pinned revision."""
from pathlib import Path
import concurrent.futures as cf
import threading
import requests
import time
import pyarrow.parquet as pq
import cv2
import numpy as np

local = threading.local()
def fetch(path):
    dest = Path("data/HRSID") / Path(path).name
    if dest.exists():
        return
    if not hasattr(local,'session'):
        local.session = requests.Session()
    assert path.startswith('hf://datasets/dronefreak/HRSID@')
    url = path.replace('hf://','https://huggingface.co/').replace('@','/resolve/')
    for i in range(5):
        try:
            r = local.session.get(url,timeout=30)
            r.raise_for_status()
            assert cv2.imdecode(np.frombuffer(r.content,np.uint8),0).shape == (800,800)
            dest.write_bytes(r.content)
            return
        except Exception as e:
            if i == 4:
                print(path,str(e)[:100],flush=True)
                return path
            time.sleep(2**i)

if __name__ == '__main__':
    Path("data/HRSID").mkdir(exist_ok=True)
    paths = [r["image"]["path"] for part in ("train","validation","test")
             for r in pq.read_table(f"data/hr_{part}.parquet").to_pylist()]
    assert len(set(Path(p).name for p in paths)) == len(paths) == 5604
    with cf.ThreadPoolExecutor(10) as pool:
        failed = []
        for n, result in enumerate(pool.map(fetch,paths),1):
            if result: failed.append(result)
            if n%100 == 0: print(n,len(failed),flush=True)
    if failed: raise RuntimeError(f"{len(failed)} files missing, rerun")
