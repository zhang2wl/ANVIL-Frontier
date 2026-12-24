"""Frozen F01.002 runner. Execute from repo root: python studies/F01_002/run.py NEW_RECORD_DIR."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import json
import sys
import random
import platform
import subprocess
import time
from pathlib import Path
from itertools import product
import numpy as np
import scipy as sp
from solve import ARMS, WIDTH, SEED

FROZEN_SHA="2ce1e196822469506c5ccfc7589987d8d1add7c2"
ROOT=Path(__file__).resolve().parent
DIMS=((16,7,7),(24,11,11))
CASES=list(product(DIMS,(1,1000),("Z","Y","TX")))
PCGS=("T3","R4Y","R5YZ","R6","N4","N5")

def compare(arms,candidate):
    mate={"R4Y":"N4","R5YZ":"N5"}[candidate]
    if not all(arms[a].get("passed") for a in (candidate,"R6",mate)):
        return dict(hit=None,retention=None,structural=None)
    c,b,n=(arms[a] for a in (candidate,"R6",mate)); k,r,z=(a["steps"] for a in (c,b,n))
    structural=(6*c["coarse_dim"]==WIDTH[candidate]*b["coarse_dim"] and
                36*c["coarse_bytes"]<=WIDTH[candidate]**2*b["coarse_bytes"])
    within=(5*k<=6*r) if candidate=="R4Y" else (10*k<=11*r)
    return dict(hit=bool(within and 20*k<=17*z and structural),retention=bool(4*k<=5*r),structural=bool(structural))

def write_json(p,data):
    with open(p,"x") as f:
        json.dump(data,f,allow_nan=False,separators=(",",":")); f.write("\n")

def one(dims,contrast,load,arm,ref,deadline):
    remain=deadline-time.monotonic()
    if remain<=0: return dict(arm=arm,passed=False,stage="WHOLE_RUN_TIMEOUT")
    cmd=[sys.executable,"-B",str(ROOT/"solve.py"),*map(str,dims),str(contrast),load,arm]
    if ref is not None: cmd.append(repr(ref))
    try:
        p=subprocess.run(cmd,text=True,capture_output=True,timeout=min(20,remain),check=True,env=os.environ)
        return json.loads(p.stdout)
    except subprocess.TimeoutExpired:
        return dict(arm=arm,passed=False,stage="TIMEOUT")
    except (subprocess.CalledProcessError,json.JSONDecodeError) as exc:
        return dict(arm=arm,passed=False,stage="SUBPROCESS_ERROR",error=str(exc)[:500],stderr=str(getattr(exc,"stderr",""))[:2000])

def main():
    if len(sys.argv)!=2: raise SystemExit("one new record directory required")
    path=Path(sys.argv[1]);path.mkdir(exist_ok=False,parents=True)
    begin=time.monotonic();deadline=begin+240
    test=subprocess.run([sys.executable,"-B","-m","unittest","-v","test_screen"],cwd=ROOT,capture_output=True,text=True,timeout=20,env=os.environ)
    tests=dict(returncode=test.returncode,stdout=test.stdout,stderr=test.stderr)
    write_json(path/"tests.json",tests)
    if test.returncode: raise RuntimeError("algebra/negative tests failed; see tests.json")
    try:
        affinity=len(os.sched_getaffinity(0))
    except (OSError,AttributeError): affinity=None
    try:
        from threadpoolctl import threadpool_info
        pools=[{k:v for k,v in x.items() if k in ("user_api","internal_api","num_threads","version","architecture","prefix","threading_layer")} for x in threadpool_info()]
    except ImportError: pools=None
    rows=[]
    for i,(dims,contrast,load) in enumerate(CASES):
        arms={}
        order=[a for a in ARMS if a!="DIRECT"];random.Random(SEED+i).shuffle(order)
        arms["DIRECT"]=one(dims,contrast,load,"DIRECT",None,deadline)
        ref=arms["DIRECT"].get("qoi")
        for a in order:
            if not arms["DIRECT"].get("passed"):
                arms[a]=dict(arm=a,passed=False,stage="REFERENCE_FAILED")
            else:
                arms[a]=one(dims,contrast,load,a,ref,deadline)
        verdict={k:compare(arms,k) for k in ("R4Y","R5YZ")}
        row=dict(index=i,dims=dims,free_dof=3*dims[0]*(dims[1]+1)*(dims[2]+1),contrast=contrast,load=load,order=["DIRECT"]+order,arms=arms,verdict=verdict)
        name=f"case_{i:02d}.json";write_json(path/name,row)
        rows.append(dict(index=i,file=name,dims=dims,free_dof=row["free_dof"],contrast=contrast,load=load,verdict=verdict,
                         arms={k:{t:v.get(t) for t in ("passed","steps","true_rr","qoi_rel_error","stage","coarse_dim","coarse_bytes","visible_pc_bytes","measured_total_s","peak_rss_kib")} for k,v in arms.items()}))
        print(i,load,contrast,row["free_dof"],{k:(v.get("steps"),v.get("passed")) for k,v in arms.items()},verdict,flush=True)
    def roll(candidate,subset,key):
        vals=[r["verdict"][candidate][key] for r in rows if (r["load"]=="Z")==subset]
        return dict(hits=sum(x is True for x in vals),misses=sum(x is False for x in vals),inconclusive=sum(x is None for x in vals))
    manifest=dict(study="F01.002",frozen_sha=FROZEN_SHA,python=platform.python_version(),numpy=np.__version__,scipy=sp.__version__,
                  machine=platform.machine(),os=platform.system(),affinity_cpu_count=affinity,threadpool_info=pools,
                  model="Not separately attested",threads=1,wall_s=time.monotonic()-begin,command="python studies/F01_002/run.py NEW_RECORD_DIR",
                  tests=tests,rows=rows,rollup={k:dict(primary=roll(k,True,"hit"),transfer=roll(k,False,"retention")) for k in ("R4Y","R5YZ")})
    write_json(path/"manifest.json",manifest)
    print(manifest["rollup"],flush=True)

if __name__=="__main__": main()
