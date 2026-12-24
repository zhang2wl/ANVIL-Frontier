"""F01.002 single isolated CPU arm; JSON to stdout. No private inputs."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import sys
import json
import math
import platform
import resource
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy as sp
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import LinearOperator, cg, gmres, splu, spilu

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "F01"))
from hex8 import _assemble

PCG_ARMS = ("T3","R4Y","R5YZ","R6","N4","N5")
ARMS = ("DIRECT",) + PCG_ARMS + ("ILU_GMRES",)
WIDTH = dict(T3=3,R4Y=4,R5YZ=5,R6=6,N4=4,N5=5)
SEED = 20261224

def fixture(dims, contrast, load):
    nx,ny,nz = dims
    full, _, xyz = _assemble(nx,ny,nz,lambda i,j,k: contrast if j<ny//2 else 1.,.3)
    start = 3*(ny+1)*(nz+1)
    face = xyz[:,0]==nx
    b3 = np.zeros_like(xyz)
    if load in ("Y","Z"):
        b3[face,1 if load=="Y" else 2] = -1./int(face.sum())
    elif load=="TX":
        off = xyz[face]-xyz[face].mean(axis=0)
        b3[face] = np.cross(np.array([1.,0.,0.]),off) / np.sum(off[:,1:]**2)
    else:
        raise ValueError(load)
    return full,full[start:,start:].tocsr(),b3.ravel(),xyz,start

def basis(xyz, arm):
    width=WIDTH[arm]
    blocks=(xyz.astype(int)-[1,0,0])//4
    rng=np.random.default_rng(SEED)
    rows,cols,data=[],[],[]
    for k,block in enumerate(np.unique(blocks,axis=0)):
        ids=np.flatnonzero(np.all(blocks==block,axis=1))
        if ids.size!=64: raise ValueError("incomplete block")
        pts=xyz[ids]
        t=np.tile(np.eye(3),(ids.size,1))
        off=pts-pts.mean(axis=0)
        axes={"R4Y":[1],"R5YZ":[1,2],"R6":[0,1,2]}
        if arm in axes:
            q0=np.column_stack([np.cross(np.eye(3)[a],off).ravel() for a in axes[arm]])
        elif arm in ("N4","N5"):
            q0=rng.normal(size=(3*ids.size,2))[:,:width-3]
        else:
            q0=np.empty((3*ids.size,0))
        q,r=np.linalg.qr(np.hstack((t,q0)))
        if np.min(np.abs(np.diag(r)))<=1e-10: raise ValueError("rank deficient tentative basis")
        dof=(3*ids[:,None]+np.arange(3)).ravel()
        rows.append(np.repeat(dof,width));cols.append(k*width+np.tile(np.arange(width),len(dof)));data.append(q.ravel())
    P0=sparse.csr_matrix((np.concatenate(data),(np.concatenate(rows),np.concatenate(cols))),shape=(xyz.size,width*len(rows)))
    P0.eliminate_zeros()
    return P0

def sparse_bytes(A):
    return int(A.data.nbytes+A.indices.nbytes+A.indptr.nbytes)

def pc(K,xyz,arm):
    d=K.diagonal()
    if not np.all(np.isfinite(d)&(d>0)): raise ValueError("bad diagonal")
    S=(0.9/np.max(np.asarray(abs(K).sum(axis=1)).ravel()/d))/d
    P0=basis(xyz,arm)
    P=(P0-sparse.diags(S)@(K@P0)).tocsr();P.eliminate_zeros()
    C=(P.T@(K@P)).toarray()
    if not np.linalg.norm(C-C.T)<1e-11*np.linalg.norm(C):
        raise ValueError("coarse nonsymmetric")
    fac=cho_factor((C+C.T)*0.5,lower=True,check_finite=True)
    R=P.T
    def apply(b):
        u=S*b
        u+=P@cho_solve(fac,R@(b-K@u),check_finite=False)
        return u+S*(b-K@u)
    stats=dict(coarse_dim=P.shape[1],coarse_bytes=C.nbytes,transfer_nnz=P.nnz,
               visible_pc_bytes=sparse_bytes(P)+fac[0].nbytes+S.nbytes)
    return LinearOperator(K.shape,matvec=apply,dtype=np.float64),stats

def lu_bytes(lu):
    return sparse_bytes(lu.L)+sparse_bytes(lu.U)+lu.perm_r.nbytes+lu.perm_c.nbytes

def diagnostics(full,K,bfull,xyz,start,x,info,ref):
    b=bfull[start:]; normb=np.linalg.norm(b)
    if x.shape!=b.shape or not np.all(np.isfinite(x)):
        return dict(passed=False,reason="invalid x",true_rr=None,qoi=None,qoi_rel_error=None,energy_error=None,force_error=None,moment_error=None)
    Kx=K@x
    rr=float(np.linalg.norm(b-Kx)/normb)
    qoi=float(b@x)
    energy=float(x@Kx)
    qerr=float(abs(qoi-ref)/abs(ref)) if ref is not None and np.isfinite(ref) and ref!=0 else None
    err=float(abs(energy-qoi)/abs(qoi)) if qoi!=0 else None
    ux=np.zeros_like(bfull); ux[start:]=x
    rf=(full@ux-bfull)[:start].reshape(-1,3)
    ext=bfull.reshape(-1,3).copy()
    ext[:len(rf)]+=rf
    forces=ext.sum(axis=0)
    moments=np.cross(xyz,ext)
    ferr=float(np.linalg.norm(forces,np.inf)/max(1.,np.linalg.norm(ext,axis=1).sum()))
    merr=float(np.linalg.norm(moments.sum(axis=0),np.inf)/max(1.,np.linalg.norm(moments,axis=1).sum()))
    vals=[rr,qoi,ferr,merr]+([err] if err is not None else [])+([qerr] if qerr is not None else [])
    passed=bool(info==0 and all(math.isfinite(v) for v in vals) and rr<=1e-8 and qoi>0 and
                err is not None and err<=1e-6 and ferr<=1e-6 and merr<=1e-6 and
                (ref is None or (qerr is not None and qerr<=1e-5)))
    return dict(passed=passed,true_rr=rr,qoi=qoi,qoi_rel_error=qerr,energy_error=err,force_error=ferr,moment_error=merr,
                compliance_energy=energy,force_vector=forces.tolist(),moment_vector=moments.sum(axis=0).tolist())

def run(dims,contrast,load,arm,ref=None):
    if arm!="DIRECT" and not (ref is not None and np.isfinite(ref) and ref>0): raise ValueError("invalid oracle")
    res=dict(arm=arm,dims=list(dims),contrast=contrast,load=load,stage="assembly",history=[],history_kind=None,
             steps=None,info=None,passed=False,setup_s=None,solve_s=None,check_s=None,assembly_s=None,measured_total_s=None)
    trace=res["history"]
    try:
        a=perf_counter()
        full,K,bfull,xyz,start=fixture(dims,contrast,load)
        b=bfull[start:]
        res.update(free_dof=K.shape[0],full_dof=full.shape[0],K_nnz=K.nnz,common_matrix_bytes=sparse_bytes(full)+sparse_bytes(K),assembly_s=perf_counter()-a)
        res["stage"]="setup"; s=perf_counter()
        if arm in PCG_ARMS:
            M,stats=pc(K,xyz[start//3:],arm)
        elif arm=="DIRECT":
            lu=splu(K.tocsc(),permc_spec="COLAMD")
            stats=dict(coarse_dim=0,coarse_bytes=0,transfer_nnz=0,visible_pc_bytes=int(lu_bytes(lu)),lu_nnz=lu.L.nnz+lu.U.nnz)
        elif arm=="ILU_GMRES":
            lu=spilu(K.tocsc(),drop_tol=1e-4,fill_factor=10,permc_spec="COLAMD")
            M=LinearOperator(K.shape,matvec=lu.solve,dtype=np.float64)
            stats=dict(coarse_dim=0,coarse_bytes=0,transfer_nnz=0,visible_pc_bytes=int(lu_bytes(lu)),lu_nnz=lu.L.nnz+lu.U.nnz)
        else: raise ValueError(arm)
        res.update(stats);res["setup_s"]=perf_counter()-s
        res["stage"]="solve"; s=perf_counter()
        if arm=="DIRECT":
            x=lu.solve(b);info=0
        elif arm in PCG_ARMS:
            norm=np.linalg.norm(b)
            res["history_kind"]="true_reduced_residual"
            def cb(x):
                trace.append(float(np.linalg.norm(b-K@x)/norm))
            x,info=cg(K,b,M=M,rtol=1e-8,atol=0.,maxiter=500,callback=cb)
        else:
            res["history_kind"]="preconditioned_recursive_residual"
            x,info=gmres(K,b,M=M,rtol=1e-8,atol=0.,restart=50,maxiter=500,callback=lambda t:trace.append(float(t)),callback_type="legacy")
        res.update(solve_s=perf_counter()-s,info=int(info),steps=len(trace) if arm!="DIRECT" else None)
        res["stage"]="check"; s=perf_counter()
        res.update(diagnostics(full,K,bfull,xyz,start,x,info,ref))
        if not all(math.isfinite(t) and t>=0 for t in trace) or (arm!="DIRECT" and not (0<len(trace)<=500)):
            res["passed"]=False;res["reason"]="invalid trace"
        res["check_s"]=perf_counter()-s
        res["measured_total_s"]=sum(res[k] for k in ("assembly_s","setup_s","solve_s","check_s"))
        res["stage"]="finished"
    except Exception as exc:
        res["exception"]=f"{type(exc).__name__}: {exc}"
        res["passed"]=False
    res["peak_rss_kib"]=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) if sys.platform.startswith("linux") else None
    # Preserve nonfinite diagnostic as explicit tagged strings rather than unparseable JSON.
    def clean(v):
        if isinstance(v,dict): return {k:clean(x) for k,x in v.items()}
        if isinstance(v,list): return [clean(x) for x in v]
        if isinstance(v,(float,np.floating)) and not math.isfinite(v): return str(v)
        if isinstance(v,np.integer): return int(v)
        return v
    return clean(res)

if __name__=="__main__":
    dims=tuple(map(int,sys.argv[1:4])); contrast=int(sys.argv[4]); load,arm=sys.argv[5:7]
    ref=float(sys.argv[7]) if len(sys.argv)>7 else None
    print(json.dumps(run(dims,contrast,load,arm,ref),allow_nan=False,separators=(",",":")))
