"""F01.001. CPU two-level elasticity screen. Run as a script, JSON to stdout."""
import os
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"

import json
import platform
from time import perf_counter
import numpy as np
import scipy as sp
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg, spsolve
from scipy.linalg import cho_factor, cho_solve
from hex8 import build

ARMS = ("J", "T3", "R6", "N6")
SIZES = ((8,3,3), (16,7,7), (24,11,11))


def basis(xyz, arm):
    """Disjoint tentative prolongator. Group x from 1, y and z from 0."""
    rng = np.random.default_rng(20261224)
    blocks = (xyz.astype(int) - [1,0,0]) // 4
    width = 3 if arm == "T3" else 6
    rows, cols, data = [], [], []
    for k, block in enumerate(np.unique(blocks, axis=0)):
        nodes = np.flatnonzero(np.all(blocks == block, axis=1))
        assert nodes.size == 64
        pts = xyz[nodes]
        translations = np.tile(np.eye(3), (nodes.size, 1))
        off = pts - pts.mean(axis=0)
        if arm == "R6":
            enrich = np.stack([np.cross(axis, off).ravel() for axis in np.eye(3)], axis=1)
        elif arm == "N6":
            enrich = rng.normal(size=(3 * nodes.size, 3))
        elif arm == "T3":
            enrich = np.empty((3 * nodes.size, 0))
        else:
            raise ValueError(arm)
        q, r = np.linalg.qr(np.hstack((translations, enrich)))
        assert np.min(abs(np.diag(r))) > 1e-10
        dofs = (3 * nodes[:,None] + np.arange(3)).ravel()
        rows.append(np.repeat(dofs, width))
        cols.append(k * width + np.tile(np.arange(width), dofs.size))
        data.append(q.ravel())
    P0 = sparse.csr_matrix((np.concatenate(data),(np.concatenate(rows),np.concatenate(cols))),
                           shape=(xyz.size, width * len(rows)))
    P0.eliminate_zeros()
    return P0


def preconditioner(K, xyz, arm):
    inv = 1 / K.diagonal()
    if arm == "J":
        return sparse.diags(inv), dict(coarse_dim=0, transfer_nnz=0, coarse_bytes=0)
    rho_bound = np.max(inv * np.asarray(abs(K).sum(axis=1)).ravel())
    S = inv * (0.9 / rho_bound)
    P0 = basis(xyz, arm)
    P = (P0 - sparse.diags(S) @ (K @ P0)).tocsr()
    P.eliminate_zeros()
    C = (P.T @ (K @ P)).toarray()
    assert np.linalg.norm(C-C.T) < 1e-11*np.linalg.norm(C)
    fac = cho_factor((C+C.T)/2, lower=True)
    R = P.T

    def apply(rhs):
        u = S * rhs
        u += P @ cho_solve(fac, R @ (rhs - K @ u))
        return u + S * (rhs - K @ u)

    return LinearOperator(K.shape, matvec=apply, dtype=np.float64), dict(
        coarse_dim=P.shape[1], transfer_nnz=P.nnz, coarse_bytes=C.nbytes)


def run_case(dims, contrast):
    nx, ny, nz = dims
    K, b, xyz = build(*dims, E=lambda i,j,k: contrast if j < ny//2 else 1.)
    normb = np.linalg.norm(b)
    tip_ids = 3*np.flatnonzero(xyz[:,0] == nx)+2
    ref = spsolve(K, b)
    tip = ref[tip_ids].mean()
    ref_r = np.linalg.norm(b-K@ref)/normb
    if not (np.isfinite(tip) and tip<0 and ref_r<=1e-8):
        raise RuntimeError(("reference failure",dims,contrast,tip,ref_r))
    entries = {}
    for arm in ARMS:
        tic = perf_counter()
        M, stats = preconditioner(K, xyz, arm)
        toc = perf_counter()
        trace = []

        def log(x):
            trace.append(float(np.linalg.norm(b - K@x)/normb))

        x, info = cg(K,b,M=M,rtol=1e-8,atol=0.,maxiter=500,callback=log)
        end = perf_counter()
        rr = np.linalg.norm(b-K@x)/normb
        value = x[tip_ids].mean()
        err = abs(value-tip)/abs(tip)
        passed = (info==0 and np.isfinite(trace).all() and rr<=1e-8 and err<=1e-5)
        entries[arm] = dict(**stats, steps=len(trace), info=int(info), true_rr=rr,
                            min_rr=min(trace), mean_tip=value, tip_rel_err=err,
                            passed=bool(passed), setup_s=toc-tic, solve_with_checks_s=end-toc,
                            true_rr_history=trace)
    return dict(dims=dims,free_dof=len(b),contrast=contrast,reference_tip=tip,
                reference_rr=ref_r,arms=entries,verdict=judge(entries))


def judge(entries):
    if not all(entries[a]["passed"] for a in ("R6","T3","N6")):
        return "INCONCLUSIVE"
    if all(5*entries["R6"]["steps"]<=4*entries[a]["steps"] for a in ("T3","N6")):
        return "HIT"
    return "MISS"


if __name__ == "__main__":
    cases = [run_case(d,c) for c in (1,1000) for d in SIZES]
    print(json.dumps(dict(study="F01.001", python=platform.python_version(),
                          numpy=np.__version__,scipy=sp.__version__,cases=cases),
                     allow_nan=False,indent=2))
