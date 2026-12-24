"""F06.001 frozen-screen runner, original synthetic Q2-Q1 elasticity."""
import os, sys, time, json, resource, subprocess, platform, traceback
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"

CASES=[(n,nu,pattern,1000,(1,0)) for n in (4,8) for nu in (.49,.499) for pattern in ("inclusion","layer")]
CASES += [(4,.30,"homogeneous",1,(1,0)),(4,.49,"inclusion",100,(0,1))]
PRACTICAL=["mass_lumped","mass_full","diag","wbfb","wbfb_boundary","bfb_diag"]

def dump(path,data):
    with open(path,"x") as f: json.dump(data,f,allow_nan=False,separators=(",",":"))
def now(): return time.perf_counter()
def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
def child(idx,out):
    resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
    import numpy as np
    import scipy as sp
    from scipy import linalg as la
    from scipy.sparse import csc_matrix
    from scipy.sparse.linalg import splu, LinearOperator, minres, cg
    from threadpoolctl import threadpool_info
    n,nu,pat,contrast,body=CASES[idx]
    res={"idx":idx,"fixture":CASES[idx],"seed":602401+idx,
         "environment":{"python":sys.version,"numpy":np.__version__,"scipy":sp.__version__,
          "platform":platform.platform(),"cpu":platform.machine(),"threadpools":threadpool_info(),
          "limit_AS_bytes":resource.getrlimit(resource.RLIMIT_AS),"rss_unit":"KiB (Linux)"},
         "arms":{},"negative":{},"status":"started"}
    def norm(x): return float(la.norm(x))
    def sym(x):
        assert np.isfinite(x).all()
        assert norm(x-x.T)/max(norm(x),1e-300)<=1e-10
        return (x+x.T)*.5
    def chol(x): return la.cholesky(sym(x),lower=True)
    def sol(x,rhs): return la.cho_solve((chol(x),True),rhs)
    def inv(x): return sym(sol(x,np.eye(len(x))))
    def sa(A,coords,ij):
        d=np.diag(A); j=.9/d/np.max(np.sum(abs(A),axis=1)/d)
        groups={}
        for k,(i,l) in enumerate(ij): groups.setdefault((i//3,l//3),[]).append(k)
        cols=[]
        for ids in groups.values():
            ids=np.array(ids); xy=coords[ids]-coords[ids].mean(axis=0)
            v=np.zeros((2*len(ids),3)); v[0::2,0]=1; v[1::2,1]=1
            v[0::2,2]=-xy[:,1]; v[1::2,2]=xy[:,0]
            q,s,_=la.svd(v,full_matrices=False); q=q[:,s>1e-12*s[0]]
            col=np.zeros((len(A),q.shape[1]))
            col[np.ravel(np.column_stack((2*ids,2*ids+1)))]=q
            cols.append(col)
        P0=np.column_stack(cols); P=P0-j[:,None]*(A@P0)
        T=P-j[:,None]*(A@P); C=P.T@A@P
        U=sym(2*np.diag(j)-j[:,None]*A*j[None,:]+T@sol(C,T.T))
        chol(U)
        return U,{"coarse_dim":P.shape[1],"visible_bytes":sum(v.nbytes for v in (j,P0,P,T,C,U))}
    try:
        t=now()
        N=(2*n+1)**2; m=(n+1)**2; h=1/n; z=2*n+1
        Af=np.zeros((2*N,2*N)); Au=Af.copy(); Bf=np.zeros((m,2*N))
        W=np.zeros((m,m)); M0=W.copy(); Mphys=W.copy()
        ff=np.zeros(2*N); dv=np.zeros(2*N); db=dv.copy()
        coords=np.array([(i/(2*n),j/(2*n)) for i in range(z) for j in range(z)])
        ij=np.array([(i,j) for i in range(z) for j in range(z)])
        incidence=[set() for _ in range(m)]
        ga,gw=np.polynomial.legendre.leggauss(4); ga=(ga+1)/2; gw=gw/2
        def basis(t): return np.array([2*t*t-3*t+1,4*t*(1-t),2*t*t-t]),np.array([4*t-3,4-8*t,4*t-1])
        Ae=np.zeros((18,18)); Be=np.zeros((4,18)); Me=np.zeros((4,4)); lump=np.zeros(9)
        for a,wa in zip(ga,gw):
            x,dx=basis(a)
            for b,wb in zip(ga,gw):
                y,dy=basis(b); w=wa*wb*h*h
                gx=np.outer(dx,y).ravel()/h; gy=np.outer(x,dy).ravel()/h
                q=np.outer([1-a,a],[1-b,b]).ravel()
                E=np.zeros((3,18)); E[0,0::2]=gx; E[1,1::2]=gy; E[2,0::2]=gy; E[2,1::2]=gx
                div=np.zeros(18); div[0::2]=gx; div[1::2]=gy
                Ae+=w*E.T@np.diag([2.,2.,1.])@E; Be+=w*np.outer(q,div)
                Me+=w*np.outer(q,q); lump+=w*np.outer(x,y).ravel()
        for i in range(n):
            for j in range(n):
                stiff=(pat=="inclusion" and n//4<=i<3*n//4 and n//4<=j<3*n//4) or (pat=="layer" and i>=n//2)
                mu=contrast if stiff else 1.; lam=2*mu*nu/(1-2*nu)
                nodes=np.array([(2*i+a)*z+2*j+b for a in range(3) for b in range(3)])
                dof=np.ravel(np.column_stack((2*nodes,2*nodes+1)))
                pn=np.array([(i+a)*(n+1)+j+b for a in range(2) for b in range(2)])
                for p in pn: incidence[p].add(bool(stiff))
                Af[np.ix_(dof,dof)]+=mu*Ae; Au[np.ix_(dof,dof)]+=Ae
                Bf[np.ix_(pn,dof)]+=Be; W[np.ix_(pn,pn)]+=Me/lam
                M0[np.ix_(pn,pn)]+=Me; Mphys[np.ix_(pn,pn)]+=Me*(1/lam+1/(2*mu))
                ff[dof]+=np.ravel(lump[:,None]*np.array(body)[None,:])
                dv[dof]+=np.repeat(lump*np.sqrt(mu),2)
                db[dof]+=np.repeat(lump*np.sqrt(mu)*(2 if i==0 else 1),2)
        fn=np.flatnonzero(ij[:,0]>0); free=np.ravel(np.column_stack((2*fn,2*fn+1)))
        fixed=np.setdiff1d(np.arange(2*N),free); A=sym(Af[np.ix_(free,free)])
        Aunit=sym(Au[np.ix_(free,free)]); B=Bf[:,free]; f=ff[free]; d=len(f)
        W=sym(W); Mphys=sym(Mphys); chol(A); chol(W)
        sv=la.svdvals(B); rank=int(np.sum(sv>1e-10*sv[0])); assert rank==m
        beta2=float(la.eigvalsh(sym(B@sol(Aunit,B.T)),M0)[0])
        assert beta2>0
        s0=Mphys.sum(axis=1); si=1/np.sqrt(s0); assert (s0>0).all()
        K=sym(A+B.T@sol(W,B)); L=np.block([[A,B.T],[B,-W]])
        rhs=np.r_[f,np.zeros(m)]; rhsnorm=norm(rhs)
        res.update({"ndof":d,"np":m,"rank":rank,"B_singular_values":sv.tolist(),"inf_sup":beta2**.5,"assembly_s":now()-t})
        t=now(); U,umeta=sa(A,coords[fn],ij[fn]); res["U"]={**umeta,"setup_s":now()-t}
        t=now(); SU=sym(W+B@U@B.T); H=sym(si[:,None]*SU*si[None,:])
        Sphys=sym(W+B@sol(A,B.T)); chol(SU); chol(Sphys)
        res["diagnostic_setup_s"]=now()-t
        t=now(); xr=splu(csc_matrix(L)).solve(rhs); ud=sol(K,f)
        qref=float(f@xr[:d])
        res["reference"]={"sparse_LU_and_dense_condensed_s":now()-t,"u_parity":norm(xr[:d]-ud)/norm(ud),"qoi":qref}
        def checks(x):
            u,p=x[:d],x[d:]; q=float(f@u); rel=norm(L@x-rhs)/rhsnorm
            cr=norm(K@u-f)/rhsnorm
            en=abs(float(u@A@u+p@W@p-f@u))/max(abs(q),1e-12)
            uf=np.zeros(2*N); uf[free]=u
            reac=Af@uf+Bf.T@p-ff; rt=np.zeros(2*N); rt[fixed]=reac[fixed]
            total=(rt+ff).reshape(-1,2)
            force=max(abs(total.sum(axis=0)))/max(1.,float(np.sum(abs(total))))
            mom=coords[:,0]*total[:,1]-coords[:,1]*total[:,0]
            moment=abs(float(mom.sum()))/max(1.,float(np.sum(abs(mom))))
            qe=abs(q-qref)/max(abs(qref),1e-12)
            vals={"true_mixed":rel,"true_condensed":cr,"qoi":q,"qoi_rel_error":qe,"energy":en,"force":float(force),"moment":moment}
            ok=bool(np.isfinite(x).all() and all(np.isfinite(v) for v in vals.values()) and rel<=1e-8 and cr<=1e-8 and qe<=1e-5 and max(en,force,moment)<=1e-6)
            return {**vals,"accepted":ok}
        res["reference"].update(checks(xr))
        neg=res["negative"]
        neg["invisible_zero_without_W"]=float(la.eigvalsh(la.block_diag(SU-W,0.))[0])<=1e-12
        try: chol(np.diag([1.,-1.])); neg["nonSPD_G_rejected"]=False
        except la.LinAlgError: neg["nonSPD_G_rejected"]=True
        neg["omit_W_relative_defect"]=norm(W)/norm(SU)
        neg["zero"]=checks(np.zeros_like(xr)); neg["scaled"]=checks(1.01*xr)
        # Frozen ordering and common probe method.
        r=m//4; res["correction_rank"]=r
        E=[]
        for i in range(n+1):
            for j in range(n+1):
                a=i*(n+1)+j
                for b in ([a+1] if j<n else [])+([a+n+1] if i<n else []):
                    score=2*int(len(incidence[a])==2 or len(incidence[b])==2)+int(a//(n+1)==0 or b//(n+1)==0)
                    E.append((-score,a,b))
        used=set(); edges=[]
        for _,a,b in sorted(E):
            if a not in used and b not in used: used.update((a,b)); edges.append((a,b))
            if len(edges)==r: break
        assert len(edges)==r; res["edges"]=edges
        class Stop(Exception):
            def __init__(self,x): self.x=x.copy()
        def run_mixed(Sinv,name,meta):
            t=now(); LC=chol(Sinv)
            ev=la.eigvalsh(sym(LC.T@SU@LC)); spread=float(ev[-1]/ev[0])
            diagtime=now()-t
            counts={"outer":0,"precond":0}; trace=[1.]
            def mat(v): counts["outer"]+=1; return L@v
            def pc(v): counts["precond"]+=1; return np.r_[U@v[:d],Sinv@v[d:]]
            def cb(x):
                rr=norm(L@x-rhs)/rhsnorm; trace.append(rr)
                if rr<=1e-9: raise Stop(x)
            t=now()
            try:
                x,info=minres(LinearOperator(L.shape,matvec=mat,dtype=np.float64),rhs,
                      M=LinearOperator(L.shape,matvec=pc,dtype=np.float64),rtol=1e-16,maxiter=600,callback=cb)
                status=int(info)
            except Stop as ex: x=ex.x; status="true_callback"
            ss=now()-t; t=now(); val=checks(x); ats=now()-t
            val["accepted"]=val["accepted"] and (status==0 or status=="true_callback")
            res["arms"][name]={**meta,"spectrum":ev.tolist(),"spread":spread,"spectral_diagnostic_s":diagtime,
                "visible_inverse_bytes":Sinv.nbytes,"solve_s":ss,"acceptance_s":ats,"peak_rss_cumulative":rss(),
                "residual_trace_true":trace,"iterations":len(trace)-1,"algorithmic_reductions":2+3*(len(trace)-1),
                "callback_norms":len(trace)-1,"exit":status,"counts":counts,**val}
        def action(V): return si[:,None]*(W@(si[:,None]*V)+B@(U@(B.T@(si[:,None]*V))))
        def correction(name):
            start=now(); probes=0
            if name=="geometry":
                V=np.zeros((m,r))
                for k,(a,b) in enumerate(edges): V[a,k]=1/np.sqrt(2); V[b,k]=-1/np.sqrt(2)
            elif name=="random": V=np.random.default_rng(602401+idx).standard_normal((m,r))
            elif name=="local":
                V=np.zeros((m,r))
                for k,(a,b) in enumerate(edges):
                    X=np.eye(m)[:,[a,b]]; ev,Q=la.eigh(sym(X.T@action(X))); probes+=2
                    V[[a,b],k]=Q[:,int(np.argmax(abs(ev-1)))]
            else:
                ev,Q=la.eigh(H); order=sorted(range(m),key=lambda k:(-abs(ev[k]-1),k))
                V=Q[:,order[:r]]; probes+=m
            V=np.linalg.qr(V,mode="reduced")[0]; G=sym(V.T@action(V)); probes+=r
            Z=sym(np.eye(m)+V@(inv(G)-np.eye(r))@V.T)
            Sinv=sym(si[:,None]*Z*si[None,:]); elapsed=now()-start
            CZ=chol(Z); spec=la.eigvalsh(sym(CZ.T@H@CZ))
            CS=chol(Sinv); spec2=la.eigvalsh(sym(CS.T@SU@CS))
            parity=norm(spec-spec2)/norm(spec2)
            return Sinv,{"setup_s":elapsed,"probes":probes,"G_eigenvalues":la.eigvalsh(G).tolist(),
                "orthogonality":norm(V.T@V-np.eye(r)),"congruence_relative":parity,
                "visible_correction_bytes":sum(v.nbytes for v in (V,G,Z,Sinv))}
        def control(name):
            if name=="mass_lumped": return np.diag(1/s0)
            if name=="mass_full": return inv(Mphys)
            if name=="diag": return inv(W+(B/np.diag(A))@B.T)
            if name=="S_U_exact": return inv(SU)
            if name=="S_physical_exact": return inv(Sphys)
            D={"wbfb":dv[free],"wbfb_boundary":db[free],"bfb_diag":np.diag(A)}[name]
            BD=B/D; Q=sym(BD@B.T); J=sym(BD@A@BD.T)
            return inv(W+Q@sol(J,Q))
        for name in PRACTICAL+["S_U_exact","S_physical_exact","geometry","random","local","global"]:
            try:
                if name in ("geometry","random","local","global"): S,meta=correction(name)
                else:
                    t=now(); S=control(name); meta={"setup_s":now()-t,"probes":0}
                run_mixed(S,name,meta)
            except Exception as ex:
                res["arms"][name]={"accepted":False,"error":type(ex).__name__+": "+str(ex)}
        try:
            t=now(); UK,km=sa(K,coords[fn],ij[fn]); setup=now()-t
            counts={"outer":0,"precond":0}; trace=[1.]
            def kmat(v): counts["outer"]+=1; return K@v
            def kpc(v): counts["precond"]+=1; return UK@v
            def cb(u): trace.append(norm(K@u-f)/rhsnorm)
            t=now(); u,info=cg(LinearOperator(K.shape,matvec=kmat,dtype=np.float64),f,
                M=LinearOperator(K.shape,matvec=kpc,dtype=np.float64),rtol=1e-10,maxiter=600,callback=cb)
            x=np.r_[u,sol(W,B@u)]; ss=now()-t; t=now(); val=checks(x); ats=now()-t
            val["accepted"]=val["accepted"] and info==0
            res["arms"]["primal_SA_PCG"]={**km,"setup_s":setup,"solve_s":ss,"acceptance_s":ats,
                "iterations":len(trace)-1,"counts":counts,"residual_trace_true_condensed":trace,"exit":int(info),
                "peak_rss_cumulative":rss(),**val}
        except Exception as ex: res["arms"]["primal_SA_PCG"]={"accepted":False,"error":type(ex).__name__+": "+str(ex)}
        res["negative"]["pass"]=bool(neg["invisible_zero_without_W"] and neg["nonSPD_G_rejected"]
            and neg["omit_W_relative_defect"]>1e-10 and not neg["zero"]["accepted"] and not neg["scaled"]["accepted"])
        res["status"]="completed"
    except Exception as ex:
        res["status"]="error"; res["error"]=type(ex).__name__+": "+str(ex); res["traceback"]=traceback.format_exc()
    res["peak_rss_kib"]=rss()
    dump(out,res)

def summarize(records):
    import statistics
    rows=[]
    for x in records[:8]:
        a=x.get("arms",{}); g=a.get("geometry",{}); ran=a.get("random",{})
        complete=x.get("status")=="completed" and x["reference"]["accepted"] and x["reference"]["u_parity"]<=1e-8 and x["negative"].get("pass") and all(k in a and a[k].get("accepted") for k in PRACTICAL+["geometry","random","local","global","S_U_exact","S_physical_exact","primal_SA_PCG"])
        if not all("spread" in a.get(k,{}) for k in PRACTICAL+["geometry","random"]):
            rows.append({"idx":x["idx"],"complete":False}); continue
        best=min(PRACTICAL,key=lambda k:a[k]["spread"]); fastest=min(PRACTICAL,key=lambda k:a[k]["counts"]["outer"])
        ratio=g["spread"]/a[best]["spread"]; outer=g["counts"]["outer"]/a[fastest]["counts"]["outer"]
        lo,hi=g["spectrum"][0],g["spectrum"][-1]
        rows.append({"idx":x["idx"],"complete":bool(complete),"best_spectral":best,"best_spread":a[best]["spread"],
            "geometry_spread":g["spread"],"random_spread":ran["spread"],"lo":lo,"hi":hi,
            "spread_ratio":ratio,"best_outer":fastest,"outer_ratio":outer,"joint_gate":lo>=.5 and hi<=1.5 and ratio<=.75,
            "rank_pass":x["correction_rank"]<=x["np"]/4,"geometry_accepted":g["accepted"]})
    valid=[r for r in rows if "spread_ratio" in r]
    clauses={"all_complete":len(rows)==8 and all(r["complete"] for r in rows),
         "joint_count":sum(r["joint_gate"] for r in valid),
         "none_worse_1p25":len(valid)==8 and all(r["spread_ratio"]<=1.25 for r in valid),
         "outer":len(valid)==8 and all(r["outer_ratio"]<=1.1 for r in valid),
         "rank":len(valid)==8 and all(r["rank_pass"] for r in valid),
         "random_median":len(valid)==8 and statistics.median(r["geometry_spread"] for r in valid)<=statistics.median(r["random_spread"] for r in valid)}
    return {"rows":rows,"gates":clauses,"positive":bool(clauses["joint_count"]>=6 and all(v for k,v in clauses.items() if k!="joint_count"))}
def main(out):
    out=Path(out); out.mkdir(parents=True,exist_ok=False); start=now(); records=[]
    for idx in range(len(CASES)):
        path=out/f"case_{idx:02d}.json"
        cmd=[sys.executable,"-B",str(Path(__file__).resolve()),"--case",str(idx),str(path.resolve())]
        t=now()
        try:
            ret=subprocess.run(cmd,timeout=max(.001,min(25,300-(now()-start))),capture_output=True,text=True)
            if not path.exists(): dump(path,{"idx":idx,"fixture":CASES[idx],"status":"process_error","returncode":ret.returncode,"stderr":ret.stderr,"stdout":ret.stdout})
        except subprocess.TimeoutExpired: 
            if not path.exists(): dump(path,{"idx":idx,"fixture":CASES[idx],"status":"timeout"})
        records.append(json.loads(path.read_text()))
        print(idx,records[-1]["status"],round(now()-t,3),flush=True)
    summary=summarize(records)
    summary["total_wall_s"]=now()-start; summary["command"]="python -B studies/F06_001/run.py NEW_RECORD_DIR"
    summary["child_command_template"]="python -B studies/F06_001/run.py --case IDX ABS_RECORD_PATH"
    summary["model"]="ChatGPT; exact runtime model not independently confirmed"
    dump(out/"summary.json",summary)
    print(json.dumps(summary["gates"]))
if __name__=="__main__":
    if sys.argv[1]=="--case": child(int(sys.argv[2]),Path(sys.argv[3]))
    else: main(sys.argv[1])
