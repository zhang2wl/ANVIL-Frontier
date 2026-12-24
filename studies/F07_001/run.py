"""F07.001 clean-room Hex8 floating-point action screen."""
import os,sys,time,math,json,resource,subprocess,traceback,platform
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
CASES=[(n,nu,hetero) for n in (4,6) for nu in (.30,.49) for hetero in (False,True)]+[(8,.30,h) for h in (False,True)]
def now(): return time.perf_counter()
def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
def dump(p,x):
    with open(p,"x") as f: json.dump(x,f,allow_nan=False,separators=(",",":"))
def child(idx,out):
    resource.setrlimit(resource.RLIMIT_AS,(2**31,2**31))
    import numpy as np
    import scipy
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu
    from threadpoolctl import threadpool_info
    np.seterr(over="raise",invalid="raise",divide="raise",under="raise")
    u=2.**-53; uw=float(np.finfo(np.longdouble).eps)/2; floor=2.**-100
    assert np.finfo(np.longdouble).nmant>52 and np.finfo(float).nmant==52
    def gam(m,uu=u): return m*uu/(1-m*uu)
    def norm(x): return float(np.linalg.norm(np.asarray(x,dtype=float)))
    def safe(*xs):
        for x in xs:
            a=np.abs(x)
            if not np.isfinite(a).all() or np.any((a>0)&((a<2.**-400)|(a>2.**400))): raise ArithmeticError("unsafe normal-range value")
    def aligned(x):
        a=np.asarray(x); r=[v.as_integer_ratio() for v in a.ravel()]
        sh=max((b.bit_length()-1 for _,b in r),default=0)
        return np.array([int(v)<<(sh-(b.bit_length()-1)) for v,b in r],dtype=object).reshape(a.shape),sh
    def asfloat(I,s): return np.array([math.ldexp(int(v),-s) for v in I.ravel()]).reshape(I.shape)
    def error(v,I,s):
        J,t=aligned(v); w=max(s,t)
        return asfloat((J<<(w-t))-(I<<(w-s)),w)
    def seq(a):
        z=a[...,0].copy()
        for j in range(1,a.shape[-1]): z=z+a[...,j]
        return z
    def tree(a):
        while a.shape[-1]>1:
            n=a.shape[-1]; q=a[...,:2*(n//2):2]+a[...,1:2*(n//2):2]
            a=np.concatenate((q,a[...,-1:]),axis=-1) if n%2 else q
        return a[...,0]
    def ts(a,b):
        s=a+b; bb=s-a; e=(a-(s-bb))+(b-bb); return s,e
    def split(a):
        c=(2.**27+1)*a; hi=c-(c-a); return hi,a-hi
    def dot2(a,b):
        # a,b have broadcast-compatible shape (..., m).  Error-free transforms.
        h=a*b; ah,al=split(a); bh,bl=split(b)
        r=((ah*bh-h)+ah*bl+al*bh)+al*bl
        p=h[...,0].copy(); s=r[...,0].copy()
        for j in range(1,h.shape[-1]):
            p,q=ts(p,h[...,j]); s=s+(q+r[...,j])
        return p+s
    def k_element(h,nu,E):
        l=E*nu/((1+nu)*(1-2*nu)); m=E/(2*(1+nu))
        D=np.zeros((6,6)); D[:3,:3]=l; D[np.arange(3),np.arange(3)]+=2*m; D[3:,3:]=m*np.eye(3)
        K=np.zeros((24,24)); nodes=[(a,b,c) for a in (0,1) for b in (0,1) for c in (0,1)]
        for x in ((1-1/math.sqrt(3))/2,(1+1/math.sqrt(3))/2):
          for y in ((1-1/math.sqrt(3))/2,(1+1/math.sqrt(3))/2):
            for z in ((1-1/math.sqrt(3))/2,(1+1/math.sqrt(3))/2):
                B=np.zeros((6,24))
                for k,(a,b,c) in enumerate(nodes):
                    X=x if a else 1-x; Y=y if b else 1-y; Z=z if c else 1-z
                    dx=(2*a-1)*Y*Z/h; dy=X*(2*b-1)*Z/h; dz=X*Y*(2*c-1)/h
                    B[:,3*k:3*k+3]=[[dx,0,0],[0,dy,0],[0,0,dz],[dy,dx,0],[0,dz,dy],[dz,0,dx]]
                K+=h**3/8*(B.T@D@B)
        return (K+K.T)*.5
    class Mesh:
        def __init__(self,n,nu,hetero,perturb=False):
            self.n=n; N=n+1
            ij=np.array([(i,j,k) for i in range(N) for j in range(N) for k in range(N)])
            self.xyz=ij/n; self.ij=ij; self.nd=3*len(ij)
            self.free=np.ravel(np.flatnonzero(ij[:,0]>0)[:,None]*3+np.arange(3))
            self.fixed=np.setdiff1d(np.arange(self.nd),self.free)
            self.face=np.repeat(np.any((ij==0)|(ij==n),axis=1),3)
            elems=[]; mat=[]
            K0=k_element(1/n,nu,1.); K1=k_element(1/n,nu,1000.)
            Ks=[K0,K1]
            if perturb: Ks.append(K0+2.**-20*np.diag(np.diag(K0)))
            for i in range(n):
              for j in range(n):
               for k in range(n):
                ns=np.array([((i+a)*N+j+b)*N+k+c for a in (0,1) for b in (0,1) for c in (0,1)])
                elems.append(np.ravel(ns[:,None]*3+np.arange(3)))
                mat.append(2 if perturb and i==j==k==0 else int(hetero and all(n//4<=q<n-n//4 for q in (i,j,k))))
            self.conn=np.array(elems); self.mat=np.array(mat)
            self.K=np.array(Ks)[self.mat]; self.Kw=self.K.astype(np.longdouble)
            self.Ki,self.ks=aligned(np.array(Ks))
            self.Ki=self.Ki[self.mat]
            self.Li=np.stack([self.Ki[...,c::3].sum(axis=-1) for c in range(3)],axis=-1)
            self.L=asfloat(self.Li,self.ks)
            self.absK=abs(self.K); self.absL=abs(self.L)
            self.ncell=len(elems); self.rows=self.ncell*24
            incidence=[[] for _ in range(self.nd)]
            for k,d in enumerate(self.conn.ravel()): incidence[d].append(k)
            self.inc=np.full((self.nd,8),self.rows,dtype=int)
            for d,ls in enumerate(incidence): self.inc[d,:len(ls)]=ls
            self.csr=coo_matrix((self.K.ravel(),(np.broadcast_to(self.conn[:,:,None],self.K.shape).ravel(),np.broadcast_to(self.conn[:,None,:],self.K.shape).ravel())),shape=(self.nd,self.nd)).tocsr()
            self.csr.sum_duplicates(); self.csr.sort_indices()
            self.Kf=self.csr[self.free][:,self.free].tocsc(); self.diag=self.Kf.diagonal()
            assert np.all(self.diag>0)
            safe(self.K,self.L)
        def scatter(self,v,comp=False):
            a=np.concatenate((v.ravel(),np.zeros(1,dtype=v.dtype)))[self.inc]
            if not comp: return seq(a)
            p=a[:,0].copy(); s=np.zeros_like(p)
            for j in range(1,8): p,e=ts(p,a[:,j]); s=s+e
            return p+s
        def exact(self,x,parity=False):
            X,xs=aligned(x); P=X[self.conn]; ps=P[:,None,:]
            yi=(self.Ki@P[...,None])[...,0]
            S=(abs(self.Ki)@abs(P)[...,None])[...,0]
            Y=np.zeros(self.nd,dtype=object); SS=Y.copy()
            np.add.at(Y,self.conn.ravel(),yi.ravel()); np.add.at(SS,self.conn.ravel(),S.ravel())
            check=True
            if parity:
                t=P[:,:3]; centered=P-np.tile(t,(1,8))
                via=(self.Ki@centered[...,None])[...,0]+(self.Li@t[...,None])[...,0]
                check=bool(np.all(via==yi))
            return Y,SS,yi,S,self.ks+xs,check
        def wide(self,x): return self.scatter(seq(self.Kw*x[self.conn].astype(np.longdouble)[:,None,:]))
        def act(self,x,name,receipt=False):
            if name=="csr": return self.csr@x,{}
            p=x[self.conn]; pp=p[:,None,:]; prod=self.K*pp
            if name=="canonical": y=seq(prod)
            elif name=="pairwise": y=tree(prod)
            elif name in ("dot2","dot2_global"): y=dot2(self.K,pp)
            elif name=="wide_round": return self.wide(x).astype(float),{}
            elif name in ("candidate","drop"):
                t=p[:,:3]; tt=np.tile(t,(1,8)); d=p-tt; cd=self.K*d[:,None,:]; cp=self.L*t[:,None,:]
                y0=seq(np.concatenate((cd,cp),axis=-1)) if name=="candidate" else seq(cd)
                if name=="drop": return self.scatter(y0),{}
                if receipt: safe(p,d,prod,cd,cp,y0)
                mag=np.sum(abs(prod),axis=-1); cm=np.sum(abs(cd),axis=-1); lm=np.sum(abs(cp),axis=-1)
                ap=abs(p); at=abs(tt)
                ster=(p==tt)|(p==0)|(tt==0)|((np.signbit(p)==np.signbit(tt))&(ap>=.5*at)&(ap<=2*at))
                de=np.where(ster,0.,2*u*abs(d))
                bc=4*gam(27)*(cm+lm)+4*np.sum(self.absK*de[:,None,:],axis=-1)+8*u*lm
                bcan=4*gam(24)*mag
                chosen=bc<=.25*bcan; fallback=~chosen
                y=y0.copy()
                if np.any(fallback): y[fallback]=dot2(self.K[fallback],np.broadcast_to(pp,self.K.shape)[fallback])
                bf=4*u*abs(y)+8*gam(24)**2*mag
                bound=np.where(chosen,bc,bf)
                yg=self.scatter(y)
                bg=2*self.scatter(bound)+4*gam(8)*self.scatter(abs(y))
                meta={"fallback_rows":int(fallback.sum()),"rows":self.rows,"centered_rows":int(chosen.sum())}
                if receipt: meta.update(local=y,local_bound=bound,global_bound=bg,canonical_bound=bcan,center_bound=bc)
                return yg,meta
            else: raise ValueError(name)
            if receipt: safe(p,prod,y)
            return self.scatter(y,comp=name=="dot2_global"),{}
        def bytes(self):
            return int(sum(a.nbytes for a in (self.K,self.Kw,self.Ki,self.Li,self.L,self.absK,self.absL,self.conn,self.inc,self.csr.data,self.csr.indices,self.csr.indptr)))
    res={"idx":idx,"fixture":CASES[idx],"environment":{"python":sys.version,"numpy":np.__version__,"scipy":scipy.__version__,
        "platform":platform.platform(),"machine":platform.machine(),"longdouble_nmant":int(np.finfo(np.longdouble).nmant),
        "threadpools":[{k:v for k,v in p.items() if k!="filepath"} for p in threadpool_info()],
        "address_limit":resource.getrlimit(resource.RLIMIT_AS)},"probes":{},"solves":{},"status":"started"}
    def evaluate(M,x,name,primary=False,taper=False):
        t=now(); Y,S,yi,si,sh,par=M.exact(x,True); exact_s=now()-t
        Sg=asfloat(S,sh); Sl=asfloat(si,sh); scale=max(norm(Sg),floor); yn=norm(asfloat(Y,sh))
        t=now(); wide=M.wide(x); wide_s=now()-t
        wd=norm(error(wide,Y,sh))/scale; wpass=wd<=2*gam(32,uw)
        out={"primary":primary,"tapered":taper,"scale":scale,"oracle_norm":yn,"exact_parity":par,
             "wide_error_normalized":wd,"wide_oracle_pass":bool(wpass),"oracle_exact_s":exact_s,"oracle_wide_s":wide_s,"arms":{}}
        for arm in ("canonical","pairwise","dot2","dot2_global","wide_round","csr","candidate"):
            t=now(); y,meta=M.act(x,arm,True); dt=now()-t
            err=error(y,Y,sh); ee=norm(err)
            ar={"normalized":ee/scale,"absolute":ee,"norm_relative":ee/yn if yn else None,
                "face_abs":norm(err[M.face]),"interior_abs":norm(err[~M.face]),"clamp_abs":norm(err[M.fixed]),
                "free_abs":norm(err[M.free]),"free_normalized":norm(err[M.free])/max(norm(Sg[M.free]),floor),
                "elapsed_s":dt,"peak_rss_cumulative_kib":rss()}
            if arm=="candidate":
                le=abs(error(meta.pop("local"),yi,sh)); lb=meta.pop("local_bound")
                gb=meta.pop("global_bound"); bc=meta.pop("canonical_bound"); cb=meta.pop("center_bound")
                slackl=lb*(1+1e-12)+floor*Sl; slackg=gb*(1+1e-12)+floor*Sg
                ar.update(meta,local_under=int(np.sum(le>slackl)),global_under=int(np.sum(abs(err)>slackg)),
                    local_max_ratio=float(np.max(le/np.maximum(slackl,1e-300))),
                    global_max_ratio=float(np.max(abs(err)/np.maximum(slackg,1e-300))),
                    certificate_norm_relative=norm(gb)/scale,canonical_bound_norm=norm(bc),center_bound_norm=norm(cb),
                    operations={"center_dot_mult":27*M.rows,"center_dot_add":26*M.rows,
                     "subtractions":24*M.ncell,"fallback_dot2_rows":meta["fallback_rows"],"scatter_incidence":8*M.nd,
                     "bound_row_product_abs":M.rows*24,"bound_correction_abs":M.rows*3})
            out["arms"][arm]=ar
        a=out["arms"]; g=a["candidate"]["normalized"]; c=a["canonical"]["normalized"]
        best=min(a[k]["normalized"] for k in ("pairwise","dot2","dot2_global"))
        out.update(best_accurate_control=best,ten_x=bool(c>floor and g<=.1*c),
            best_2x=bool(g<=2*max(best,floor)),not_worse_2x=bool(g<=max(2*c,floor)),
            qualified=bool(par and wpass and a["candidate"]["local_under"]==0 and a["candidate"]["global_under"]==0))
        return out
    def solve_suite(M,xstar):
        Y,S,_,_,sh,_=M.exact(xstar); b=asfloat(Y,sh)[M.free]
        bn=norm(b); qr=float(b@xstar[M.free]); force=np.zeros(M.nd); force[M.free]=b
        def full(x):
            z=np.zeros(M.nd); z[M.free]=x; return z
        def qualify(x,success):
            xx=full(x); Y,_,_,_,sh,_=M.exact(xx)
            f=asfloat(Y,sh)
            Yf=Y[M.free]; re=error(b,Yf,sh); rr=norm(re)/bn
            q=float(b@x); qe=abs(q-qr)/max(abs(qr),1e-12)
            en=abs(float(x@f[M.free])-q)/max(abs(q),1e-12)
            load=force.copy(); load[M.fixed]=f[M.fixed]; ld=load.reshape(-1,3)
            fm=float(np.max(abs(ld.sum(axis=0))))/max(1.,float(np.sum(abs(ld))))
            mm=np.cross(M.xyz,ld); moment=float(np.max(abs(mm.sum(axis=0))))/max(1.,float(np.sum(abs(mm))))
            return {"true_exact":rr,"qoi":q,"qoi_relative":qe,"energy":en,"force_balance":fm,"moment_balance":moment,
                "accepted":bool(success and np.isfinite(x).all() and rr<=1e-8 and qe<=1e-5 and max(en,fm,moment)<=1e-6)}
        def wres(x): return b.astype(np.longdouble)-M.wide(full(x))[M.free]
        ref=qualify(xstar[M.free],True)
        res["solve_reference"]=ref; res["solve_negative"]={"zero":qualify(np.zeros_like(b),True),"scaled":qualify(1.01*xstar[M.free],True)}
        for arm in ("canonical","pairwise","dot2_global","candidate","csr","rr"):
            t=now(); x=np.zeros_like(b); r=b.copy(); z=r/M.diag; p=z.copy(); rho=float(r@z)
            counts={"matvec":0,"precond":1,"wider_residual":0,"restarts":0,"dot_reductions":1,"candidate_fallback_rows":0,"candidate_total_rows":0}
            trace=[{"iter":0,"recursive":1.,"true_wide":1.,"gap":0.}]; stop="cap"; success=False
            for it in range(1,601):
                q,m=M.act(full(p),"canonical" if arm=="rr" else arm)
                counts["matvec"]+=1; counts["candidate_fallback_rows"]+=m.get("fallback_rows",0); counts["candidate_total_rows"]+=m.get("rows",0)
                q=q[M.free]; pq=float(p@q); counts["dot_reductions"]+=1
                if not np.isfinite(pq) or pq<=0 or rho<=0: stop="breakdown"; break
                al=rho/pq; x+=al*p; r-=al*q; rn=norm(r)/bn
                tr={"iter":it,"recursive":rn}; wr=None
                if it%10==0 or rn<=1e-10 or it==600 or (arm=="rr" and it%25==0):
                    wr=wres(x); counts["wider_residual"]+=1; tr.update(true_wide=norm(wr)/bn,gap=norm(wr-r)/bn)
                trace.append(tr)
                if rn<=1e-10 and (arm!="rr" or norm(wr)/bn<=1e-10): stop="recursive_target"; success=True; break
                restart=arm=="rr" and (it%25==0 or rn<=1e-10)
                if restart:
                    r=wr.astype(float); counts["restarts"]+=1
                z=r/M.diag; counts["precond"]+=1; rho2=float(r@z); counts["dot_reductions"]+=1
                if not np.isfinite(rho2) or rho2<=0: stop="breakdown"; break
                p=z.copy() if restart else z+(rho2/rho)*p; rho=rho2
            ss=now()-t; t=now(); val=qualify(x,success); ac=now()-t
            res["solves"][arm]={**val,"status":stop,"counts":counts,"iterations":it,"trace":trace,
                "setup_s":0.,"solve_s":ss,"acceptance_s":ac,"peak_rss_cumulative_kib":rss()}
        t=now(); fac=splu(M.Kf); setup=now()-t
        for arm in ("direct_csr","iterative_refinement"):
            t=now(); x=np.zeros_like(b); trace=[]; its=0
            if arm=="direct_csr": x=fac.solve(b); its=1; trace.append({"iter":1,"true_wide":norm(wres(x))/bn})
            else:
                for it in range(1,6):
                    r=wres(x); x+=fac.solve(r.astype(float)); its=it
                    rr=norm(wres(x))/bn; trace.append({"iter":it,"true_wide":rr})
                    if rr<=1e-10: break
            ss=now()-t; t=now(); val=qualify(x,True); ac=now()-t
            res["solves"][arm]={**val,"status":"completed","iterations":its,"trace":trace,
                "counts":{"factor_solves":its,"wider_residual":1 if arm=="direct_csr" else 2*its},
                "setup_s":setup,"solve_s":ss,"acceptance_s":ac,"peak_rss_cumulative_kib":rss()}
    try:
        n,nu,h=CASES[idx]; t=now(); M=Mesh(n,nu,h); res["setup_s"]=now()-t
        res["ndof"]=M.nd; res["cells"]=M.ncell; res["visible_bytes_excludes_python_integer_payload"]=M.bytes()
        x,y,z=M.xyz.T; trans=np.array([1.,-.75,.5]); s=np.column_stack((np.sin(2*np.pi*x)*np.cos(np.pi*y),np.cos(2*np.pi*y)*np.sin(np.pi*z),np.sin(2*np.pi*z)*np.cos(np.pi*x)))
        for k in (10,20):
            p=trans+2.**-k*s; pr=n in (4,6) and nu==.30
            res["probes"][f"coherent_{k}"]=evaluate(M,p.ravel(),f"coherent_{k}",pr)
            if n<8: res["probes"][f"tapered_{k}"]=evaluate(M,(p*x[:,None]).ravel(),f"tapered_{k}",False,True)
        if n<8:
            probes={"translation":np.broadcast_to(trans,(len(x),3)).copy(),"rotation":np.column_stack((-y,x,np.zeros_like(x))),
                "random_sign":np.random.default_rng(702401+idx).choice([-1.,1.],size=(len(x),3)),
                "checkerboard":trans[None,:]*((-1.)**M.ij.sum(axis=1))[:,None],
                "amp_40":trans+2.**-40*s,"scale_up":2.**20*(trans+2.**-10*s),"scale_down":2.**-20*(trans+2.**-10*s)}
            for k,p in probes.items(): res["probes"][k]=evaluate(M,p.ravel(),k)
        if idx==0:
            P=Mesh(n,nu,False,True); px=np.tile(trans,len(x))
            o=evaluate(P,px,"perturbed"); ydrop,_=P.act(px,"drop")
            YY,SS,_,_,sh,_=P.exact(px); e=norm(error(ydrop,YY,sh)); true=norm(asfloat(YY,sh))
            b=o["arms"]["candidate"]["certificate_norm_relative"]*o["scale"]
            res["negative_leakage"]={"retained":o,"omitted_absolute":e,"omitted_norm_relative":e/max(true,floor),
                "rejected":bool(true>0 and e/true>.5 and e>b and o["qualified"])}
        if n==4: solve_suite(M,((trans+2.**-10*s)*x[:,None]).ravel())
        res["status"]="completed"
    except Exception as ex:
        res["status"]="error"; res["error"]=type(ex).__name__+": "+str(ex); res["traceback"]=traceback.format_exc()
    res["peak_rss_kib"]=rss(); dump(out,res)
def main(out):
    out=Path(out); out.mkdir(parents=True,exist_ok=False); start=now(); records=[]
    for i in range(len(CASES)):
        path=out/f"case_{i:02d}.json"; cmd=[sys.executable,"-B",str(Path(__file__).resolve()),"--case",str(i),str(path.resolve())]; t=now()
        try:
            r=subprocess.run(cmd,timeout=max(.001,min(30,300-(now()-start))),capture_output=True,text=True)
            if not path.exists(): dump(path,{"idx":i,"fixture":CASES[i],"status":"process_error","stderr":r.stderr,"stdout":r.stdout,"returncode":r.returncode})
        except subprocess.TimeoutExpired:
            if not path.exists(): dump(path,{"idx":i,"fixture":CASES[i],"status":"timeout"})
        records.append(json.loads(path.read_text())); print(i,records[-1]["status"],round(now()-t,2),flush=True)
    primary=[]; bad=[]; invalid=[]; solve_bad=[]; probes=0
    for r in records:
        for k,p in r.get("probes",{}).items():
            probes+=1
            if p["primary"]: primary.append({"idx":r["idx"],"probe":k,"canonical":p["arms"]["canonical"]["normalized"],
                "candidate":p["arms"]["candidate"]["normalized"],"best":p["best_accurate_control"],
                "ten_x":p["ten_x"],"best_2x":p["best_2x"],"qualified":p["qualified"],"fallback_rows":p["arms"]["candidate"]["fallback_rows"],"rows":p["arms"]["candidate"]["rows"]})
            if not p["not_worse_2x"]: bad.append([r["idx"],k])
            if not p["qualified"]: invalid.append([r["idx"],k])
        if r["fixture"][0]==4:
            if not r.get("solve_reference",{}).get("accepted"): solve_bad.append([r["idx"],"reference"])
            for k,v in r.get("solves",{}).items():
                if not v["accepted"]: solve_bad.append([r["idx"],k])
            if len(r.get("solves",{}))!=8: solve_bad.append([r["idx"],"missing"])
    neg=records[0].get("negative_leakage",{}).get("rejected",False)
    solneg=all(not r.get("solve_negative",{}).get(k,{"accepted":True})["accepted"] for r in records[:4] for k in ("zero","scaled"))
    summary={"primary":primary,"joint_pass":sum(p["ten_x"] and p["best_2x"] and p["qualified"] for p in primary),
        "probe_count":probes,"deterioration":bad,"invalid_oracle_certificate":invalid,"solve_failures":solve_bad,
        "negative_leakage_rejected":neg,"solve_negative_rejected":solneg,"all_completed":all(r["status"]=="completed" for r in records),
        "wall_s":now()-start,"command":"python -B studies/F07_001/run.py NEW_RECORD_DIR","model":"exact runtime model unverified"}
    dump(out/"summary.json",summary); print(json.dumps({k:v for k,v in summary.items() if k!="primary"}),flush=True)
if __name__=="__main__":
    if sys.argv[1]=="--case": child(int(sys.argv[2]),Path(sys.argv[3]))
    else: main(sys.argv[1])
