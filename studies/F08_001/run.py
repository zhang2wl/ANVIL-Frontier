"""F08.001 clean-room periodic Hex8 structured reference/defect rank screen."""
import os,sys,time,math,json,resource,subprocess,traceback,platform,itertools
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
CASES=[(n,c,"block") for n in (6,8,12) for c in (10,1000)]+[(12,1000,"central"),(6,1000,"two"),(6,1000,"layer"),(6,1000,"checker")]
def now(): return time.perf_counter()
def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
def dump(p,x):
    with open(p,"x") as f: json.dump(x,f,allow_nan=False,separators=(",",":"))
def child(idx,out):
    resource.setrlimit(resource.RLIMIT_AS,(2**31,2**31))
    import numpy as np
    import scipy as sp
    from scipy import linalg as la
    from scipy.sparse import coo_matrix,csr_matrix,kron,eye
    from scipy.sparse.linalg import splu
    from threadpoolctl import threadpool_info
    n,contrast,pattern=CASES[idx]; N=n**3; nd=3*N; cap=450
    res={"idx":idx,"fixture":CASES[idx],"primary":idx<6,"status":"started","arms":{},
         "environment":{"python":sys.version,"numpy":np.__version__,"scipy":sp.__version__,"platform":platform.platform(),
         "threadpools":[{k:v for k,v in p.items() if k!="filepath"} for p in threadpool_info()],"address_limit":resource.getrlimit(resource.RLIMIT_AS)}}
    def norm(x): return float(la.norm(np.asarray(x)))
    def snorm(a): return norm(a.data)
    def sbytes(a): return int(a.data.nbytes+a.indices.nbytes+a.indptr.nbytes)
    def Q(x):
        shape=np.asarray(x).shape
        y=np.asarray(x).reshape(-1,3).copy(); y-=y.mean(axis=0); return y.reshape(shape)
    def pin(A):
        fac=splu(A[3:,3:].tocsc())
        def solve(b): return Q(np.r_[np.zeros(3),fac.solve(b[3:])])
        return solve,int(fac.L.nnz+fac.U.nnz),sbytes(fac.L.tocsr())+sbytes(fac.U.tocsr())
    local=np.array(list(itertools.product((0,1),repeat=3)))
    def elem(h):
        nu=.30; E=1.; l=E*nu/((1+nu)*(1-2*nu)); m=E/(2*(1+nu))
        D=np.zeros((6,6)); D[:3,:3]=l; D[np.arange(3),np.arange(3)]+=2*m; D[3:,3:]=m*np.eye(3)
        K=np.zeros((24,24)); g=((1-1/math.sqrt(3))/2,(1+1/math.sqrt(3))/2)
        for x,y,z in itertools.product(g,repeat=3):
            B=np.zeros((6,24))
            for k,(a,b,c) in enumerate(local):
                X=x if a else 1-x; Y=y if b else 1-y; Z=z if c else 1-z
                dx=(2*a-1)*Y*Z/h; dy=X*(2*b-1)*Z/h; dz=X*Y*(2*c-1)/h
                B[:,3*k:3*k+3]=[[dx,0,0],[0,dy,0],[0,0,dz],[dy,dx,0],[0,dz,dy],[dz,0,dx]]
            K+=h**3/8*(B.T@D@B)
        return (K+K.T)*.5
    def fixture_mask(ijk):
        if pattern=="block": return np.all((ijk>=np.array([1,2,1]))&(ijk<np.array([3,4,3])),axis=1)
        if pattern=="central": return np.all((ijk>=4)&(ijk<8),axis=1)
        if pattern=="two": return np.all(ijk<2,axis=1)|np.all((ijk>=3)&(ijk<5),axis=1)
        if pattern=="layer": return ijk[:,0]==2
        if pattern=="checker": return ijk.sum(axis=1)%2==0
        raise ValueError(pattern)
    def nindex(a,m): return (a[...,0]*m+a[...,1])*m+a[...,2]
    def assembly(conn,ke,weights):
        val=(weights[:,None,None]*ke[None,:,:]).ravel()
        rows=np.broadcast_to(conn[:,:,None],(len(conn),24,24)).ravel()
        cols=np.broadcast_to(conn[:,None,:],(len(conn),24,24)).ravel()
        A=coo_matrix((val,(rows,cols)),shape=(nd,nd)).tocsr(); A.sum_duplicates(); A.eliminate_zeros(); A.sort_indices()
        return A
    def spectrum_pair(Dhalf,D,Omega):
        U=Dhalf@Omega; mat=np.eye(len(D))+U@U.T
        ev=la.eigvalsh((np.eye(len(D))+D),mat)
        return np.r_[1.,ev]
    try:
        start=now(); ijk=np.array(list(itertools.product(range(n),repeat=3))); xyz=ijk/n
        conn=np.ravel((nindex((ijk[:,None,:]+local[None,:,:])%n,n)[:,:,None]*3+np.arange(3)).reshape(N,24),order="C").reshape(N,24)
        ke=elem(1/n); mask=fixture_mask(ijk); changed=conn[mask]
        K0=assembly(conn,ke,np.ones(N)); Delta=assembly(changed,ke,np.full(len(changed),contrast-1.))
        K=(K0+Delta).tocsr(); K.sort_indices(); S=np.unique(changed.ravel())
        trans=np.tile(np.eye(3),(N,1))
        def audit_matrix(A):
            return {"symmetry":snorm(A-A.T)/snorm(A),"null_relative":norm(A@trans)/snorm(A)}
        audits={name:audit_matrix(A) for name,A in (("K0",K0),("K",K))}
        assert all(max(a.values())<=1e-10 for a in audits.values())
        res.update(ndof=nd,changed_cells=int(mask.sum()),support_dof=len(S),support_fraction=len(S)/nd,
                   assembly_s=now()-start,matrix_audit=audits,assembled_bytes=sum(sbytes(A) for A in (K0,Delta,K)))
        # Independent periodic stencil, from local hex offsets.
        t=now(); st={}
        for a in range(8):
          for b in range(8):
            off=tuple(local[a]-local[b])
            st.setdefault(off,np.zeros((3,3)))
            st[off]+=ke[3*a:3*a+3,3*b:3*b+3]
        kern=np.zeros((n,n,n,3,3))
        rr=[]; cc=[]; vv=[]
        for off,block in st.items():
            kern[tuple(np.array(off)%n)]+=block
            col=nindex((ijk-np.array(off))%n,n)
            rr.append(np.broadcast_to(np.arange(nd).reshape(N,3,1),(N,3,3)).ravel())
            cc.append(np.broadcast_to((3*col[:,None]+np.arange(3))[:,None,:],(N,3,3)).ravel())
            vv.append(np.broadcast_to(block,(N,3,3)).ravel())
        Kst=coo_matrix((np.concatenate(vv),(np.concatenate(rr),np.concatenate(cc))),shape=(nd,nd)).tocsr()
        kd=snorm(K0-Kst)
        Kh=np.fft.fftn(kern,axes=(0,1,2))
        herm=norm((Kh-Kh.swapaxes(-1,-2).conj()).ravel())/norm(Kh.ravel())
        Kh=(Kh+Kh.swapaxes(-1,-2).conj())*.5
        zratio=norm(Kh[0,0,0])/max(norm(Kh.reshape(-1,9),),1e-300)
        flat=Kh.reshape(N,3,3); e,V=np.linalg.eigh(flat[1:]); assert herm<=1e-10 and zratio<=1e-10 and e.min()>0
        invh=np.zeros_like(flat); invh[1:]=(V*(1./e)[:,None,:])@V.swapaxes(-1,-2).conj()
        invh=invh.reshape(n,n,n,3,3); normG=1./float(e.min())
        fft_count={"vectors":0,"forward_scalar":0,"inverse_scalar":0}
        def G(b,wrong=False):
            fft_count["vectors"]+=1; fft_count["forward_scalar"]+=3; fft_count["inverse_scalar"]+=3
            bh=np.fft.fftn(np.asarray(b).reshape(n,n,n,3),axes=(0,1,2))
            yh=np.einsum("...ab,...b->...a",invh,bh)
            if wrong: yh[0,0,0]=bh[0,0,0]
            y=np.fft.ifftn(yh,axes=(0,1,2))
            if norm(y.imag.ravel())>1e-10*max(norm(y.real.ravel()),1e-300): raise ArithmeticError("imaginary leakage")
            return y.real.ravel() if wrong else Q(y.real.ravel())
        fft_setup=now()-t; res["FFT"]={"setup_s":fft_setup,"symbol_hermitian":herm,"zero_block_relative":zratio,
            "lambda_min":float(e.min()),"lambda_max":float(e.max()),"norm_G":normG,"K0_stencil_F":kd,
            "symbol_bytes":int(Kh.nbytes+invh.nbytes+kern.nbytes),"stencil_bytes":sbytes(Kst),
            "symbol_forward_scalar_ffts":9}
        rng=np.random.default_rng(802901+idx)
        probes=[Q(rng.standard_normal(nd)) for _ in range(3)]
        ref0=None
        if n==6:
            t=now(); ref0,nnz,byt=pin(K0); res["FFT"]["direct_K0_setup_s"]=now()-t; res["FFT"]["direct_K0_factor_bytes"]=byt
        parity=[]
        for v in probes:
            g=G(v); rec={"K0G":norm(K0@g-v)/norm(v),"GK0":norm(G(K0@v)-v)/norm(v)}
            if ref0 is not None: rec["pin_direct"]=norm(g-ref0(v))/norm(ref0(v))
            parity.append(rec)
        zero=norm(G(trans[:,0]))/norm(trans[:,0]); wrong=norm(G(trans[:,0],True))/norm(trans[:,0])
        res["FFT"].update(parity=parity,parity_pass=bool(all(max(a.values())<=1e-10 for a in parity) and zero<=1e-10),
             true_zero_ratio=zero,wrong_zero_ratio=wrong,audit_fft_vectors=fft_count["vectors"])
        assert res["FFT"]["parity_pass"]
        res["negative"]={"wrong_zero_rejected":wrong>1e-10,"incompatible_rhs_rejected":norm(trans[:,0]-Q(trans[:,0]))/norm(trans[:,0])>1e-10}
        if idx==0:
            soft=assembly(changed,ke,np.full(len(changed),-.9))[S][:,S].toarray()
            es=la.eigvalsh(soft); res["negative"]["soft_min_eig"]=float(es[0]); res["negative"]["soft_rejected"]=bool(es[0]<-1e-11*np.max(abs(es)))
        # Manufactured load and independently summed element action.
        x,y,z=xyz.T; rs=np.random.default_rng(802401+idx)
        xstar=Q((np.column_stack((np.sin(2*np.pi*x)*np.cos(2*np.pi*y),
                                  np.cos(2*np.pi*y)*np.sin(2*np.pi*z),
                                  np.sin(2*np.pi*z)*np.cos(2*np.pi*x)))+.1*rs.standard_normal((N,3))).ravel())
        b=Q(K@xstar); bn=norm(b); qstar=float(b@xstar); kew=ke.astype(np.longdouble); mult=np.where(mask,contrast,1).astype(np.longdouble)
        def independent(v):
            p=v[conn].astype(np.longdouble)
            y=mult[:,None]*np.sum(kew[None,:,:]*p[:,None,:],axis=-1)
            out=np.zeros(nd,dtype=np.longdouble); np.add.at(out,conn.ravel(),y.ravel()); return out
        def qualify(v,success,qref):
            raw=K@v; rr=norm(b-raw)/bn; ir=norm(np.asarray(b,dtype=np.longdouble)-independent(v))/bn
            q=float(b@v); qe=abs(q-qref)/max(abs(qref),1e-12)
            en=abs(float(v@raw)-q)/max(abs(q),1e-12)
            vm=norm(v-Q(v))/max(norm(v),1e-300)
            eq=max(float(np.max(abs(a.reshape(-1,3).sum(axis=0))))/max(1.,float(np.sum(abs(a)))) for a in (b,raw))
            return {"true_residual":rr,"independent_element_residual":ir,"qoi":q,"qoi_error":qe,"energy":en,"mean_relative":vm,
                "force_balance":eq,"accepted":bool(success and np.isfinite(v).all() and max(rr,ir)<=1e-8 and qe<=1e-5 and en<=1e-6 and vm<=1e-10 and eq<=1e-6)}
        t=now(); direct,nz,byt=pin(K); ds=now()-t
        t=now(); xref=direct(b); stime=now()-t; qref=float(b@xref); t=now(); ref=qualify(xref,True,qstar); at=now()-t
        res["arms"]["direct"]={**ref,"setup_s":ds,"solve_s":stime,"acceptance_s":at,"factor_nnz":nz,"factor_bytes":byt,
            "xstar_relative":norm(xref-xstar)/norm(xstar),"peak_rss_cumulative_kib":rss(),"counts":{"factor_solves":1}}
        res["manufactured"]=qualify(xstar,True,qref)
        res["negative"]["zero_solution"]=qualify(np.zeros(nd),True,qref)
        res["negative"]["scaled_solution"]=qualify(1.01*xref,True,qref)
        if not ref["accepted"] or not res["manufactured"]["accepted"]: raise ArithmeticError("reference failed")
        def pc_audit(M):
            a,c=probes[:2]; ma=M(a); mc=M(c)
            sym=abs(float(a@mc-c@ma))/max(abs(float(a@mc)),abs(float(c@ma)),norm(a)*norm(mc),1e-300)
            return {"symmetry_relative":sym,"positive":bool(a@ma>0 and c@mc>0),"mean":norm(ma-Q(ma))/max(norm(ma),1e-300)}
        def pcg(name,M,setup,extra=None):
            t=now(); f0=fft_count["vectors"]; pa=pc_audit(M); audtime=now()-t; audit_fft=fft_count["vectors"]-f0
            if not (pa["symmetry_relative"]<=1e-10 and pa["positive"] and pa["mean"]<=1e-10):
                res["arms"][name]={"accepted":False,"pc_audit":pa,"status":"pc_audit_failed"}; return
            t=now(); f0=fft_count["vectors"]; x=np.zeros(nd); r=b.copy(); z=M(r); p=z.copy(); rho=float(r@z)
            cnt={"outer_matrix":0,"true_residual_matrix":0,"precond":1,"dot_reductions":1,"norms":0}
            trace=[[0,1.,1.,0.]]; success=False; status="cap"
            for it in range(1,1001):
                q=Q(K@p); cnt["outer_matrix"]+=1; pq=float(p@q); cnt["dot_reductions"]+=1
                if pq<=0 or rho<=0 or not np.isfinite(pq): status="breakdown"; break
                al=rho/pq; x=Q(x+al*p); r=Q(r-al*q)
                tr=b-K@x; cnt["true_residual_matrix"]+=1
                rn=norm(r)/bn; tn=norm(tr)/bn; gap=norm(tr-r)/bn; cnt["norms"]+=3
                trace.append([it,rn,tn,gap])
                if rn<=1e-10: success=True; status="recursive_target"; break
                z=M(r); cnt["precond"]+=1; rrho=float(r@z); cnt["dot_reductions"]+=1
                if rrho<=0 or not np.isfinite(rrho): status="breakdown"; break
                p=Q(z+(rrho/rho)*p); rho=rrho
            solv=now()-t; cnt["fft_vector_solves"]=fft_count["vectors"]-f0
            t=now(); val=qualify(x,success,qref); accept=now()-t
            res["arms"][name]={**(extra or {}),**val,"setup_s":setup,"pc_audit_s":audtime,"pc_audit_fft_vectors":audit_fft,
                "pc_audit":pa,"status":status,"iterations":it,"trace_columns":["iter","recursive","true_sparse","gap"],"trace":trace,
                "counts":cnt,"solve_s":solv,"acceptance_s":accept,"peak_rss_cumulative_kib":rss()}
        pcg("green",G,fft_setup,{"standalone_setup_s":res["assembly_s"]+fft_setup})
        t=now(); j=1./np.sqrt(K.diagonal()); js=now()-t
        pcg("green_jacobi",lambda r:Q(j*G(j*Q(r))),fft_setup+js,{"diag_setup_s":js,"diag_bytes":j.nbytes})
        # Periodic Galerkin V-cycle.
        mgwork={"matrix":0,"coarse_solves":0,"smooth_steps":0,"restriction":0,"prolongation":0}
        mgstats=[]
        def buildmg(A,m):
            t=now(); dg=A.diagonal(); assert np.all(dg>0)
            if m<=3 or m%2:
                solve,fnz,fb=pin(A); mgstats.append({"n":m,"coarse_factor_nnz":fnz,"bytes":sbytes(A)+fb,"setup_s":now()-t})
                def coarse(r): mgwork["coarse_solves"]+=1; return solve(Q(r))
                return coarse
            mc=m//2; coords=np.array(list(itertools.product(range(m),repeat=3)))
            base=coords//2; frac=(coords%2)*.5
            rows=[]; cols=[]; vals=[]
            for o in local:
                ww=np.prod(np.where(o==1,frac,1.-frac),axis=1)
                ids=np.flatnonzero(ww>0); rows.extend(ids.tolist()); cols.extend(nindex((base[ids]+o)%mc,mc).tolist()); vals.extend(ww[ids].tolist())
            P=kron(coo_matrix((vals,(rows,cols)),shape=(m**3,mc**3)).tocsr(),eye(3,format="csr"),format="csr")
            Ac=(P.T@A@P).tocsr(); Ac=(Ac+Ac.T)*.5; Ac.eliminate_zeros()
            J=.9/dg/np.max(np.asarray(abs(A).sum(axis=1)).ravel()/dg)
            mgstats.append({"n":m,"bytes":sbytes(A)+sbytes(P)+J.nbytes,"coarse_nnz":Ac.nnz,"setup_s":now()-t,
                "transfer_constant_error":float(np.max(abs(np.asarray(P.sum(axis=1)).ravel()-1)))})
            coarse=buildmg(Ac,mc)
            def mv(r):
                z=np.zeros_like(r)
                for _ in range(2): z=Q(z+J*(r-A@z)); mgwork["matrix"]+=1; mgwork["smooth_steps"]+=1
                rc=Q(P.T@(r-A@z)); mgwork["matrix"]+=1; mgwork["restriction"]+=1
                z=Q(z+P@coarse(rc)); mgwork["prolongation"]+=1
                for _ in range(2): z=Q(z+J*(r-A@z)); mgwork["matrix"]+=1; mgwork["smooth_steps"]+=1
                return z
            return mv
        t=now(); mg=buildmg(K,n); mt=now()-t
        pcg("gmg",mg,mt,{"levels":mgstats,"visible_hierarchy_bytes":sum(s["bytes"] for s in mgstats)})
        res["arms"]["gmg"]["hierarchy_work_inc_pc_audit"]=mgwork.copy()
        if len(S)>cap:
            res["defect"]={"blocked":True,"reason":"support exceeds frozen local dense cap","support_dof":len(S),"cap":cap}
            res["status"]="completed"; res["peak_rss_kib"]=rss(); dump(out,res); return
        # Local factor from positive defect on the actual periodic support.
        t=now(); A=Delta[S][:,S].toarray(); evals,V=la.eigh((A+A.T)*.5); scale=max(np.max(abs(evals)),1e-300)
        if evals[0]<-1e-11*scale: raise ArithmeticError("negative defect")
        ii=np.flatnonzero(evals>1e-11*scale)[::-1]; C=np.sqrt(evals[ii])[:,None]*V[:,ii].T
        r=len(ii); k=r//2; assert k>0
        rep=norm(A-C.T@C); cpar=rep/max(norm(A),1e-300); ct=norm(C@trans[S])/max(norm(C),1e-300)
        assert cpar<=1e-10 and ct<=1e-10
        factor_s=now()-t; res["defect"]={"rank":r,"rank_budget":k,"support_dof":len(S),"factor_s":factor_s,
            "local_stiffness_eigs":evals.tolist(),"C_bytes":C.nbytes,"local_dense_bytes":A.nbytes,"parity":cpar,
            "absolute_parity_F":rep,"translation_defect":ct}
        t=now(); gker=np.fft.ifftn(invh,axes=(0,1,2)); imag=norm(gker.imag.ravel())/norm(gker.real.ravel()); assert imag<=1e-10
        gc=gker.real; snodes=ijk[S//3]; off=(snodes[:,None,:]-snodes[None,:,:])%n
        GS=gc[off[...,0],off[...,1],off[...,2],(S%3)[:,None],(S%3)[None,:]]
        GS=(GS+GS.T)*.5; kernel_s=now()-t
        trace_total=float(np.sum(GS*(C.T@C))); res["defect"].update(kernel_setup_s=kernel_s,kernel_scalar_iffts=9,
             kernel_bytes=int(gker.nbytes+GS.nbytes),kernel_imag_relative=imag,trace_total=trace_total)
        def make_W(F):
            W=np.empty((nd,F.shape[1])); e=np.zeros(nd)
            for i in range(F.shape[1]):
                e[S]=F[:,i]; W[:,i]=G(e)
            return W
        arms={}
        def corr(name,Omega,W=None,extra_s=0.,probe_cost=None):
            begin=now(); before=fft_count["vectors"]; F=C.T@Omega
            if W is None: W=make_W(F)
            T=np.eye(F.shape[1])+F.T@W[S,:]; T=(T+T.T)*.5; L=la.cho_factor(T,lower=True)
            set_s=now()-begin+extra_s; fprobes=fft_count["vectors"]-before
            t=now(); trace_captured=float(np.sum(GS*(F@F.T)))
            tres=float(np.sum(GS*(C.T@C-F@F.T)))
            slack=normG*(kd+rep+snorm(K-(K0+Delta)))+1e-8*(1+abs(trace_total)+abs(trace_captured))
            bound=1+max(0.,tres)+slack
            cert=now()-t
            def M(b):
                y=G(b); return Q(y-W@la.cho_solve(L,F.T@y[S]))
            meta={"setup_s":set_s,"certificate_s":cert,"shared_fft_setup_s":fft_setup,"shared_local_factor_s":factor_s,
                "shared_kernel_setup_s":kernel_s,"charged_probe_vectors":fprobes if probe_cost is None else probe_cost,
                "actual_new_probes":fprobes,"rank":F.shape[1],"certified_upper":bound,"trace_residual":tres,"trace_captured":trace_captured,"certificate_slack":slack,
                "visible_correction_bytes":sum(a.nbytes for a in (Omega,F,W,T,L[0])),
                "orthogonality":norm(Omega.T@Omega-np.eye(Omega.shape[1])),
                "standalone_setup_s":res["assembly_s"]+fft_setup+factor_s+kernel_s+set_s+cert}
            arms[name]={"F":F,"W":W,"Omega":Omega,"M":M,"meta":meta}; return arms[name]
        # Fixed geometry/random before measuring full spectrum.
        geo=corr("local",np.eye(r)[:,:k]); tr=now(); O=np.linalg.qr(np.random.default_rng(803401+idx).standard_normal((r,k)),mode="reduced")[0]; qr=now()-tr
        ran=corr("random",O,extra_s=qr)
        for name,a in (("local",geo),("random",ran)):
            pcg(name,a["M"],a["meta"]["setup_s"],a["meta"])
        # Full Woodbury control and exact optimal-rank oracle.
        full=corr("woodbury",np.eye(r)); t=now(); Wf=full["W"]; D=C@Wf[S,:]; D=(D+D.T)*.5
        dd,U=la.eigh(D); assert dd[0]>0
        Dhalf=(U*np.sqrt(dd))@U.T; de=now()-t
        Dpar=norm(D-C@GS@C.T)/norm(D); ddesc=dd[::-1]
        res["defect"].update(D_eigs_desc=ddesc.tolist(),D_parity_GS=Dpar,D_eigensolve_s=de,optimal_rank_lower_bound=1+float(ddesc[k]),
            rank_needed_for_3=int(np.sum(dd>2)),full_probe_count=r,D_bytes=D.nbytes)
        t=now(); fw=fft_count["vectors"]; val=full["M"](b); ft=now()-t; t=now(); qual=qualify(val,True,qref); at=now()-t
        res["arms"]["woodbury"]={**full["meta"],**qual,"solve_s":ft,"acceptance_s":at,"direct_relative":norm(val-xref)/norm(xref),
            "counts":{"fft_vector_solves":fft_count["vectors"]-fw},"peak_rss_cumulative_kib":rss()}
        t=now(); Ostar=U[:,::-1][:,:k].copy(); Wstar=Wf@Ostar; op=now()-t
        opt=corr("optimal",Ostar,Wstar,extra_s=full["meta"]["setup_s"]+de+op,probe_cost=r)
        pcg("optimal",opt["M"],opt["meta"]["setup_s"],opt["meta"])
        t=now()
        for name in ("local","random","optimal","woodbury"):
            a=arms[name]; ev=spectrum_pair(Dhalf,D,a["Omega"]); upper=float(ev.max()); lower=float(ev.min()); cert=a["meta"]["certified_upper"]
            res["arms"][name].update(spectrum=ev.tolist(),eigen_min=lower,eigen_max=upper,spectral_spread=upper/lower,
                bound_not_underestimated=bool(upper<=cert*(1+1e-8)),spectrum_positive=bool(lower>0))
        res["defect"]["spectrum_diagnostics_s"]=now()-t
        res["defect"]["oracle_formula_relative"]=abs(res["arms"]["optimal"]["eigen_max"]-(1+float(ddesc[k])))/(1+float(ddesc[k]))
        res["defect"]["full_spectrum_max_deviation"]=float(np.max(abs(np.array(res["arms"]["woodbury"]["spectrum"])-1.)))
        res["status"]="completed"
    except Exception as ex:
        res["status"]="error"; res["error"]=type(ex).__name__+": "+str(ex); res["traceback"]=traceback.format_exc()
    res["peak_rss_kib"]=rss(); dump(out,res)
def main(out):
    out=Path(out); out.mkdir(parents=True,exist_ok=False); start=now(); records=[]
    for i in range(len(CASES)):
        p=out/f"case_{i:02d}.json"; cmd=[sys.executable,"-B",str(Path(__file__).resolve()),"--case",str(i),str(p.resolve())]; t=now()
        try:
            ret=subprocess.run(cmd,timeout=max(.001,min(28,300-(now()-start))),capture_output=True,text=True)
            if not p.exists(): dump(p,{"idx":i,"fixture":CASES[i],"status":"process_error","returncode":ret.returncode,"stderr":ret.stderr,"stdout":ret.stdout})
        except subprocess.TimeoutExpired:
            if not p.exists(): dump(p,{"idx":i,"fixture":CASES[i],"status":"timeout"})
        records.append(json.loads(p.read_text())); print(i,records[-1]["status"],round(now()-t,3),flush=True)
    rows=[]; failures=[]
    required=("direct","green","green_jacobi","gmg","local","random","woodbury","optimal")
    for x in records:
        a=x.get("arms",{}); d=x.get("defect",{}); g=a.get("local",{})
        bad=[k for k in required if not a.get(k,{}).get("accepted")]
        if d.get("blocked"): bad=[k for k in ("direct","green","green_jacobi","gmg") if not a.get(k,{}).get("accepted")]
        if bad: failures.append({"idx":x["idx"],"arms":bad})
        complete=bool(x.get("status")=="completed" and not bad and x.get("FFT",{}).get("parity_pass") and x.get("manufactured",{}).get("accepted") and not x.get("negative",{}).get("zero_solution",{"accepted":True})["accepted"] and not x.get("negative",{}).get("scaled_solution",{"accepted":True})["accepted"])
        if x["idx"]==0: complete=complete and x.get("negative",{}).get("soft_rejected",False)
        complete=complete and x.get("negative",{}).get("wrong_zero_rejected",False) and x.get("negative",{}).get("incompatible_rhs_rejected",False)
        if "eigen_max" in g:
            parity=d["parity"]<=1e-10 and d["D_parity_GS"]<=1e-10 and d["oracle_formula_relative"]<=1e-8 and d["full_spectrum_max_deviation"]<=1e-8
            cert=all(a[z]["bound_not_underestimated"] and a[z]["spectrum_positive"] for z in ("local","random","woodbury","optimal"))
            direct_par=(x["fixture"][0]!=6 or a["woodbury"]["direct_relative"]<=1e-10)
            complete=complete and parity and cert and direct_par
            rows.append({"idx":x["idx"],"complete":bool(complete),"support":d["support_dof"],"rank":d["rank"],"k":d["rank_budget"],
                "rank_needed":d["rank_needed_for_3"],"optimal_lower":d["optimal_rank_lower_bound"],"certificate":g["certified_upper"],
                "actual":g["eigen_max"],"random_actual":a["random"]["eigen_max"],"joint_gate":bool(complete and g["certified_upper"]<=3 and d["rank_budget"]<=d["rank"]//2),
                "candidate_accepted":g["accepted"],"all_certificates_cover":cert,"woodbury_direct_relative":a["woodbury"]["direct_relative"]})
        else: rows.append({"idx":x["idx"],"complete":bool(complete),"blocked":d.get("blocked",False)})
    summary={"rows":rows,"primary_joint_hits":sum(r.get("joint_gate",False) for r in rows[:6]),
        "all_primary_complete":all(r["complete"] and "certificate" in r for r in rows[:6]),"failed_arms":failures,
        "wall_s":now()-start,"command":"python -B studies/F08_001/run.py NEW_RECORD_DIR","model":"exact runtime model unverified"}
    dump(out/"summary.json",summary); print(json.dumps(summary))
if __name__=="__main__":
    if sys.argv[1]=="--case": child(int(sys.argv[2]),Path(sys.argv[3]))
    else: main(sys.argv[1])
