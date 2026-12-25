"""F08.003 clean-room material-layer partial Fourier reference and defect rank screen."""
import os,sys,time,math,json,resource,subprocess,traceback,platform,itertools
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
CASES=[(n,c,"layer_patch") for n in (4,6,8) for c in (10,1000)]+[(6,1000,"pure_layer"),(6,1000,"isolated"),(6,1000,"hole"),(6,1000,"checker")]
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
    n,contrast,pattern=CASES[idx]; N=n**3; nd=3*N; cap=600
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
    def fixture_weights(ijk):
        patch=np.all((ijk>=1)&(ijk<=2),axis=1)
        L=(ijk[:,0]>=1)&(ijk[:,0]<=2)
        w=np.where(L,contrast,1.).astype(float)
        if pattern=="layer_patch": w[patch]*=10.
        elif pattern=="pure_layer": pass
        elif pattern=="isolated": w=np.where(patch,contrast,1.)
        elif pattern=="hole":
            w[patch]*=10.; w[np.all(ijk==1,axis=1)]=1.
        elif pattern=="checker": w=np.where(ijk.sum(axis=1)%2==0,contrast,1.)
        else: raise ValueError(pattern)
        return w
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
        ke=elem(1/n); weights=fixture_weights(ijk); mask=weights>1.; changed=conn[mask]
        K0=assembly(conn,ke,np.ones(N)); Delta=assembly(changed,ke,weights[mask]-1.)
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
        fft_count={"vectors":0,"forward_scalar":0,"inverse_scalar":0,"homogeneous_vectors":0,"layer_vectors":0,"layer_scalar_forward":0,"layer_scalar_inverse":0}
        def G(b,wrong=False):
            fft_count["vectors"]+=1; fft_count["homogeneous_vectors"]+=1; fft_count["forward_scalar"]+=3; fft_count["inverse_scalar"]+=3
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
        rng=np.random.default_rng(803901+idx)
        probes=[Q(rng.standard_normal(nd)) for _ in range(3)]
        ref0=None
        if True:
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
            soft=assembly(conn[:1],ke,np.array([-.9])); ss=np.unique(conn[:1]); soft=soft[ss][:,ss].toarray()
            es=la.eigvalsh(soft); res["negative"]["soft_min_eig"]=float(es[0]); res["negative"]["soft_rejected"]=bool(es[0]<-1e-11*np.max(abs(es)))
        # Manufactured load and independently summed element action.
        x,y,z=xyz.T; rs=np.random.default_rng(803601+idx)
        xstar=Q((np.column_stack((np.sin(2*np.pi*x)*np.cos(2*np.pi*y),
                                  np.cos(2*np.pi*y)*np.sin(2*np.pi*z),
                                  np.sin(2*np.pi*z)*np.cos(2*np.pi*x)))+.1*rs.standard_normal((N,3))).ravel())
        b=Q(K@xstar); bn=norm(b); qstar=float(b@xstar); kew=ke.astype(np.longdouble); mult=weights.astype(np.longdouble)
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
            t=now(); f0=fft_count["vectors"]; before_counts=fft_count.copy(); pa=pc_audit(M); audtime=now()-t; audit_fft=fft_count["vectors"]-f0
            if not (pa["symmetry_relative"]<=1e-10 and pa["positive"] and pa["mean"]<=1e-10):
                res["arms"][name]={"accepted":False,"pc_audit":pa,"status":"pc_audit_failed"}; return
            t=now(); f0=fft_count["vectors"]; before_counts_solve=fft_count.copy(); x=np.zeros(nd); r=b.copy(); z=M(r); p=z.copy(); rho=float(r@z)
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
            solv=now()-t; cnt["fft_vector_solves"]=fft_count["vectors"]-f0; cnt["fft_counts"]= {z:fft_count[z]-before_counts_solve.get(z,0) for z in fft_count}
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
        # Layerwise material reference on the original discrete quotient.
        # Translation-invariant in y,z only. Extract exact row stencil from each x plane,
        # with column offsets and a positive-phase FFT to form the Fourier symbol.
        pweights=weights.reshape(n,n,n)
        profiles={"min":pweights.min(axis=(1,2)), "mean":pweights.mean(axis=(1,2)),
                  "harmonic":1./(1./pweights).mean(axis=(1,2)), "max":pweights.max(axis=(1,2))}
        res["layer_profiles"]={name:p.tolist() for name,p in profiles.items()}
        res["layer_references"]={}
        refs={}
        for name,prof in profiles.items():
            t=now(); R=assembly(conn,ke,prof[ijk[:,0]])
            rows0=3*nindex(np.column_stack((np.arange(n),np.zeros(n,int),np.zeros(n,int))),n)[:,None]+np.arange(3)
            co=R[rows0.ravel(),:].tocoo(); ci=ijk[co.col//3]
            ker=np.zeros((n,n,3*n,3*n),dtype=float)
            np.add.at(ker,(ci[:,1],ci[:,2],co.row,3*ci[:,0]+co.col%3),co.data)
            B=np.fft.ifftn(ker,axes=(0,1))*n*n
            herm=norm(B-B.swapaxes(-1,-2).conj())/norm(B); B=(B+B.swapaxes(-1,-2).conj())*.5
            null=np.tile(np.eye(3),(n,1)); zero_err=norm(B[0,0]@null)/norm(B)
            be,bv=la.eigh(B[0,0]); null_err=norm(be[:3])/max(norm(be),1e-300)
            null_project=norm(bv[:,:3]@bv[:,:3].conj().T-null@null.T/n)/math.sqrt(3)
            assert herm<=1e-10 and zero_err<=1e-10 and null_err<=1e-10 and null_project<=1e-8 and be[3]>0
            ee,VV=np.linalg.eigh(B.reshape(n*n,3*n,3*n)[1:])
            assert ee.min()>0
            hflat=np.zeros((n*n,3*n,3*n),dtype=complex)
            hflat[0]=(bv[:,3:]*(1./be[3:]))@bv[:,3:].conj().T
            hflat[1:]=(VV*(1./ee)[:,None,:])@VV.swapaxes(-1,-2).conj()
            H=hflat.reshape(n,n,3*n,3*n)
            nG=1./min(float(be[3]),float(ee.min()))
            # Bind each inverse's array by default arg, not mutable loop variable.
            def GL(b,H=H,wrong=False):
                fft_count["vectors"]+=1; fft_count["layer_vectors"]+=1
                fft_count["layer_scalar_forward"]+=3*n; fft_count["layer_scalar_inverse"]+=3*n
                bh=np.fft.fftn(np.asarray(b).reshape(n,n,n,3),axes=(1,2)).transpose(1,2,0,3).reshape(n,n,3*n)
                yh=np.einsum("...ab,...b->...a",H,bh)
                if wrong: yh[0,0]+=null@(null.T@bh[0,0])/n
                y=np.fft.ifftn(yh.reshape(n,n,n,3).transpose(2,0,1,3),axes=(1,2))
                if norm(y.imag)>1e-10*max(norm(y.real),1e-300): raise ArithmeticError("layer inverse imaginary leakage")
                return y.real.ravel() if wrong else Q(y.real.ravel())
            setup=now()-t
            # Check R assembled from coefficients versus exact constrained inverse.
            t=now(); dr,fn,fb=pin(R); audit_fac=now()-t
            par=[]
            for v in probes:
                a=GL(v); oracle=dr(v)
                par.append({"RG":norm(R@a-v)/norm(v),"GR":norm(GL(R@v)-v)/norm(v),"pin":norm(a-oracle)/norm(oracle)})
            zn=norm(GL(trans[:,0]))/norm(trans[:,0]); wn=norm(GL(trans[:,0],wrong=True))/norm(trans[:,0])
            par_ok=all(max(v.values())<=1e-10 for v in par) and zn<=1e-10 and wn>1e-10
            res["layer_references"][name]={"setup_s":setup,"factor_shape":list(H.shape), "frequency_blocks":n*n,
                 "hermitian_relative":herm,"zero_block_null_residual":zero_err,"zero_eigen_relative":null_err,
                 "zero_projector_relative":null_project,"parity":par,"parity_pass":bool(par_ok),
                 "wrong_zero_rejected":bool(wn>1e-10),"true_zero_ratio":zn,"wrong_zero_ratio":wn,
                 "norm_G":nG,"reference_matrix_bytes":sbytes(R),"inverse_bytes":H.nbytes,
                 "transient_symbol_kernel_eigensystem_bytes":sum(a.nbytes for a in (B,ker,VV,ee,bv,be)),
                 "symbol_scalar_2d_iffts":(3*n)**2,"dense_block_factor_cubic_proxy":n*n*(3*n)**3,
                 "audit_direct_setup_s":audit_fac,"audit_direct_factor_bytes":fb}
            assert par_ok, (name,par,zn,wn)
            refs[name]=(R,GL,H,nG,setup)
            pcg("layer_"+name,GL,setup,{"reference_bytes":H.nbytes+sbytes(R),
                 "standalone_setup_s":res["assembly_s"]+setup})
        R,GL,H,nG,lsetup=refs["min"]
        lweights=profiles["min"][ijk[:,0]]
        dif=weights-lweights; assert dif.min()>=0
        dmask=dif>0; SL=np.unique(conn[dmask].ravel())
        DL=assembly(conn[dmask],ke,dif[dmask]) if len(SL) else csr_matrix((nd,nd))
        dcheck=snorm(K-(R+DL))
        res["layer_delta"]={"support_dof":len(SL),"changed_cells":int(dmask.sum()),"representation_F":dcheck,
             "min_element_effective_delta":float(dif.min()),"relative":dcheck/snorm(K)}
        assert dcheck/snorm(K)<=1e-10
        res["negative"]["layer_collapse_expected"]=bool(pattern not in ("isolated","checker") or np.all(profiles["min"]==1.))
        res["negative"]["pure_layer_exact_expected"]=bool(pattern!="pure_layer" or (len(SL)==0 and res["arms"]["layer_min"]["iterations"]==1))
        # Candidate rank budget determined solely by local PSD factor dimensions.
        if len(SL)==0:
            res["defects"]={"layer":{"rank":0,"scope":"zero defect: known exact layered inversion"}}
            res["status"]="completed"; res["peak_rss_kib"]=rss(); dump(out,res); return
        if len(SL)>cap or len(S)>cap:
            res["defects"]={"blocked":True,"reason":"either support exceeds frozen local dense cap",
                "layer_support":len(SL),"homogeneous_support":len(S),"cap":cap}
            res["status"]="completed"; res["peak_rss_kib"]=rss(); dump(out,res); return
        res["defects"]={}
        # Run layer candidate and matched homogeneous correction (same absolute k).
        kb=None
        for label,refmat,delta,support,inv,gh,norm_inv,refsetup,referr in (
            ("layer",R,DL,SL,GL,H,nG,lsetup,dcheck),
            ("homogeneous",K0,Delta,S,G,invh,normG,fft_setup,kd+snorm(K-(K0+Delta)))):
            t=now(); A=delta[support][:,support].toarray()
            evals,V=la.eigh((A+A.T)*.5); scale=max(np.max(abs(evals)),1e-300)
            assert evals[0]>=-1e-11*scale
            ii=np.flatnonzero(evals>1e-11*scale)[::-1]; C=np.sqrt(evals[ii])[:,None]*V[:,ii].T
            r=len(ii)
            if kb is None: kb=r//2
            k=kb; assert 0<k<r
            rep=norm(A-C.T@C); cpar=rep/max(norm(A),1e-300); ct=norm(C@trans[support])/max(norm(C),1e-300)
            assert cpar<=1e-10 and ct<=1e-10
            fs=now()-t
            defec={"rank":r,"rank_budget":k,"support_dof":len(support),"factor_s":fs,
                "local_stiffness_eigs":evals.tolist(),"C_bytes":C.nbytes,"local_dense_bytes":A.nbytes,
                "parity":cpar,"absolute_parity_F":rep,"translation_defect":ct}
            res["defects"][label]=defec
            t=now(); snodes=ijk[support//3]; off=(snodes[:,None,:]-snodes[None,:,:])%n
            if label=="layer":
                gker=np.fft.ifftn(gh,axes=(0,1))
                ix=3*snodes[:,0]+support%3
                GS=gker.real[off[...,1],off[...,2],ix[:,None],ix[None,:]]
                kernel_ffts=(3*n)**2
            else:
                gker=np.fft.ifftn(gh,axes=(0,1,2))
                GS=gker.real[off[...,0],off[...,1],off[...,2],(support%3)[:,None],(support%3)[None,:]]
                kernel_ffts=9
            imag=norm(gker.imag)/norm(gker.real); assert imag<=1e-10
            GS=(GS+GS.T)*.5; kernel_s=now()-t
            trace_total=float(np.sum(GS*(C.T@C)))
            defec.update(kernel_setup_s=kernel_s,kernel_scalar_iffts=kernel_ffts,
                   kernel_bytes=int(gker.nbytes+GS.nbytes),kernel_imag_relative=imag,trace_total=trace_total)
            def make_W(F):
                W=np.empty((nd,F.shape[1])); e=np.zeros(nd)
                for i in range(F.shape[1]):
                    e[support]=F[:,i]; W[:,i]=inv(e)
                return W
            def corr(typ,Omega,W=None,extra_s=0.,probe_cost=None):
                begin=now(); before=fft_count.copy(); F=C.T@Omega
                if W is None: W=make_W(F)
                T=np.eye(F.shape[1])+F.T@W[support,:]; T=(T+T.T)*.5; L=la.cho_factor(T,lower=True)
                set_s=now()-begin+extra_s; fprobes=fft_count["vectors"]-before["vectors"]
                t=now(); captured=float(np.sum(GS*(F@F.T)))
                tres=float(np.sum(GS*(C.T@C-F@F.T)))
                slack=norm_inv*(referr+rep)+1e-8*(1+abs(trace_total)+abs(captured))
                bound=1+max(0.,tres)+slack; cert=now()-t
                def M(b):
                    y=inv(b); return Q(y-W@la.cho_solve(L,F.T@y[support]))
                meta={"setup_s":set_s,"certificate_s":cert,"reference_setup_s":refsetup,"local_factor_s":fs,
                     "kernel_setup_s":kernel_s,"charged_probe_vectors":fprobes if probe_cost is None else probe_cost,
                     "actual_new_probes":fprobes,"probe_counts":{z:fft_count[z]-before[z] for z in fft_count},
                     "rank":F.shape[1],"certified_upper":bound,"trace_residual":tres,"trace_captured":captured,
                     "certificate_slack":slack,"visible_correction_bytes":sum(a.nbytes for a in (Omega,F,W,T,L[0])),
                     "orthogonality":norm(Omega.T@Omega-np.eye(Omega.shape[1])),
                     "standalone_setup_s":res["assembly_s"]+refsetup+fs+kernel_s+set_s+cert}
                return {"F":F,"W":W,"Omega":Omega,"M":M,"meta":meta}
            geo=corr("local",np.eye(r)[:,:k])
            tr=now(); O=np.linalg.qr(np.random.default_rng(804301+idx+(100 if label=="homogeneous" else 0)).standard_normal((r,k)),mode="reduced")[0]; qr=now()-tr
            ran=corr("random",O,extra_s=qr)
            for name,a in (("local",geo),("random",ran)): pcg(label+"_"+name,a["M"],a["meta"]["setup_s"],a["meta"])
            full=corr("woodbury",np.eye(r)); t=now(); Wf=full["W"]
            D=C@Wf[support,:]; D=(D+D.T)*.5; dd,U=la.eigh(D); assert dd[0]>0
            Dhalf=(U*np.sqrt(dd))@U.T; de=now()-t
            Dpar=norm(D-C@GS@C.T)/norm(D); ddesc=dd[::-1]
            defec.update(D_eigs_desc=ddesc.tolist(),D_parity_GS=Dpar,D_eigensolve_s=de,
                   optimal_rank_lower_bound=1+float(ddesc[k]),rank_needed_for_3=int(np.sum(dd>2)),full_probe_count=r,D_bytes=D.nbytes)
            t=now(); fw=fft_count["vectors"]; val=full["M"](b); ft=now()-t
            t=now(); qual=qualify(val,True,qref); at=now()-t
            res["arms"][label+"_woodbury"]={**full["meta"],**qual,"solve_s":ft,"acceptance_s":at,
                "direct_relative":norm(val-xref)/norm(xref),"counts":{"fft_vector_solves":fft_count["vectors"]-fw},
                "peak_rss_cumulative_kib":rss()}
            t=now(); Ostar=U[:,::-1][:,:k].copy(); Wstar=Wf@Ostar; op=now()-t
            opt=corr("optimal",Ostar,Wstar,extra_s=full["meta"]["setup_s"]+de+op,probe_cost=r)
            pcg(label+"_optimal",opt["M"],opt["meta"]["setup_s"],opt["meta"])
            t=now()
            for name,a in (("local",geo),("random",ran),("optimal",opt),("woodbury",full)):
                ev=spectrum_pair(Dhalf,D,a["Omega"]); upper=float(ev.max()); lower=float(ev.min()); cert=a["meta"]["certified_upper"]
                res["arms"][label+"_"+name].update(spectrum=ev.tolist(),eigen_min=lower,eigen_max=upper,spectral_spread=upper/lower,
                    bound_not_underestimated=bool(upper<=cert*(1+1e-8)),spectrum_positive=bool(lower>0))
            defec["spectrum_diagnostics_s"]=now()-t
            defec["oracle_formula_relative"]=abs(res["arms"][label+"_optimal"]["eigen_max"]-(1+float(ddesc[k])))/(1+float(ddesc[k]))
            defec["full_spectrum_max_deviation"]=float(np.max(abs(np.array(res["arms"][label+"_woodbury"]["spectrum"])-1.)))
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
    required_base=("direct","green","green_jacobi","gmg","layer_min","layer_mean","layer_harmonic","layer_max")
    required_corr=tuple(z+"_"+a for z in ("layer","homogeneous") for a in ("local","random","woodbury","optimal"))
    for x in records:
        a=x.get("arms",{}); dd=x.get("defects",{}); d=dd.get("layer",{}); h=dd.get("homogeneous",{}); g=a.get("layer_local",{})
        corr=bool("rank_budget" in d and "rank_budget" in h)
        bad=[k for k in required_base+(required_corr if corr or x["idx"]<6 else ()) if not a.get(k,{}).get("accepted")]
        if bad: failures.append({"idx":x["idx"],"arms":bad})
        neg=x.get("negative",{})
        complete=bool(x.get("status")=="completed" and not bad and x.get("FFT",{}).get("parity_pass") and
              all(x.get("layer_references",{}).get(z,{}).get("parity_pass",False) for z in ("min","mean","harmonic","max")) and
              x.get("manufactured",{}).get("accepted") and not neg.get("zero_solution",{"accepted":True})["accepted"] and
              not neg.get("scaled_solution",{"accepted":True})["accepted"] and neg.get("wrong_zero_rejected",False) and
              neg.get("incompatible_rhs_rejected",False) and neg.get("layer_collapse_expected",False) and neg.get("pure_layer_exact_expected",False))
        if x["idx"]==0: complete=complete and neg.get("soft_rejected",False)
        if corr and "eigen_max" in g and "oracle_formula_relative" in h:
            parity=all(z["parity"]<=1e-10 and z["D_parity_GS"]<=1e-10 and z["oracle_formula_relative"]<=1e-8 and
                        z["full_spectrum_max_deviation"]<=1e-8 for z in (d,h))
            cert=all(a[z]["bound_not_underestimated"] and a[z]["spectrum_positive"] for z in required_corr)
            direct_par=all(a[z+"_woodbury"]["direct_relative"]<=1e-10 for z in ("layer","homogeneous"))
            complete=complete and parity and cert and direct_par
            shrink=h["rank_needed_for_3"]>0 and d["rank_needed_for_3"]<=.5*h["rank_needed_for_3"]
            compare=g["eigen_max"]<=min(a["homogeneous_local"]["eigen_max"],a["homogeneous_random"]["eigen_max"])
            rows.append({"idx":x["idx"],"complete":bool(complete),"layer_rank":d["rank"],"homogeneous_rank":h["rank"],
                "k":d["rank_budget"],"layer_rank_needed":d["rank_needed_for_3"],"homogeneous_rank_needed":h["rank_needed_for_3"],
                "layer_optimal":d["optimal_rank_lower_bound"],"homogeneous_optimal":h["optimal_rank_lower_bound"],
                "certificate":g["certified_upper"],"actual":g["eigen_max"],"layer_random":a["layer_random"]["eigen_max"],
                "homogeneous_local":a["homogeneous_local"]["eigen_max"],"homogeneous_random":a["homogeneous_random"]["eigen_max"],
                "shrink_pass":shrink,"compare_pass":compare,"joint_gate":bool(complete and g["certified_upper"]<=3 and
                d["rank_budget"]<=d["rank"]//2 and shrink and compare),"candidate_accepted":g["accepted"],
                "all_certificates_cover":cert,"woodbury_direct_relative":max(a[z+"_woodbury"]["direct_relative"] for z in ("layer","homogeneous"))})
        else: rows.append({"idx":x["idx"],"complete":bool(complete),"blocked":dd.get("blocked",False),"status":x.get("status")})
    summary={"rows":rows,"primary_joint_hits":sum(r.get("joint_gate",False) for r in rows[:6]),
       "all_primary_complete":all(r["complete"] and "certificate" in r for r in rows[:6]),"failed_arms":failures,
       "wall_s":now()-start,"command":"python -B studies/F08_003/run.py NEW_RECORD_DIR","model":"exact runtime model unverified"}
    dump(out/"summary.json",summary); print(json.dumps(summary))
if __name__=="__main__":
    if sys.argv[1]=="--case": child(int(sys.argv[2]),Path(sys.argv[3]))
    else: main(sys.argv[1])

