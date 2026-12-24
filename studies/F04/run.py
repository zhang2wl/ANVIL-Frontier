"""F04 frozen plan 5ba916472c91d1ad478c89028faeb741b7a0ee7a. CPU-only."""
import os, sys, time, json, resource, platform, itertools, math, subprocess
from pathlib import Path
import numpy as np
import scipy
from scipy import sparse as sp
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import spsolve

ARMS = ('CSR','BSR','FACT_Q','REPEAT_Q')
SEED=20261224
def now(): return time.perf_counter()
def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
def norm(a): return float(np.linalg.norm(a))
def rel(a,b): return norm(a-b)/max(norm(b),1e-300)
def sb(a): return int(a.data.nbytes+a.indices.nbytes+a.indptr.nbytes)
def ke8():
    signs=np.array(list(itertools.product((-1,1),repeat=3)),float)
    E=1.; nu=.3; mu=E/(2*(1+nu)); lam=E*nu/((1+nu)*(1-2*nu))
    c=np.zeros((6,6)); c[:3,:3]=lam; c[:3,:3]+=2*mu*np.eye(3); c[3:,3:]=mu*np.eye(3)
    ke=np.zeros((24,24))
    for q in itertools.product((-1/math.sqrt(3),1/math.sqrt(3)),repeat=3):
        q=np.array(q); grad=np.empty((8,3))
        for j in range(3):
            oth=[i for i in range(3) if i!=j]
            grad[:,j]=signs[:,j]*np.prod(1+signs[:,oth]*q[oth],axis=1)/4
        b=np.zeros((6,24))
        for i,(x,y,z) in enumerate(grad):
            b[:,3*i:3*i+3]=[[x,0,0],[0,y,0],[0,0,z],[y,x,0],[0,z,y],[z,0,x]]
        ke+=b.T@c@b/8
    return (ke+ke.T)*.5

def fixture(n,hetero):
    dims=(n,n-1,n-1)
    clamp=list(itertools.product([0],range(n),range(n)))
    blocks=[]
    for a,b,c in itertools.product(range(n//4),repeat=3):
        blocks.extend((1+4*a+i,4*b+j,4*c+k) for i,j,k in itertools.product(range(4),repeat=3))
    xyz=np.array(clamp+blocks,float)
    ix={tuple(map(int,x)):i for i,x in enumerate(xyz)}
    offs=list(itertools.product(range(2),repeat=3))
    el=np.array([[ix[tuple(np.array(ijk)+off)] for off in offs] for ijk in itertools.product(*(range(d) for d in dims))])
    dofs=(3*el[:,:,None]+np.arange(3)).reshape(-1,24)
    scale=np.array([1000. if hetero and all(d//3<=v<math.ceil(2*d/3) for v,d in zip(ijk,dims)) else 1. for ijk in itertools.product(*(range(d) for d in dims))])
    vals=(scale[:,None,None]*ke8()[None,:,:]).ravel()
    rows=np.broadcast_to(dofs[:,:,None],(len(el),24,24)).ravel()
    cols=np.broadcast_to(dofs[:,None,:],(len(el),24,24)).ravel()
    k=sp.coo_matrix((vals,(rows,cols)),shape=(3*len(xyz),)*2).tocsr()
    k=(k+k.T)*.5; k.eliminate_zeros()
    cut=3*len(clamp); K=k[cut:,cut:].tocsr()
    f=np.zeros(3*len(xyz)); tip=np.flatnonzero(xyz[:,0]==n); f[3*tip+2]=-1/len(tip)
    return xyz,k,K,f,cut,tip

def rigid(x):
    p=x-x.mean(axis=0); t=np.zeros((len(x),3,6))
    t[:,:,:3]=np.eye(3)
    for a in range(3): t[:,:,3+a]=np.cross(np.eye(3)[a],p)
    t=t.reshape(-1,6)
    return t/np.linalg.norm(t,axis=0)

def explicit_q(x):
    return sp.block_diag([rigid(p) for p in x.reshape(-1,64,3)],format='csr')

def setup(K,J,T,xyz,arm):
    N=K.shape[0]; g=N//192; m=6*g
    counts={'setup_K_vector_equiv':0,'setup_K_spmm_columns':0,'preconditioner_K':0,'transfer_K':0,'outer_K':0,'trace_K':0}
    def km(x,key):
        counts[key]+=x.shape[1] if x.ndim==2 else 1
        return K@x
    def j(x):
        return J[:,None]*x if x.ndim==2 else J*x
    if arm in ('CSR','BSR'):
        Q=explicit_q(xyz)
        # Explicit sparse Galerkin (charge each column action conceptually).
        Z=K@Q; counts['setup_K_vector_equiv']+=m; counts['setup_K_spmm_columns']+=m
        P=Q-sp.diags(J)@Z; P=P.tocsr(); P.eliminate_zeros()
        C=(P.T@(K@P)).toarray()
        counts['setup_K_vector_equiv']+=m; counts['setup_K_spmm_columns']+=m
        if arm=='BSR':
            P=P.tobsr(blocksize=(3,6)); PT=P.T.tobsr(blocksize=(6,3))
        else: PT=P.T
        p=lambda x:P@x
        pt=lambda x:PT@x
        tbytes=sb(P); actual=tbytes+(sb(PT) if arm=='BSR' else 0)
        nnz=int(P.nnz)
    else:
        if arm=='FACT_Q':
            Q=explicit_q(xyz)
            q=lambda x:Q@x; qt=lambda x:Q.T@x
            tbytes=sb(Q)
        else:
            def q(x):
                if x.ndim==1: return (x.reshape(g,6)@T.T).reshape(N)
                return np.einsum('ij,gjb->gib',T,x.reshape(g,6,-1)).reshape(N,-1)
            def qt(x):
                if x.ndim==1: return (x.reshape(g,192)@T).reshape(m)
                return np.einsum('ij,gib->gjb',T,x.reshape(g,192,-1)).reshape(m,-1)
            tbytes=T.nbytes
        def p(x):
            z=q(x); return z-j(km(z,'transfer_K'))
        def pt(x):
            return qt(x-km(j(x),'transfer_K'))
        C=np.empty((m,m))
        for start in range(0,m,8):
            width=min(8,m-start); e=np.zeros((m,width)); e[start+np.arange(width),np.arange(width)]=1
            z=p(e); C[:,start:start+width]=pt(km(z,'setup_K_vector_equiv'))
        counts['setup_K_vector_equiv']+=counts['transfer_K']
        counts['setup_K_spmm_columns']=counts['setup_K_vector_equiv']; counts['transfer_K']=0
        actual=tbytes; nnz=None
    asym=rel(C,C.T); C=np.asfortranarray((C+C.T)*.5)
    cf=cho_factor(C,lower=True,overwrite_a=True,check_finite=True)
    def pc(r):
        x=J*r
        r1=r-km(x,'preconditioner_K')
        x=x+p(cho_solve(cf,pt(r1),check_finite=False))
        return x+J*(r-km(x,'preconditioner_K'))
    return dict(p=p,pt=pt,cf=cf,pc=pc,counts=counts,transfer_bytes=int(tbytes),
                actual_transfer_bytes=int(actual),nnz=nnz,coarse_factor_bytes=int(cf[0].nbytes),coarse_asymmetry=asym)

def check(x,xyz,k,K,f,cut,tip,ref):
    b=f[cut:]; u=np.concatenate((np.zeros(cut),x)); ku=k@u
    qo=float(np.mean(u[3*tip+2])); qref=float(np.mean(ref[3*tip+2-cut]))
    resid=norm(b-K@x)/norm(b)
    en=abs(float(x@(K@x)-x@b))/max(abs(float(x@b)),1e-300)
    reaction=np.zeros_like(f); reaction[:cut]=ku[:cut]
    net=(reaction+f).reshape(-1,3)
    force=norm(net.sum(axis=0))/max(norm(f.reshape(-1,3).sum(axis=0)),1e-300)
    moment=norm(np.cross(xyz,net).sum(axis=0))/max(float(np.sum(np.linalg.norm(np.cross(xyz,f.reshape(-1,3)),axis=1))),1e-300)
    qe=abs(qo-qref)/max(abs(qref),1e-300)
    ok=bool(np.isfinite(x).all() and resid<=1e-8 and qe<=1e-5 and en<=1e-6 and force<=1e-6 and moment<=1e-6)
    return dict(pass_gate=ok,true_residual=resid,qoi=qo,qoi_reference=qref,qoi_error=qe,energy=en,force=force,moment=moment)

def solve(K,b,s):
    x=np.zeros_like(b); r=b.copy(); pc=s['pc']; counts=s['counts']; trace=[]
    bn=norm(b); z=pc(r); rz=float(r@z); p=z.copy(); reason='cap'
    for i in range(400):
        ap=K@p; counts['outer_K']+=1; den=float(p@ap)
        if not (den>0 and rz>0 and math.isfinite(den) and math.isfinite(rz)): reason='nonpositive_product'; break
        a=rz/den; x+=a*p; r-=a*ap
        tr=norm(b-K@x)/bn; counts['trace_K']+=1
        trace.append([i+1,norm(r)/bn,tr])
        if tr<=1e-8: reason='converged'; break
        z=pc(r); nxt=float(r@z); p=z+(nxt/rz)*p; rz=nxt
    return x,trace,reason

def worker(n,h,arm):
    t=now(); xyz,k,K,f,cut,tip=fixture(n,h); assembly=now()-t
    N=K.shape[0]; m=N//32
    d=K.diagonal(); J=.9/float(np.max(np.asarray(abs(K).sum(axis=1)).ravel()/d))/d
    T=rigid(np.array(list(itertools.product(range(4),repeat=3)),float)); assert T.shape==(192,6)
    t=now(); s=setup(K,J,T,xyz[cut//3:],arm); setup_time=now()-t; rss_setup=rss()
    t=now(); x,trace,reason=solve(K,f[cut:],s); solve_time=now()-t
    rss_solve=rss(); counts=s['counts'].copy()
    t=now(); ref=spsolve(K,f[cut:]); oracle_time=now()-t
    t=now(); oracle=check(ref,xyz,k,K,f,cut,tip,ref); gate=check(x,xyz,k,K,f,cut,tip,ref); accept=now()-t
    rss_accept=rss()
    t=now(); control=setup(K,J,T,xyz[cut//3:],'CSR')
    rng=np.random.default_rng(SEED); metrics={key:[] for key in ['P','PT','C','PC','adjoint','Q']}
    wrong=[]
    Q=explicit_q(xyz[cut//3:])
    for _ in range(4):
        a=rng.normal(size=m); v=rng.normal(size=N)
        u=s['p'](a); w=s['pt'](v)
        metrics['P'].append(rel(u,control['p'](a)))
        metrics['PT'].append(rel(w,control['pt'](v)))
        metrics['C'].append(rel(s['pt'](K@u),control['pt'](K@control['p'](a))))
        metrics['PC'].append(rel(s['pc'](v),control['pc'](v)))
        metrics['adjoint'].append(abs(float(v@u-a@w))/max(norm(v)*norm(u),norm(a)*norm(w),1e-300))
        metrics['Q'].append(rel((a.reshape(-1,6)@T.T).ravel(),Q@a))
        wrong.append(rel(Q.T@(v-J*(K@v)),control['pt'](v)))
    perturb=rng.normal(size=N); perturb*=.01*norm(ref)/norm(perturb)
    bad=check(ref+perturb,xyz,k,K,f,cut,tip,ref)
    diagnostic=now()-t
    return dict(n=n,hetero=bool(h),arm=arm,N=N,m=m,reason=reason,trace_columns=['iteration','recursive_relative_residual','true_relative_residual'],trace=trace,iterations=len(trace),
        oracle=oracle,gate=gate,parity=metrics,parity_pass=bool(max(max(v) for v in metrics.values())<=1e-10 and s['coarse_asymmetry']<=1e-10),
        wrong_restriction_relative=wrong,perturbation=bad,counts=counts,transfer_bytes=s['transfer_bytes'],actual_transfer_bytes=s['actual_transfer_bytes'],nnz=s['nnz'],coarse_factor_bytes=s['coarse_factor_bytes'],coarse_asymmetry=s['coarse_asymmetry'],common_K_bytes=sb(K),common_J_bytes=J.nbytes,full_K_bytes=sb(k),
        incremental_scratch_bytes=24*N if arm=='REPEAT_Q' else 0,assembly_s=assembly,setup_s=setup_time,solve_s=solve_time,oracle_s=oracle_time,acceptance_s=accept,diagnostic_s=diagnostic,
        rss_setup_KiB=rss_setup,rss_solve_KiB=rss_solve,rss_accept_KiB=rss_accept,rss_final_KiB=rss(),
        python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),
        thread_environment={a:os.getenv(a) for a in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})

def parent(out):
    out=Path(out); out.mkdir(exist_ok=False)
    start=now(); rows=[]
    for n,h,arm in itertools.product((4,8,12),(0,1),ARMS):
        fn=f'n{n}_h{h}_{arm}.json'; cmd=[sys.executable,'-B',__file__,'--worker',str(n),str(h),arm]
        try:
            p=subprocess.run(cmd,capture_output=True,text=True,timeout=30)
            if p.returncode: raise RuntimeError(f'code={p.returncode}\n{p.stderr}\n{p.stdout}')
            r=json.loads(p.stdout); r['command']=cmd; r['stderr']=p.stderr
        except Exception as e: r=dict(n=n,hetero=bool(h),arm=arm,error=str(e),command=cmd)
        (out/fn).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
        rows.append(dict(file=fn,error=r.get('error')))
    (out/'manifest.json').write_text(json.dumps(dict(wall_s=now()-start,files=rows,plan_commit='5ba916472c91d1ad478c89028faeb741b7a0ee7a'),indent=2)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='--worker': print(json.dumps(worker(int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]),allow_nan=False))
    else: parent(sys.argv[1])
