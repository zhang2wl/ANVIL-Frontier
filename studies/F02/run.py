"""F02 frozen at e89b74d114009cfc3ff25bd8e7b51541b80ced97. CPU only."""
import os, sys, time, json, resource, platform, itertools, math, subprocess
from pathlib import Path
import numpy as np
import scipy
from scipy import sparse as sp
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular, eigh
from scipy.sparse.linalg import spsolve
ARMS=('AS','AS_R6','AS_A9','AS_N9','AS_C9','AS_G9','SA_R6','IF_GMG')
CASES=[(8,12,3,'band'),(8,12,3,'layers'),(12,16,3,'band'),(12,16,3,'layers'),(8,12,3,'uniform'),(8,12,3,'checker')]
SEED=20261224
def now(): return time.perf_counter()
def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
def norm(a): return float(np.linalg.norm(a))
def sb(a): return int(a.data.nbytes+a.indices.nbytes+a.indptr.nbytes)
def ke8():
    signs=np.array(list(itertools.product((-1,1),repeat=3)),float)
    nu=.3; mu=1/(2*(1+nu)); lam=nu/((1+nu)*(1-2*nu))
    C=np.zeros((6,6)); C[:3,:3]=lam; C[:3,:3]+=2*mu*np.eye(3); C[3:,3:]=mu*np.eye(3)
    K=np.zeros((24,24))
    for q in itertools.product((-1/math.sqrt(3),1/math.sqrt(3)),repeat=3):
        q=np.array(q); grad=np.empty((8,3))
        for j in range(3):
            oth=[i for i in range(3) if i!=j]; grad[:,j]=signs[:,j]*np.prod(1+signs[:,oth]*q[oth],axis=1)/4
        B=np.zeros((6,24))
        for i,(x,y,z) in enumerate(grad): B[:,3*i:3*i+3]=[[x,0,0],[0,y,0],[0,0,z],[y,x,0],[0,z,y],[z,0,x]]
        K+=B.T@C@B/8
    return (K+K.T)*.5

class Fixture:
    def __init__(self,case):
        nx,ny,nz,p=case; self.case=case
        self.xyz=np.array(list(itertools.product(range(nx+1),range(ny+1),range(nz+1))),dtype=float)
        self.eijk=np.array(list(itertools.product(range(nx),range(ny),range(nz))))
        i,j,k=self.eijk.T
        if p=='band': high=~((j>=ny//3)&(j<math.ceil(2*ny/3)))
        elif p=='layers': high=j%4<2
        elif p=='checker': high=(i//2+j//2+k//2)%2==0
        else: high=np.zeros_like(i,dtype=bool)
        self.E=np.where(high,1000.,1.); self.KE=ke8()
        v=self.eijk[:,None,:]+np.array(list(itertools.product(range(2),repeat=3)))[None,:,:]
        el=(v[:,:,0]*(ny+1)+v[:,:,1])*(nz+1)+v[:,:,2]
        self.edof=(3*el[:,:,None]+np.arange(3)).reshape(-1,24)
        self.cut=3*(ny+1)*(nz+1); self.fullN=3*len(self.xyz)
        self.Kfull=self.assemble(np.ones(len(i),bool))
        self.K=self.Kfull[self.cut:,self.cut:].tocsr(); self.N=self.K.shape[0]
        self.x=self.xyz[self.cut//3:]
        self.tip=np.flatnonzero(self.xyz[:,0]==nx); self.f=np.zeros(self.fullN);self.f[3*self.tip+2]=-1/len(self.tip)
        self.b=self.f[self.cut:]
    def assemble(self,mask):
        d=self.edof[mask]; vals=(self.E[mask,None,None]*self.KE[None,:,:]).ravel()
        rows=np.broadcast_to(d[:,:,None],(len(d),24,24)).ravel();cols=np.broadcast_to(d[:,None,:],(len(d),24,24)).ravel()
        M=sp.coo_matrix((vals,(rows,cols)),shape=(self.fullN,)*2).tocsr();M=(M+M.T)*.5;M.eliminate_zeros()
        return M

def rigid(x):
    p=x-x.mean(axis=0);r=np.zeros((len(x),3,6));r[:,:,:3]=np.eye(3)
    for a in range(3):r[:,:,3+a]=np.cross(np.eye(3)[a],p)
    return r.reshape(-1,6)
def axis_modes(s):
    s=s-s.mean();return (s[:,None,None]*np.eye(3)[None,:,:]).reshape(-1,3)
def basis_qr(A):
    # normalize columns before rank check to avoid scale artifacts
    v=np.linalg.norm(A,axis=0)
    if np.any(v<=0):raise ValueError('zero basis column')
    q,r=np.linalg.qr(A/v)
    if min(abs(np.diag(r)))<=1e-10:raise ValueError('rank-deficient basis')
    err=norm(q.T@q-np.eye(q.shape[1]))
    if err>1e-10:raise ValueError('orthonormality gate')
    return q,err

def slabs(F):
    nx,ny,nz,p=F.case;y=F.x[:,1]
    result=[];mul=np.zeros(F.N); overlap=np.zeros(len(F.E),int)
    for a0 in range(0,ny,4):
        a=max(0,a0-2);b=min(ny,a0+6)
        active=(y>=a)&(y<=b)
        internal=active&((y>a)|(a==0))&((y<b)|(b==ny))
        ia=np.where(np.repeat(active,3))[0];ii=np.where(np.repeat(internal,3))[0]
        e=(F.eijk[:,1]>=a)&(F.eijk[:,1]<b);overlap+=e;mul[ii]+=1
        result.append(dict(a=a,b=b,active=ia,internal=ii,elem=e))
    if min(mul)<1:raise ValueError('partition fails coverage')
    sumw=np.zeros(F.N)
    for d in result:
        d['w']=1/mul[d['internal']];sumw[d['internal']]+=d['w']
    if max(abs(sumw-1))>1e-12:raise ValueError('PoU gate')
    return result,overlap,float(max(abs(sumw-1)))

def gen(F,d,overlap):
    a=d['active'];ii=d['internal'];j=np.searchsorted(a,ii);s=a+F.cut
    A=F.assemble(d['elem'])[s][:,s].toarray()
    Ao=F.assemble(d['elem']&(overlap>=2))[s][:,s].toarray()
    weights=np.zeros(len(a));weights[j]=d['w'];B=weights[:,None]*Ao*weights
    L=cholesky(A,lower=True)
    X=solve_triangular(L,B,lower=True)
    W=solve_triangular(L,X.T,lower=True).T;W=(W+W.T)*.5
    e,v=eigh(W,subset_by_index=(len(a)-9,len(a)-1)); e=e[::-1];v=v[:,::-1]
    if min(e)<=0:raise ValueError('nonpositive reciprocal eigenvalue')
    p=solve_triangular(L.T,v,lower=False)
    lam=1/e;ap=A@p;bp=B@p*lam
    err=np.linalg.norm(ap-bp,axis=0)/(np.linalg.norm(ap,axis=0)+np.linalg.norm(bp,axis=0)+1e-12*norm(A)*np.linalg.norm(p,axis=0))
    if max(err)>1e-8:raise ValueError(f'GenEO residual {max(err)}')
    q,orth=basis_qr(d['w'][:,None]*p[j,:])
    return q,dict(lambda_values=lam.tolist(),eigen_residual=err.tolist(),orth=orth,local_eigen_dimension=len(a))

def block_interpolation(x,knots):
    rows=[];cols=[];vals=[]
    for i in range(x+1):
        if i in knots:rows.append(i);cols.append(knots.index(i));vals.append(1.)
        else:
            j=int(np.searchsorted(knots,i));l,r=knots[j-1],knots[j]
            rows.extend((i,i));cols.extend((j-1,j));vals.extend(((r-i)/(r-l),(i-l)/(r-l)))
    return sp.coo_matrix((vals,(rows,cols)),shape=(x+1,len(knots))).tocsr()
def assemble_P(N,blocks):
    rs=[];cs=[];vs=[];start=0
    for ii,q in blocks:
        m=q.shape[1];rs.append(np.repeat(ii,m));cs.append(np.tile(np.arange(start,start+m),len(ii)));vs.append(q.ravel());start+=m
    P=sp.coo_matrix((np.concatenate(vs),(np.concatenate(rs),np.concatenate(cs))),shape=(N,start)).tocsr()
    P.eliminate_zeros();return P

def setup(F,arm):
    K=F.K; N=F.N; nx,ny,nz,pattern=F.case
    metrics={};counts={'pc':0,'pc_K':0,'outer_K':0,'trace_K':0,'local_solves':0,'coarse_solves':0}
    local=[];P=None; local_s=0.;basis_s=0.;gal_s=0.; localbytes=0; eigr=[]
    E=F.E.reshape(nx,ny,nz);recip=np.mean(1/E,axis=(0,2));scoord=np.r_[0,np.cumsum(recip)]
    # Normal traction relative spread (positive fixed 1D modulus prefactors cancel).
    tr=E*np.diff(scoord)[None,:,None]
    metrics['traction_spread']=float((tr.max()-tr.min())/max(abs(float(tr.mean())),1e-300))
    metrics['affine_traction_spread']=float((E.max()-E.min())/E.mean())
    if arm.startswith('AS'):
        t=now();domains,ov,pou=slabs(F);metrics['pou_error']=pou
        for d in domains:
            ii=d['internal'];cf=cho_factor(K[ii][:,ii].toarray(),lower=True)
            local.append((ii,cf));localbytes+=int(cf[0].nbytes+ii.nbytes)
        local_s=now()-t
        if arm!='AS':
            t=now();blocks=[];rng=np.random.default_rng(SEED)
            for d in domains:
                ii=d['internal'];x=F.x[ii[::3]//3]
                if arm=='AS_G9':q,record=gen(F,d,ov);eigr.append(record);orth=record['orth']
                else:
                    r=rigid(x)
                    if arm=='AS_A9':r=np.column_stack((r,axis_modes(x[:,1])))
                    elif arm=='AS_N9':r=np.column_stack((r,rng.normal(size=(len(ii),3))))
                    elif arm=='AS_C9':r=np.column_stack((r,axis_modes(scoord[x[:,1].astype(int)])))
                    q,orth=basis_qr(d['w'][:,None]*r)
                blocks.append((ii,q));metrics.setdefault('local_qr_orth',[]).append(orth)
            P=assemble_P(N,blocks);basis_s=now()-t
    else:
        t=now();diag=K.diagonal();J=.9/float(np.max(np.asarray(abs(K).sum(axis=1)).ravel()/diag))/diag
        if arm=='SA_R6':
            blocks=[];idx=(F.x.astype(int)-np.array([1,0,0]))//4
            for key in sorted(set(map(tuple,idx))):
                nodes=np.flatnonzero(np.all(idx==key,axis=1));ii=(3*nodes[:,None]+np.arange(3)).ravel()
                q,orth=basis_qr(rigid(F.x[nodes]));blocks.append((ii,q));metrics.setdefault('local_qr_orth',[]).append(orth)
            Q=assemble_P(N,blocks);P=(Q-sp.diags(J)@(K@Q)).tocsr();P.eliminate_zeros();metrics['smooth_K_columns']=Q.shape[1]
        else:
            X=sorted(set(range(0,nx+1,2))|{nx});Y=sorted(set(range(0,ny+1,4))|{ny});Z=sorted(set(range(0,nz+1,2))|{nz})
            if pattern in ('band','layers'):Y=sorted(set(Y)|set(np.flatnonzero(np.diff(E[0,:,0]))+1))
            p=sp.kron(sp.kron(block_interpolation(nx,X),block_interpolation(ny,Y),format='csr'),block_interpolation(nz,Z),format='csr')
            P=sp.kron(p,sp.eye(3),format='csr')[F.cut:,3*len(Y)*len(Z):]
            metrics['knots']=[X,Y,Z]
        basis_s=now()-t
    cf=None;coarsebytes=0
    if P is not None:
        t=now();C=(P.T@(K@P)).toarray()
        metrics['coarse_asym']=norm(C-C.T)/max(norm(C),1e-300);C=(C+C.T)*.5;cf=cho_factor(C,lower=True);coarsebytes=int(cf[0].nbytes);gal_s=now()-t
        if metrics['coarse_asym']>1e-10:raise ValueError('Galerkin asymmetry')
    def coarse(r):
        counts['coarse_solves']+=1;return P@cho_solve(cf,P.T@r,check_finite=False)
    if arm.startswith('AS'):
        def pc(r):
            counts['pc']+=1;z=np.zeros(N)
            for ii,c in local:z[ii]+=cho_solve(c,r[ii],check_finite=False);counts['local_solves']+=1
            if P is not None:z+=coarse(r)
            return z
    else:
        def pc(r):
            counts['pc']+=1;z=J*r;z+=coarse(r-K@z);z+=J*(r-K@z);counts['pc_K']+=2;return z
    return pc,counts,dict(metrics=metrics,eigen=eigr,local_setup_s=local_s,basis_setup_s=basis_s,galerkin_factor_s=gal_s,local_factor_bytes=localbytes,coarse_factor_bytes=coarsebytes,
        transfer_bytes=sb(P) if P is not None else 0,coarse_rank=P.shape[1] if P is not None else 0,transfer_nnz=P.nnz if P is not None else 0,local_sizes=[len(ii) for ii,c in local])

def check(F,x,ref):
    u=np.r_[np.zeros(F.cut),x];bu=F.b;ku=F.Kfull@u
    comp=float(bu@x);qr=float(bu@ref)
    resid=norm(bu-F.K@x)/norm(bu);qe=abs(comp-qr)/max(abs(qr),1e-300)
    energy=abs(float(x@(F.K@x))-comp)/max(abs(comp),1e-300)
    reaction=np.zeros_like(F.f);reaction[:F.cut]=ku[:F.cut]
    net=(reaction+F.f).reshape(-1,3);applied=F.f.reshape(-1,3)
    force=norm(net.sum(axis=0))/max(1,float(np.linalg.norm(applied,axis=1).sum()))
    moment=norm(np.cross(F.xyz,net).sum(axis=0))/max(1,float(np.linalg.norm(np.cross(F.xyz,applied),axis=1).sum()))
    ok=bool(np.isfinite(x).all() and comp>0 and resid<=1e-8 and qe<=1e-5 and max(energy,force,moment)<=1e-6)
    return dict(pass_gate=ok,true_residual=resid,qoi=comp,qoi_reference=qr,qoi_error=qe,energy=energy,force=force,moment=moment)

def cg(K,b,pc,counts):
    x=np.zeros_like(b);r=b.copy();bn=norm(b);z=pc(r);rz=float(r@z);p=z.copy();trace=[];why='cap'
    for i in range(400):
        ap=K@p;counts['outer_K']+=1;d=float(p@ap)
        if not (rz>0 and d>0 and math.isfinite(d) and math.isfinite(rz)):why='nonpositive_product';break
        a=rz/d;x+=a*p;r-=a*ap;tr=norm(b-K@x)/bn;counts['trace_K']+=1
        trace.append([i+1,norm(r)/bn,tr])
        if tr<=1e-8:why='converged';break
        z=pc(r);nxt=float(r@z);p=z+(nxt/rz)*p;rz=nxt
    return x,trace,why

def worker(ci,arm):
    t=now();F=Fixture(CASES[ci]);assembly=now()-t
    t=now();pc,counts,meta=setup(F,arm);st=now()-t;rss_setup=rss()
    t=now();x,trace,why=cg(F.K,F.b,pc,counts);solve=now()-t;rss_solve=rss()
    t=now();ref=spsolve(F.K,F.b);oracle_time=now()-t
    t=now();g=check(F,x,ref);o=check(F,ref,ref);neg=check(F,1.01*ref,ref);accept=now()-t
    return dict(case=list(CASES[ci]),index=ci,arm=arm,N=F.N,trace_columns=['iter','recursive','true'],trace=trace,iterations=len(trace),reason=why,gate=g,oracle=o,perturb=neg,counts=counts,
                assembly_s=assembly,setup_s=st,solve_s=solve,oracle_s=oracle_time,acceptance_s=accept,rss_setup_KiB=rss_setup,rss_solve_KiB=rss_solve,rss_after_oracle_KiB=rss(),
                K_bytes=sb(F.K),full_K_bytes=sb(F.Kfull),python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),threads={k:os.getenv(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']},**meta)

def parent(out):
    out=Path(out);out.mkdir(exist_ok=False);t=now();files=[]
    for ci,arm in itertools.product(range(len(CASES)),ARMS):
        fn=f'c{ci}_{arm}.json';cmd=[sys.executable,'-B',__file__,'--worker',str(ci),arm]
        try:
            p=subprocess.run(cmd,capture_output=True,text=True,timeout=30)
            if p.returncode:raise RuntimeError(f'returncode={p.returncode}\n{p.stderr}\n{p.stdout}')
            r=json.loads(p.stdout);r['stderr']=p.stderr
        except Exception as e:r=dict(index=ci,case=list(CASES[ci]),arm=arm,error=str(e))
        r['command']=cmd;(out/fn).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
        files.append(dict(file=fn,error=r.get('error')))
    (out/'manifest.json').write_text(json.dumps(dict(wall_s=now()-t,plan_commit='e89b74d114009cfc3ff25bd8e7b51541b80ced97',files=files),indent=2)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='--worker':print(json.dumps(worker(int(sys.argv[2]),sys.argv[3]),allow_nan=False))
    else:parent(sys.argv[1])
