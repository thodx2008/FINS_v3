import numpy as np
from scipy.sparse import csr_matrix, bmat, diags
from data import T,G,D

def transition(graph):
    """Row-stochastic transition; isolated nodes stay at their own node."""
    graph=graph.tocsr().astype(np.float32)
    degree=np.asarray(graph.sum(axis=1)).ravel()
    if np.any(degree==0):
        graph=graph+diags((degree==0).astype(np.float32),format='csr')
        degree=np.asarray(graph.sum(axis=1)).ravel()
    P=(diags(1.0/degree,format='csr')@graph).tocsr()
    err=float(np.max(np.abs(np.asarray(P.sum(axis=1)).ravel()-1)))
    if not np.isfinite(err) or err>1e-5:raise ValueError(f'Non-stochastic transition: {err}')
    return P

def propagate(P,src,steps=20,restart=.3):
    """Column distributions, x_next=(1-restart) P.T x+restart*x0."""
    v=src.copy();max_error=0.
    PT=P.T.tocsr()
    for _ in range(steps):
        v=(1-restart)*(PT@v)+restart*src
        err=float(np.max(np.abs(v.sum(axis=0,dtype=np.float64)-1)))
        max_error=max(max_error,err)
        if not np.isfinite(v).all() or np.min(v)<-1e-7 or err>2e-5:
            raise ValueError(f'Invalid RWR probability mass: {err}')
    return v,max_error

def diffusion(a,b,k,audit=None,label='graph'):
    am=csr_matrix((np.ones(len(a),np.float32),a.T),shape=(T,D));bm=csr_matrix((np.ones(len(b),np.float32),b.T),shape=(G,D))
    m=csr_matrix((np.ones(len(k),np.float32),(k//G,k%G)),shape=(T,G))
    graph=bmat([[None,m,am],[m.T,None,bm],[am.T,bm.T,None]],format='csr',dtype=np.float32)
    degree=np.asarray(graph.sum(1)).ravel();P=transition(graph)
    src=np.zeros((T+G+D,T),np.float32);src[np.arange(T),np.arange(T)]=1
    v,err=propagate(P,src)
    if audit is not None:
        mass=v.sum(axis=0,dtype=np.float64)
        audit.append(dict(graph=label,isolated_nodes=int((degree==0).sum()),isolated_tf=int((degree[:T]==0).sum()),row_sum_max_error=float(np.max(np.abs(np.asarray(P.sum(axis=1)).ravel()-1))),mass_min=float(mass.min()),mass_max=float(mass.max()),max_step_mass_error=err,steps=20,restart=.3))
    return v[T:T+G].T.ravel()

def features(data,support,audit=None):
    a,b,k,u,c,ann,td,gd,_=data
    A=csr_matrix((np.ones(len(a),np.float32),a.T),shape=(T,D));B=csr_matrix((np.ones(len(b),np.float32),b.T),shape=(G,D))
    R=csr_matrix((np.ones(len(support),np.float32),(support//G,support%G)),shape=(T,G))
    rt=np.asarray(R.sum(1)).ravel();rg=np.asarray(R.sum(0)).ravel();ft=[];names=[]
    def add(name,x):ft.append(np.broadcast_to(x,(T,G)).astype(np.float32,copy=False).ravel());names.append(name)
    add('tf_disease_degree',np.log1p(td[:,None]));add('gene_disease_degree',np.log1p(gd[None,:]));add('tf_reg_degree',np.log1p(rt[:,None]));add('gene_reg_degree',np.log1p(rg[None,:]));add('degree_product',np.log1p(rt[:,None]*rg[None,:]))
    add('missing',ann.reshape(T,G)==0);add('overlap',np.log1p(c.reshape(T,G)));add('jaccard',c.reshape(T,G)/np.maximum(td[:,None]+gd[None,:]-c.reshape(T,G),1))
    d=np.asarray(A.sum(0)+B.sum(0)).ravel();add('rare_overlap',np.log1p((A@diags(1/np.maximum(d,1))@B.T).toarray()));add('rwr',diffusion(a,b,support,audit,"support").reshape(T,G));add('reg_3hop',np.log1p((R@R.T@R).toarray()))
    aa=diags(1/np.sqrt(np.maximum(td,1)))@A;bb=diags(1/np.sqrt(np.maximum(gd,1)))@B
    add('target_context',np.log1p((R@bb@bb.T).toarray()));add('regulator_context',np.log1p((aa@aa.T@R).toarray()));gc=len(ft)
    X=np.ascontiguousarray(np.column_stack(ft),dtype=np.float32);assert np.isfinite(X).all()
    db=(np.digitize(rt,[1,6])[:,None]*3+np.digitize(rg,[1,6])[None,:]).ravel()
    return X,names,gc,ann*9+db,db,rt,rg