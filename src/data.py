import csv, io, json, zipfile
import numpy as np
from scipy.sparse import csr_matrix
T,G,D=696,2064,6121
N=T*G

def load(source):
    def read(name):
        if source.is_dir(): return np.loadtxt(source/name,dtype=int,ndmin=2)
        with zipfile.ZipFile(source) as z:
            matches=[n for n in z.namelist() if n.endswith('/vendor/HGETGI/data/'+name)]
            if len(matches)!=1: raise ValueError(f'Ambiguous data file {name}: {matches}')
            return np.loadtxt(io.BytesIO(z.read(matches[0])),dtype=int,ndmin=2)
    a,b,k=[read(n) for n in ('TF_Disease.txt','Target_Disease.txt','TF_Target.txt')]
    raw=len(k)
    a,b=[np.unique(m[m[:,1]<D],axis=0) for m in (a,b)]
    k=np.unique(k,axis=0)
    assert np.all(a>=0) and np.all(b>=0) and np.all(k>=0)
    assert a[:,0].max()<T and b[:,0].max()<G and k[:,0].max()<T and k[:,1].max()<G
    A=csr_matrix((np.ones(len(a),dtype=np.int32),a.T),shape=(T,D))
    B=csr_matrix((np.ones(len(b),dtype=np.int32),b.T),shape=(G,D))
    td,gd=A.getnnz(axis=1),B.getnnz(axis=1)
    c=(A@B.T).toarray().ravel()
    missing=((td[:,None]==0)|(gd[None,:]==0)).ravel()
    strata=np.where(missing,0,np.where(c==0,1,2))
    pos=k[:,0]*G+k[:,1]; unknown=np.setdiff1d(np.arange(N),pos)
    return a,b,pos,unknown,c,strata,td,gd,raw

def weight(pool,alpha=1.):
    i,j=pool//G,pool%G
    f=np.bincount(i,minlength=T); h=np.bincount(j,minlength=G)
    w=(f[i].astype(float)*h[j])**(-alpha)
    return w/w.sum()

def sample(pool,strata,n,mode,seed,lam=.25,alpha=1.):
    rng=np.random.default_rng(seed)
    if mode=='soft':
        prefer=pool[strata[pool]==1]; m=round(lam*n)
        a=rng.choice(prefer,m,replace=False,p=weight(prefer,alpha))
        remaining=np.setdiff1d(pool,a)
        return np.r_[a,rng.choice(remaining,n-m,replace=False)]
    if mode in ('hard','top','disease_only'): pool=pool[strata[pool]!=2]
    if n>len(pool): raise ValueError('Insufficient eligible candidates')
    if mode=='top': return pool[np.lexsort((pool,-weight(pool,alpha)))[:n]]
    p=weight(pool,alpha) if mode in ('hard','frequency_only') else None
    return rng.choice(pool,n,replace=False,p=p)

def write(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)

def audit(data,out):
    a,b,k,u,c,s,td,gd,raw=data
    groups=['missing_endpoint','annotated_zero_overlap','shared_disease']
    rows=[]
    for name,pool in [('known',k),('unobserved',u),('hard_eligible',u[s[u]!=2])]:
        for g,label in enumerate(groups):
            n=int(np.sum(s[pool]==g)); rows.append(dict(set=name,stratum=label,count=n,total=len(pool),fraction=n/len(pool)))
    write(out/'annotation_audit.csv',rows)
    summary=dict(raw_regulatory_rows=raw,unique_known=len(k),unobserved=len(u),candidate_space=N,
                 tf_disease_edges=len(a),gene_disease_edges=len(b),zero_annotation_TFs=int(sum(td==0)),
                 zero_annotation_genes=int(sum(gd==0)),known_zero_overlap=int(sum(c[k]==0)),
                 known_tf_zero=int(sum(td[k//G]==0)),known_gene_zero=int(sum(gd[k%G]==0)),
                 known_both_zero=int(sum((td[k//G]==0)&(gd[k%G]==0))))
    (out/'audit_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2)); return rows