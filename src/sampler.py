import numpy as np
from data import weight

class Sampler:
    def __init__(self,pool,groups):
        self.pool=pool; self.groups=groups
        self.hard=pool[groups[pool]!=2];self.pref=pool[groups[pool]==1]
        self.weights={}
    def weighted(self,pool,alpha,key):
        if key not in self.weights:self.weights[key]=weight(pool,alpha)
        return self.weights[key]
    def draw(self,mode,n,seed,mix=(.25,1.)):
        rng=np.random.default_rng(seed); p=self.pool
        if mode=='uniform': return rng.choice(p,n,replace=False)
        if mode=='frequency_only':return rng.choice(p,n,replace=False,p=self.weighted(p,1,'full'))
        if mode=='disease_only':return rng.choice(self.hard,n,replace=False)
        if mode=='fins_weighted':return rng.choice(self.hard,n,replace=False,p=self.weighted(self.hard,1,'hard'))
        if mode=='soft':
            lam,alpha=mix; m=round(lam*n)
            if not 0<=m<=min(n,len(self.pref)):raise ValueError('Invalid mixture or pool too small')
            h=rng.choice(self.pref,m,replace=False,p=self.weighted(self.pref,alpha,('pref',alpha))) if m else np.array([],dtype=int)
            # first n uniform draws; after rejecting h at least n-m survive
            q=rng.choice(p,n,replace=False); return np.r_[h,q[~np.isin(q,h)][:n-m]]
        raise ValueError(mode)
    def stratified(self,n,seed):
        # Full support stratified design with exact inverse inclusion probabilities.
        # Oversample the preferred category; preserve positive count in both arms.
        rng=np.random.default_rng(seed); groups=[self.pool[self.groups[self.pool]==g] for g in range(3)]
        sizes=np.array([len(g) for g in groups]); target=np.array([.125,.75,.125])
        ns=np.floor(n*target).astype(int);ns[1]+=n-ns.sum()
        if np.any(ns>sizes) or np.any(ns==0):raise ValueError('Stratified quotas unavailable')
        sample=np.concatenate([rng.choice(g,m,replace=False) for g,m in zip(groups,ns)])
        w=np.repeat((sizes/sizes.sum())/(ns/n),ns)
        return sample,w
