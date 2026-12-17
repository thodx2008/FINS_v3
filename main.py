"""FINS v3 Final Verified: RWR correction and locked verification protocol."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[key]='1'
import argparse, hashlib, json, sys, platform, time
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags
import scipy, sklearn
from scipy.stats import t as student_t
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, roc_curve
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from data import load, audit, T,G,D,N
from graph import diffusion, features
from sampler import Sampler
import evidence
SEED=20261215
GAMMAS=(0.,.25,.5,.75,1.)
LAMBDAS=(.25,.75)

def correction(w,gamma):
    v=w**gamma
    return v/v.mean()

def dump(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2),encoding='utf-8');tmp.replace(path)

def csv(path,rows):
    tmp=path.with_suffix('.tmp');pd.DataFrame(rows).to_csv(tmp,index=False);tmp.replace(path)

def splits(k,u,rep,cat):
    if rep==1 and cat=='TRRUST':
        with np.load(ROOT/'data/heldout_indices.npz') as f:pf=[k[f[f'fold{i}']] for i in range(1,6)]
        uf=np.array_split(np.random.default_rng(100).permutation(u),5)
    else:
        rng=np.random.default_rng(SEED+rep);pf=np.array_split(rng.permutation(k),5);uf=np.array_split(rng.permutation(u),5)
    return pf,uf

def fit(X,p,h,leaf,seed,iw=None):
    y=np.r_[np.ones(len(p),int),np.zeros(len(h),int)];w=np.r_[np.full(len(p),len(h)/len(p)),np.ones(len(h)) if iw is None else iw];w=w/w.mean()
    m=HistGradientBoostingClassifier(max_iter=60,learning_rate=.08,max_leaf_nodes=leaf,min_samples_leaf=20,l2_regularization=2.,early_stopping=False,random_state=seed)
    return m.fit(X[np.r_[p,h]],y,sample_weight=w)

def score(m,X,ids):return np.concatenate([m.predict_proba(X[ids[i:i+32768]])[:,1] for i in range(0,len(ids),32768)])

def quotas(sizes,desired,n):
    if n<len(sizes) or n>sizes.sum():raise ValueError('Insufficient sample budget')
    target=desired*n;q=np.minimum(sizes,np.maximum(1,np.floor(target).astype(int)))
    while q.sum()<n:q[np.argmax(np.where(q<sizes,target-q,-np.inf))]+=1
    while q.sum()>n:q[np.argmax(np.where(q>1,q-target,-np.inf))]-=1
    assert q.sum()==n and np.all(q<=sizes) and np.all(q>=1)
    return q

class Design:
    def __init__(self,X,p,pool,groups,seed,n):
        self.seed=seed;self.n=n;self.keys=np.unique(groups[pool]);self.parts=[pool[groups[pool]==g] for g in self.keys];self.sizes=np.array([len(g) for g in self.parts]);self.mass=self.sizes/len(pool)
        rng=np.random.default_rng(seed+19);self.pilot_n=2*len(p);h=rng.choice(pool,self.pilot_n,replace=False)
        pilot=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=300));pilot.fit(X[np.r_[p,h]],np.r_[np.ones(len(p)),np.zeros(len(h))]);sig=[];grad=[];self.probe_n=0
        for part in self.parts:
            probe=rng.choice(part,min(len(part),512),replace=False);v=pilot.predict_proba(X[probe])[:,1];sig.append(np.std(-np.log(np.clip(1-v,1e-7,1)))+.02)
            x=pilot[0].transform(X[probe]);grad.append(np.sqrt(np.mean(v*v*(1+np.sum(x*x,axis=1))))+.02);self.probe_n+=len(probe)
        self.sig=np.array(sig);self.grad=np.array(grad);self.gradient=self.mass*self.grad;self.gradient/=self.gradient.sum();self.adaptive=self.mass*self.sig;self.adaptive/=self.adaptive.sum();pm=np.array([(groups[p]==g).sum() for g in self.keys],float);self.positive=pm/pm.sum() if pm.sum() else self.mass
    def draw(self,mode,lam=.5,n=None):
        n=self.n if n is None else n
        desired={'adaptive':(1-lam)*self.mass+lam*self.adaptive,'gradient':(1-lam)*self.mass+lam*self.gradient,'static':.5*self.mass+.5/len(self.mass),'matched':.5*self.mass+.5*self.positive}[mode]
        q=quotas(self.sizes,desired,n);rng=np.random.default_rng(self.seed+31);h=np.concatenate([rng.choice(part,m,replace=False) for part,m in zip(self.parts,q)]);w=np.repeat(self.mass/(q/n),q)
        assert len(np.unique(h))==n and np.isclose(w.sum(),n)
        rec=[dict(stratum=int(g),N=int(s),n=int(m),inclusion=float(m/s),pilot_loss_sd=float(sd-.02),pilot_gradient_rms=float(gr-.02),weight=float(ww)) for g,s,m,sd,gr,ww in zip(self.keys,self.sizes,q,self.sig,self.grad,self.mass/(q/n))]
        return h,w,rec

def tune(X,p,pool,groups,db,seed,cfg,cold=False):
    rng=np.random.default_rng(seed+71);caches=[];rows=[];preds={};vals={}
    if cold:
        tf_parts=np.array_split(rng.permutation(np.unique(np.r_[p//G,pool//G])),2)
        pp=[p[np.isin(p//G,t)] for t in tf_parts];uu=[pool[np.isin(pool//G,t)] for t in tf_parts]
    else:
        pp=np.array_split(rng.permutation(p),2);uu=np.array_split(rng.permutation(pool),2)
    for j in range(2):
        tr,up=pp[1-j],uu[1-j];vp,vu=pp[j],uu[j];n=cfg.ratio*len(tr);s=seed+j;ids=np.r_[vp,vu];y=np.r_[np.ones(len(vp)),np.zeros(len(vu))]
        assert not np.intersect1d(np.r_[tr,up],ids).size
        h=np.random.default_rng(s).choice(up,n,replace=False);caches.append((tr,ids,y,h,Design(X,tr,up,groups,s,n),Design(X,tr,up,db,s,n),s))
    def objective(mode,leaf,lam=0.,gamma=0.):
        key=(mode,leaf,lam,gamma);v=[];ppred=[]
        for j,(tr,ids,y,h,des,des0,s) in enumerate(caches):
            iw=None
            if mode!='uniform':h,iw,_=(des if mode=='adaptive' else des0).draw('adaptive',lam);iw=correction(iw,gamma)
            pred=score(fit(X,tr,h,leaf,s,iw),X,ids);ap=average_precision_score(y,pred);v.append(ap);ppred.append(pred);rows.append(dict(inner_fold=j+1,mode=mode,leaves=leaf,lambda_mix=lam,gamma=gamma,ap=ap))
        preds[key]=ppred;vals[key]=float(np.mean(v));return vals[key]
    leaf=max((15,31),key=lambda l:objective('uniform',l))
    for mode in ('adaptive','no_annotation'):
        for lam in LAMBDAS:
            for gamma in GAMMAS:objective(mode,leaf,lam,gamma)
    def best(mode,gs):return max(((mode,leaf,l,g) for l in LAMBDAS for g in gs),key=lambda k:vals[k])
    selected={'uniform':('uniform',leaf,0.,0.),'fins_v3':best('adaptive',GAMMAS),'adaptive_partial_only':best('adaptive',GAMMAS[1:-1]),'adaptive_g0_tuned':best('adaptive',(0.,)),'adaptive_g1_tuned':best('adaptive',(1.,)),'no_annotation_tuned':best('no_annotation',GAMMAS),'no_annotation_g0_tuned':best('no_annotation',(0.,))}
    cuts={}
    for arm,key in selected.items():
        pr,re,th=precision_recall_curve(np.concatenate([v[2] for v in caches]),np.concatenate(preds[key]));f1=2*pr[:-1]*re[:-1]/np.maximum(pr[:-1]+re[:-1],1e-12);cuts[arm]=float(th[np.argmax(f1)])
    return leaf,selected,rows,cuts

def fit_fold(data,train,pool,ids,seed,cfg,cold=False):
    a,b,k,u,c,ann,td,gd,_=data;rng=np.random.default_rng(seed)
    if cold:
        tfs=rng.permutation(np.unique(np.r_[train//G,pool//G]));decoder_tfs=tfs[int(.65*len(tfs)):]
        support=train[~np.isin(train//G,decoder_tfs)];p=train[np.isin(train//G,decoder_tfs)];pool=pool[np.isin(pool//G,decoder_tfs)]
        assert not np.intersect1d(support//G,p//G).size
    else:
        shuffled=rng.permutation(train);split=int(.65*len(train));support,p=shuffled[:split],shuffled[split:]
    assert not np.intersect1d(np.r_[support,p,pool],ids).size and not np.intersect1d(support,p).size
    rwr_audit=[];X,names,gc,groups,db,rt,rg=features(data,support,rwr_audit);leaf,selected,inner,cuts=tune(X,p,pool,groups,db,seed,cfg,cold)
    n=cfg.ratio*len(p);sampler=Sampler(pool,ann);design=Design(X,p,pool,groups,seed,n);d0=Design(X,p,pool,db,seed,n)
    _,_,lam,gamma=selected['fins_v3'];h,iw,alloc=design.draw('adaptive',lam);
    for row in alloc:row.update(design="selected_allocation",lambda_mix=lam,gamma=gamma)
    hs,ws,ast=design.draw('static');hm,_,am=design.draw('matched')
    arms={'uniform':(sampler.draw('uniform',n,seed),None),'frequency_only':(sampler.draw('frequency_only',n,seed),None),'disease_only':(sampler.draw('disease_only',n,seed),None),'hard_fins':(sampler.draw('fins_weighted',n,seed),None),'soft_fins':(sampler.draw('soft',n,seed,(.25,1.)),None),'annotation_degree_matched':(hm,None),'static_iw':(hs,ws),'uniform_budget_matched':(sampler.draw('uniform',n+design.pilot_n,seed),None)}
    for label,key in selected.items():
        if label=='uniform':continue
        mode,_,l,g=key;hp,w,rec=(d0 if mode=='no_annotation' else design).draw('adaptive',l);arms[label]=(hp,correction(w,g))
        alloc.extend([dict(**row,design=label,lambda_mix=l,gamma=g) for row in rec])
    # Fixed allocation and identical pairs isolate the effect of the exponent.
    for g in GAMMAS:arms[f'gamma_{int(g*100):03}']=(h,correction(iw,g))
    # Gradient-RMS allocation is an exploratory sensitivity, not tuned on outer scores.
    hg,wg,ag=design.draw('gradient',lam);arms['gradient_proxy']=(hg,correction(wg,gamma))
    for rr in (1,2):
        if rr==cfg.ratio or cold:continue
        budget=rr*len(p);hp,w,rec=design.draw('adaptive',lam,n=budget);arms[f'fins_ratio_{rr}']=(hp,correction(w,gamma));arms[f'uniform_ratio_{rr}']=(sampler.draw('uniform',budget,seed),None);arms[f'uniform_budget_ratio_{rr}']=(sampler.draw('uniform',budget+design.pilot_n,seed),None)
        alloc.extend([dict(**row,design=f'ratio_{rr}',lambda_mix=lam,gamma=gamma) for row in rec])
    ti,gi=ids//G,ids%G;trt=np.bincount(train//G,minlength=T);trg=np.bincount(train%G,minlength=G)
    scores={'constant':np.zeros(len(ids)),'raw_overlap':c[ids],'disease_degree':gd[gi],'gene_reg_degree':rg[gi],'degree_product':rt[ti]*rg[gi],'rwr':X[ids,names.index('rwr')],'degree_product_full_train':trt[ti]*trg[gi],'rwr_full_train':diffusion(a,b,train,rwr_audit,"full_train")[ids],'gene_reg_degree_full_train':trg[gi]};comp=[];cache={}
    def endpoint_counts(hp):
        zt=td[hp//G]==0;zg=gd[hp%G]==0
        return dict(tf_zero=int(zt.sum()),gene_zero=int(zg.sum()),both_zero=int((zt&zg).sum()),either_zero=int((zt|zg).sum()))
    pos_counts=dict(n=len(p),**endpoint_counts(p))
    for arm,(hp,w) in arms.items():
        assert len(np.unique(hp))==len(hp) and not np.intersect1d(hp,ids).size
        key=hashlib.sha256(hp.tobytes()+(b'none' if w is None else w.tobytes())).digest()
        if key not in cache:cache[key]=score(fit(X,p,hp,leaf,seed,w),X,ids)
        scores[arm]=cache[key]
        comp.append(dict(method=arm,n=len(hp),missing=int((ann[hp]==0).sum()),no_overlap=int((ann[hp]==1).sum()),shared=int((ann[hp]==2).sum()),effective_negative_n=float(len(hp) if w is None else w.sum()**2/(w@w)),**endpoint_counts(hp)))
    for label,records in [('static',ast),('matched',am),('gradient',ag)]:
        for row in records:row['design']=label
    return scores,inner,cuts,comp,alloc+ast+am+ag,dict(cold=cold,support=len(support),decoder_positive=len(p),negative_budget=n,pilot_budget=design.pilot_n,pilot_probe_n=design.probe_n,leaves=leaf,lambda_mix=lam,gamma=gamma,selected={key:list(v) for key,v in selected.items()},features=names,rwr_audit=rwr_audit,decoder_positive_annotation=pos_counts,split_hashes={name:hashlib.sha256(np.asarray(v,dtype="<i8").tobytes()).hexdigest() for name,v in (("support",support),("decoder_positive",p),("unobserved_train",pool),("test",ids))}),groups

def metrics(ids,y,s,macro=True):
    assert ids.shape==y.shape==s.shape, (ids.shape,y.shape,s.shape)
    if not y.any() or y.all():return dict(n=len(y),positive=int(y.sum()),prevalence=float(y.mean()) if len(y) else np.nan,ap=np.nan,roc_auc=np.nan,macro_tf_ap=np.nan,p_at_100=np.nan,recall_at_100=np.nan)
    kk=min(100,len(y));cut=np.partition(s,len(s)-kk)[len(s)-kk];higher=s>cut;tied=s==cut;hits=float(y[higher].sum())+(kk-int(higher.sum()))*float(y[tied].mean());vals=[]
    if macro:
        order=np.argsort(ids//G,kind='stable');tid=ids[order]//G
        for part in np.split(order,np.flatnonzero(np.diff(tid))+1):
            if y[part].any() and not y[part].all():vals.append(average_precision_score(y[part],s[part]))
    return dict(n=len(y),positive=int(y.sum()),prevalence=float(y.mean()),ap=average_precision_score(y,s),roc_auc=roc_auc_score(y,s),macro_tf_ap=np.mean(vals) if vals else np.nan,p_at_100=hits/kk,recall_at_100=hits/y.sum())

CURVE_ARMS=('adaptive_g0_tuned','uniform','uniform_budget_matched','no_annotation_g0_tuned','hard_fins','rwr_full_train','degree_product_full_train','fins_v3','adaptive_partial_only','adaptive_g1_tuned')

def save_curves(d,ids,y,scores,tag):
    grid=np.linspace(0,1,201);rows=[]
    # Keep exact float64 scores locally for reproducible curves and metrics.
    tmp=d/'predictions.tmp.npz'
    np.savez_compressed(tmp,pair_id=ids.astype(np.int32),catalogue_label=y.astype(np.uint8),**{m:scores[m] for m in CURVE_ARMS})
    tmp.replace(d/'predictions.npz')
    for m in CURVE_ARMS:
        s=scores[m];pr,re,_=precision_recall_curve(y,s);fpr,tpr,_=roc_curve(y,s)
        # Plotting grid only; AP and AUC are computed on original scores.
        # PR step at the smallest attained recall >= grid; choose largest precision for repeated recall.
        rr,ix=np.unique(re[::-1],return_index=True);pp=np.maximum.reduceat(pr[::-1],ix)
        precision=pp[np.minimum(np.searchsorted(rr,grid,side='left'),len(rr)-1)]
        roc_tpr=np.interp(grid,fpr,tpr)
        for x,p,t in zip(grid,precision,roc_tpr):rows.append(dict(**tag,method=m,grid=x,precision=p,tpr=t))
    csv(d/'curves.csv',rows)


def evaluate_fold(data,train,pool,p,u,rep,fold,cat,cfg,d):
    ids=np.r_[p,u];seed=SEED+1000*rep+10*fold;t0=time.perf_counter();print(cat,rep,fold,'START',flush=True)
    scores,inner,cuts,comp,alloc,info,groups=fit_fold(data,train,pool,ids,seed,cfg)
    rows=[];strata=[];ops=[];transfer=[];tag=dict(catalogue=cat,repeat=rep,fold=fold);y=np.r_[np.ones(len(p),bool),np.zeros(len(u),bool)]
    if cat=='TRRUST':
        with np.load(ROOT/'data/second_catalogue.npz') as f:pk=f['positive'];ex=f['excluded']
        # Only held-out TRRUST-unobserved pairs, never used in this fold training.
        transfer_mask=(~y)&(~np.isin(ids,ex)|np.isin(ids,pk));transfer_y=np.isin(ids[transfer_mask],pk)
    for method,s in scores.items():
        if cat=='TRRUST':transfer.append(dict(**tag,method=method,**metrics(ids[transfer_mask],transfer_y,s[transfer_mask])))
        rows.append(dict(**tag,method=method,**metrics(ids,y,s)))
        for label,values in [('annotation',data[5][ids]),('support_degree',groups[ids]%9)]:
            for band in np.unique(values):
                mask=values==band;strata.append(dict(**tag,method=method,stratum_type=label,stratum=int(band),**metrics(ids[mask],y[mask],s[mask],False)))
        if method in cuts:
            call=s>=cuts[method];tp=int((call&y).sum());fp=int((call&~y).sum());fn=int((~call&y).sum());ops.append(dict(**tag,method=method,threshold=cuts[method],tp=tp,fp=fp,fn=fn,precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),f1=2*tp/max(2*tp+fp+fn,1)))
    d.mkdir(parents=True,exist_ok=True)
    save_curves(d,ids,y,scores,tag)
    for name,records in [('metrics',rows),('strata',strata),('inner',inner),('composition',comp),('allocation',alloc),('operating',ops),('transfer',transfer)]:
        if records:csv(d/(name+'.csv'),[{**tag,**r} for r in records])
    info['seconds']=time.perf_counter()-t0;dump(d/'config.json',info);(d/'DONE').write_text('ok');print(cat,rep,fold,'DONE | AP Uniform',round(next(r['ap'] for r in rows if r['method']=='uniform'),5),'FINS final (gamma=0)',round(next(r['ap'] for r in rows if r['method']=='adaptive_g0_tuned'),5),'gamma',info['gamma'],'lambda',info['lambda_mix'],'seconds',round(info['seconds']),flush=True)

def summarize(out):
    frames=[pd.read_csv(f) for f in sorted(out.glob('folds/*/*/metrics.csv')) if (f.parent/'DONE').exists()]
    if not frames:return
    frame=pd.concat(frames,ignore_index=True);frame.to_csv(out/'metrics_all.csv',index=False)
    fields=['ap','roc_auc','macro_tf_ap','p_at_100','recall_at_100'];summary=frame.groupby(['catalogue','method'])[fields].agg(['mean','std','count']);summary.columns=['_'.join(c) for c in summary.columns];summary.to_csv(out/'summary.csv')
    tests=[]
    for cat,f in frame.groupby('catalogue'):
        for metric in ('ap','roc_auc','macro_tf_ap'):
            wide=f.pivot(index=['repeat','fold'],columns='method',values=metric)
            pairs=[('fins_v3',r) for r in ('uniform','uniform_budget_matched','adaptive_g0_tuned','adaptive_g1_tuned','static_iw','no_annotation_tuned','hard_fins','rwr_full_train','degree_product_full_train')]
            pairs += [('adaptive_partial_only',r) for r in ('uniform','uniform_budget_matched','adaptive_g0_tuned','adaptive_g1_tuned')]
            pairs += [('adaptive_g0_tuned',r) for r in ('uniform','uniform_budget_matched','no_annotation_g0_tuned','adaptive_g1_tuned','adaptive_partial_only','hard_fins','rwr_full_train','degree_product_full_train','static_iw')]
            for arm,ref in pairs:
                delta=(wide[arm]-wide[ref]).dropna().to_numpy();n=len(delta);mean=delta.mean();se=np.sqrt((1/n+.25)*np.var(delta,ddof=1)) if n>1 else np.nan
                t=mean/se if se>0 else np.nan;pval=2*student_t.sf(abs(t),n-1) if np.isfinite(t) else (1. if n>1 and se==0 and mean==0 else np.nan);crit=student_t.ppf(.975,n-1) if n>1 else np.nan
                tests.append(dict(catalogue=cat,metric=metric,method=arm,reference=ref,n=n,delta=mean,lower=mean-crit*se,upper=mean+crit*se,p=pval,wins=int((delta>0).sum()),ties=int((delta==0).sum())))
    for cat in frame.catalogue.unique():
        for metric in ('ap','roc_auc','macro_tf_ap'):
            rr=sorted([r for r in tests if r['catalogue']==cat and r['metric']==metric and np.isfinite(r['p'])],key=lambda r:r['p']);running=0.
            for i,r in enumerate(rr):running=max(running,min(1.,(len(rr)-i)*r['p']));r['holm_p']=running
    csv(out/'paired_tests.csv',tests)
    configs=[]
    for f in sorted(out.glob('folds/*/*/config.json')):
        if (f.parent/'DONE').exists():
            v=json.loads(f.read_text());configs.append(dict(catalogue=f.parent.parent.name,fold_id=f.parent.name,gamma=v['gamma'],lambda_mix=v['lambda_mix'],leaves=v['leaves'],seconds=v['seconds']))
    csv(out/'selected_parameters.csv',configs)
    for name in ('composition','allocation','inner','operating','strata','transfer'):
        fs=[f for f in sorted(out.glob('folds/*/*/'+name+'.csv')) if (f.parent/'DONE').exists()]
        if fs:
            f=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True);f.to_csv(out/(name+'_all.csv'),index=False)
            if name=='transfer':
                ss=f.groupby('method')[fields].agg(['mean','std','count']);ss.columns=['_'.join(c) for c in ss.columns];ss.to_csv(out/'transfer_summary.csv')

    # Recompute endpoint statistics from actual sampled IDs, not rounded fractions.
    endpoint=[];audit_rows=[];curve_frames=[]
    for f in sorted(out.glob('folds/*/*/config.json')):
        if not (f.parent/'DONE').exists():continue
        v=json.loads(f.read_text());tag=dict(catalogue=f.parent.parent.name,fold_id=f.parent.name)
        endpoint.append(dict(**tag,method='decoder_positives',**v['decoder_positive_annotation']))
        for r in pd.read_csv(f.parent/'composition.csv').to_dict('records'):
            endpoint.append(dict(**tag,method=r['method'],**{k:r[k] for k in ('n','tf_zero','gene_zero','both_zero','either_zero')}))
        audit_rows.extend(dict(**tag,**r) for r in v['rwr_audit'])
        curve_frames.append(pd.read_csv(f.parent/'curves.csv'))
    if endpoint:
        ep=pd.DataFrame(endpoint);assert (ep.either_zero==ep.tf_zero+ep.gene_zero-ep.both_zero).all()
        ep.to_csv(out/'endpoint_counts_all.csv',index=False)
        ep.groupby(['catalogue','method'])[['n','tf_zero','gene_zero','both_zero','either_zero']].sum().to_csv(out/'endpoint_counts_summary.csv')
        csv(out/'rwr_audit_all.csv',audit_rows)
        cv=pd.concat(curve_frames,ignore_index=True)
        cv.groupby(['catalogue','method','grid'])[['precision','tpr']].agg(['mean','std','count']).set_axis(['precision_mean','precision_std','precision_count','tpr_mean','tpr_std','tpr_count'],axis=1).to_csv(out/'curve_summary.csv')

def external(data,cfg,out):
    a,b,k,u,c,ann,td,gd,_=data;out.mkdir(exist_ok=True);pred={}
    for j,tfs in enumerate(np.array_split(np.random.default_rng(SEED+901).permutation(T),5),1):
        f=out/f'group{j}.npz'
        if not (f.exists() and (out/f'group{j}.done').exists()):
            train=k[~np.isin(k//G,tfs)];pool=u[~np.isin(u//G,tfs)];ids=(tfs[:,None]*G+np.arange(G)).ravel()
            scores,inner,cuts,comp,alloc,info,_=fit_fold(data,train,pool,ids,SEED+9010+j,cfg,cold=True)
            tmp=f.with_suffix('.tmp.npz');np.savez_compressed(tmp,**{m:s.reshape(-1,G) for m,s in scores.items() if m in ('uniform','hard_fins','fins_v3','adaptive_g0_tuned','adaptive_g1_tuned','adaptive_partial_only','no_annotation_tuned','no_annotation_g0_tuned','uniform_budget_matched','rwr_full_train','gene_reg_degree_full_train','degree_product_full_train','disease_degree','raw_overlap')});tmp.replace(f);csv(out/f'inner{j}.csv',inner);dump(out/f'config{j}.json',info);(out/f'group{j}.done').write_text('ok')
        with np.load(f) as v:
            for m in v.files:
                if m not in pred:pred[m]=np.zeros((T,G),np.float64)
                pred[m][tfs]=v[m]
        print('External TF group',j,'/5 DONE',flush=True)
    units=pd.read_csv(ROOT/'data/external_units.csv',keep_default_na=False)
    with np.load(ROOT/'data/external_labels.npz') as f:lab=f['labels']
    rows=[]
    for j,r in units.iterrows():
        t=int(r.tf_id);v=lab[j];sel=v>=0;sel[k[k//G==t]%G]=False;rows.extend(evidence.evaluate(pred,t,sel,v[sel].astype(bool),r.source,r.unit,r.tf,r.context))
    frame=pd.DataFrame(rows)
    for (source,method),ix in frame.groupby(['source','method']).groups.items():
        ix=np.array(list(ix));p=frame.loc[ix,'enrichment_p'].to_numpy();order=np.argsort(p);adjust=np.maximum.accumulate(np.minimum(1,(len(p)-np.arange(len(p)))*p[order]));frame.loc[ix[order],'enrichment_holm']=adjust
    frame.to_csv(out/'external_units.csv',index=False)
    tfm=frame.groupby(['source','tf','method'])[['auc','ap','top20','excess_top20']].mean().reset_index();summary=tfm.groupby(['source','method'])[['auc','ap','top20','excess_top20']].agg(['mean','std','count']);summary.columns=['_'.join(c) for c in summary.columns];summary.to_csv(out/'external_summary.csv')
    rng=np.random.default_rng(SEED+93);contrasts=[]
    for source,f in tfm.groupby('source'):
        for metric in ('ap','auc','top20'):
            w=f.pivot(index='tf',columns='method',values=metric)
            for arm,refs in [('fins_v3',('uniform','uniform_budget_matched','adaptive_g0_tuned','no_annotation_tuned','disease_degree','rwr_full_train','gene_reg_degree_full_train')),('adaptive_g0_tuned',('uniform','uniform_budget_matched','no_annotation_g0_tuned','disease_degree','rwr_full_train','degree_product_full_train','gene_reg_degree_full_train'))]:
                for ref in refs:
                    d=(w[arm]-w[ref]).dropna().to_numpy();boot=d[rng.integers(len(d),size=(2000,len(d)))].mean(1);contrasts.append(dict(source=source,metric=metric,method=arm,reference=ref,tfs=len(d),delta=d.mean(),lower=np.quantile(boot,.025),upper=np.quantile(boot,.975)))
    csv(out/'external_contrasts.csv',contrasts)
    csv(out/'rwr_audit.csv',[dict(group=j,**r) for j in range(1,6) for r in json.loads((out/f'config{j}.json').read_text())['rwr_audit']])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--quick',action='store_true');p.add_argument('--repeats',type=int,default=5);p.add_argument('--ratio',type=int,default=5);p.add_argument('--output',type=Path);p.add_argument('--skip-external',action='store_true');p.add_argument('--skip-second',action='store_true');args=p.parse_args()
    if min(args.repeats,args.ratio)<1:p.error('positive settings required')
    out=(args.output or ROOT/('results_quick' if args.quick else 'results')).resolve();out.mkdir(parents=True,exist_ok=True);cfg=SimpleNamespace(ratio=args.ratio)
    manifest=dict(revision='V3_FINAL_VERIFIED_RWR_ROW_STOCHASTIC_1',settings={k:v for k,v in vars(args).items() if k!='output'},budget=vars(cfg),python=platform.python_version(),versions=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),data_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((ROOT/'data').iterdir()) if f.is_file()},code_sha256={f.relative_to(ROOT).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__).resolve(),*sorted((ROOT/'src').glob('*.py'))]})
    marker=out/'run.json'
    if marker.exists() and json.loads(marker.read_text())['manifest']!=manifest:raise ValueError('Changed config or code. Choose a new --output directory.')
    dump(marker,dict(manifest=manifest,status='RUNNING'))
    try:
        data=load(ROOT/'data');audit(data,out);a,b,k,u,c,ann,td,gd,raw=data;cats=[('TRRUST',k,u,1 if args.quick else args.repeats)]
        if not args.skip_second and not args.quick:
            with np.load(ROOT/'data/second_catalogue.npz') as f:pk=f['positive'];ex=f['excluded'];pu=np.setdiff1d(np.arange(N),np.union1d(pk,np.union1d(ex,k)))
            cats.append(('CollecTRI',pk,pu,1))
        for cat,known,unknown,reps in cats:
            for rep in range(1,reps+1):
                pf,uf=splits(known,unknown,rep,cat)
                for j in range(1 if args.quick else 5):
                    d=out/'folds'/cat/f'r{rep:02}_f{j+1:02}'
                    if (d/'DONE').exists():continue
                    evaluate_fold(data,np.concatenate(pf[:j]+pf[j+1:]),np.concatenate(uf[:j]+uf[j+1:]),pf[j],uf[j],rep,j+1,cat,cfg,d);summarize(out)
        summarize(out)
        if not args.skip_external and not args.quick:external(data,cfg,out/'external')
        expected=(1 if args.quick else 5*args.repeats+(0 if args.skip_second else 5));actual=len(list(out.glob('folds/*/*/DONE')))
        assert actual==expected,(actual,expected)
        if not args.skip_external and not args.quick:assert len(list((out/'external').glob('group*.done')))==5
        dump(marker,dict(manifest=manifest,status='COMPLETED',quick=args.quick,completed_outer_folds=actual))
    except BaseException:
        dump(marker,dict(manifest=manifest,status='INCOMPLETE'));raise
    finally:
        with ZipFile(out/'FINS_v3_verified_results.zip','w',ZIP_DEFLATED) as z:
            for f in sorted(out.rglob('*')):
                if f.is_file() and f.suffix in ('.csv','.json') and not f.name.endswith('.tmp'):z.write(f,f.relative_to(out))
        print('Results:',out/'FINS_v3_verified_results.zip',flush=True)
if __name__=='__main__':main()
