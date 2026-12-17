"""Verify result integrity, exact-score metrics and RWR mass after a completed run."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
ROOT=Path(__file__).resolve().parents[1]
def check(out):
    r=json.loads((out/'run.json').read_text());assert r['status']=='COMPLETED';m=r['manifest'];assert m['revision']=='V3_FINAL_VERIFIED_RWR_ROW_STOCHASTIC_1'
    for name,d in m['data_sha256'].items():assert hashlib.sha256((ROOT/'data'/name).read_bytes()).hexdigest()==d,name
    for name,d in m['code_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==d,name
    dirs=sorted(out.glob('folds/*/*/DONE'));assert len(dirs)==r['completed_outer_folds'];n=0
    for marker in dirs:
        d=marker.parent;cfg=json.loads((d/'config.json').read_text());f=pd.read_csv(d/'metrics.csv').set_index('method');assert len(f)==35,(d,len(f));assert cfg['selected']['adaptive_g0_tuned'][-1]==0;assert cfg['selected']['no_annotation_g0_tuned'][-1]==0
        with np.load(d/'predictions.npz') as p:
            ids=p['pair_id'];y=p['catalogue_label'];assert len(np.unique(ids))==len(ids);assert hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()==cfg['split_hashes']['test'];assert len(ids)==f.iloc[0].n
            for name in p.files:
                if name in ('pair_id','catalogue_label'):continue
                s=p[name];np.testing.assert_allclose(average_precision_score(y,s),f.loc[name,'ap'],rtol=1e-11,atol=1e-12);np.testing.assert_allclose(roc_auc_score(y,s),f.loc[name,'roc_auc'],rtol=1e-11,atol=1e-12);n+=1
    for f in [out/'rwr_audit_all.csv',out/'external/rwr_audit.csv']:
        if f.exists():
            a=pd.read_csv(f);assert a.max_step_mass_error.max()<=2e-5;assert a.row_sum_max_error.max()<=1e-5;assert np.max(np.abs(a.mass_min-1))<=2e-5;assert np.max(np.abs(a.mass_max-1))<=2e-5
    e=pd.read_csv(out/'endpoint_counts_all.csv');assert (e.either_zero==e.tf_zero+e.gene_zero-e.both_zero).all();assert (e.either_zero<=e.n).all()
    print(f'PASS: {len(dirs)} completed folds, {n} raw-score AP/AUC checks, data/code hashes, RWR mass, endpoint counts.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path,nargs='?',default=ROOT/'results');check(p.parse_args().output)
