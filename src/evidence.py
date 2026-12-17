"""Metrics for preprocessed, independent assay labels."""
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.metrics import average_precision_score, roc_auc_score
def write_rows(path,rows):
    pd.DataFrame(rows).to_csv(path,index=False)

def evaluate(predictions, i, eligible, y, source, unit, tf, context):
    genes=np.flatnonzero(eligible)
    assert len(y)==len(genes)
    if len(y)<40 or min(y.sum(),len(y)-y.sum())<5:
        return []
    deg=predictions['disease_degree'][i,genes]
    bins=np.digitize(deg,[.5,5.5,20.5])
    rows=[]
    for mode,s in predictions.items():
        x=s[i,genes]
        # Gene ID breaks equal-score ties across all methods.
        top=np.lexsort((genes,-x))[:20]
        hits=int(y[top].sum())
        pmf=np.array([1.])
        expected=0.
        for b in np.unique(bins):
            by=bins==b
            n, n_hit, k=int(by.sum()),int(y[by].sum()),int(by[top].sum())
            pmf=np.convolve(pmf,hypergeom.pmf(np.arange(k+1),n,n_hit,k))
            expected+=n_hit*k/n
        rows.append(dict(source=source,unit=unit,tf=tf,context=context,method=mode,
                         n=len(y),positive=int(y.sum()),prevalence=float(y.mean()),
                         auc=roc_auc_score(y,x),ap=average_precision_score(y,x),
                         hits=hits,top20=hits/20,expected_degree_matched=expected,
                         excess_top20=(hits-expected)/20,
                         enrichment_p=float(pmf[hits:].sum())))
    return rows


def summarize(rows,out):
    frame=pd.DataFrame(rows)
    rng=np.random.default_rng(43193)
    summary, contrasts=[],[]
    for source, source_rows in frame.groupby('source'):
        fields=['auc','ap','prevalence','top20','excess_top20']
        tf_means=source_rows.groupby(['tf','method'])[fields].mean().reset_index()
        for method,g in tf_means.groupby('method'):
            matches=source_rows[source_rows.method==method]
            sample=g[fields].to_numpy()[rng.integers(0,len(g),size=(5000,len(g)))].mean(axis=1)
            summary.append(dict(source=source,method=method,tfs=len(g),units=len(matches),
                                **{field:g[field].mean() for field in fields},
                                excess_lower=np.quantile(sample[:,-1],.025),
                                excess_upper=np.quantile(sample[:,-1],.975),
                                units_p_lt_05=int((matches.enrichment_p<.05).sum()),
                                units_holm_lt_05=int((matches.enrichment_holm<.05).sum())))
        wide=tf_means.pivot(index='tf',columns='method',values=fields)
        for method,ref in [('uniform','disease_degree'),('fins_weighted','uniform'),
                           ('soft','uniform'),('fins_weighted','disease_degree'),('soft','disease_degree')]:
            d=np.column_stack([(wide[f][method]-wide[f][ref]).to_numpy() for f in ('auc','ap','top20')])
            sample=d[rng.integers(0,len(d),size=(5000,len(d)))].mean(axis=1)
            for j,field in enumerate(('auc','ap','top20')):
                contrasts.append(dict(source=source,method=method,reference=ref,tfs=len(d),
                                      metric=field,delta=d[:,j].mean(),
                                      lower=np.quantile(sample[:,j],.025),upper=np.quantile(sample[:,j],.975)))
    write_rows(out/'external_summary.csv',summary)
    write_rows(out/'external_contrasts.csv',contrasts)


