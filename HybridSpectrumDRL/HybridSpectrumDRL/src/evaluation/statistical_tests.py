import numpy as np
import pandas as pd
from scipy import stats

def summary_table(df,groups=('method',)):
    rows=[]
    excluded={'seed','test_seed','episode','slot',*groups}
    for key,g in df.groupby(list(groups),sort=False,dropna=False):
        if not isinstance(key,tuple): key=(key,)
        base=dict(zip(groups,key))
        for metric in g.select_dtypes(include='number').columns:
            if metric in excluded or metric.startswith('su_rate_'): continue
            x=g[metric].dropna().to_numpy(float); n=len(x)
            if not n: continue
            mean=x.mean(); sd=x.std(ddof=1) if n>1 else np.nan; h=stats.t.ppf(.975,n-1)*sd/np.sqrt(n) if n>1 else np.nan
            rows.append({**base,'metric':metric,'n':n,'mean':mean,'sd':sd,'ci_lower':mean-h,'ci_upper':mean+h})
    return pd.DataFrame(rows)

def holm(p):
    p=np.asarray(p,float); out=np.full(p.shape,np.nan); valid=np.flatnonzero(np.isfinite(p)); order=valid[np.argsort(p[valid])]
    if len(order): out[order]=np.minimum(1,np.maximum.accumulate((len(order)-np.arange(len(order)))*p[order]))
    return out

def paired_tests(df,metrics=('throughput_mbps','interference_probability','violation_probability','power_w','fairness'),reference='hybrid'):
    rows=[]
    if reference not in set(df['method']): return pd.DataFrame(columns=['metric','reference','baseline','n','mean_difference','cohen_dz','t_p','wilcoxon_p','t_p_holm','wilcoxon_p_holm'])
    for metric in metrics:
        if metric not in df: continue
        a=df[df.method==reference].set_index('seed')[metric]
        for b in df.method.unique():
            if b==reference: continue
            x=pd.concat([a,df[df.method==b].set_index('seed')[metric]],axis=1).dropna().to_numpy(float)
            d=x[:,0]-x[:,1]; n=len(d); p=q=dz=np.nan
            if n>=2:
                sd=d.std(ddof=1)
                if np.allclose(d,0): p=q=1.; dz=0.
                else:
                    # Constant non-zero differences: t statistic formally infinite; do not fabricate d_z.
                    p=float(stats.ttest_rel(x[:,0],x[:,1]).pvalue) if sd>0 else 0.
                    q=float(stats.wilcoxon(d,alternative='two-sided',zero_method='wilcox').pvalue)
                    dz=float(d.mean()/sd) if sd>0 else np.nan
            rows.append(dict(metric=metric,reference=reference,baseline=b,n=n,mean_difference=d.mean() if n else np.nan,cohen_dz=dz,t_p=p,wilcoxon_p=q))
    out=pd.DataFrame(rows)
    if len(out): out['t_p_holm']=holm(out.t_p); out['wilcoxon_p_holm']=holm(out.wilcoxon_p)
    return out
