"""Verify the S61 filter, S64 and S65 paired sign flips, S67 ratio and S41b comparisons."""
from pathlib import Path
import sys,itertools
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

def check(root,book):
    def table(i): return pd.read_table(next((root/'Tables').glob('S%d_*.tsv'%i)))
    t=table(61)
    sign=t.arm.map({'up':1,'down':-1})
    aligned=(t.MCF7*sign>0)&(t.Matrix*sign>0)
    missing=aligned&t.wu_aligned.isna()
    eligible=aligned&~missing
    candidate=eligible&(t.wu_aligned<10)
    assert t.gene.is_unique and candidate.equals(t['class'].eq('models_only'))
    assert (aligned.sum(),missing.sum(),eligible.sum(),(eligible&~candidate).sum(),candidate.sum())==(623,2,621,394,227)
    assert t.loc[candidate,'arm'].value_counts().to_dict()=={'up':151,'down':76}
    print('S61   623 concordant, 2 missing Wu data',*t.gene[missing],', 621 evaluable, 394 with >=10 agreements, 227 retained')
    means=[];tests=[]
    for ep in ['entry','reversal']:
        x=table(64).query('mode=="primary" and endpoint==@ep')
        assert len(x)==5 and x.bio.is_unique
        obs=x.C227.mean()
        flips=np.array(list(itertools.product([-1,1],repeat=len(x))))@x.C227.values/len(x)
        p=np.mean(abs(flips)>=abs(obs)-1e-12)
        rec=table(65).query('mode=="primary" and endpoint==@ep and score=="C227"').iloc[0]
        np.testing.assert_allclose([obs,p],[rec['mean'],rec.p_flip],atol=1e-10)
        means.append(obs);tests.append(p)
    holm=np.maximum.accumulate(np.sort(tests)*np.array([2,1]))
    assert np.allclose(holm,[.125,.125])
    human=table(66).query('mode=="primary" and score=="C227"')
    assert len(human)==7 and human.study.nunique()==3
    ratio=min(means)/human['shift'].abs().groupby(human.study).mean().mean()
    r=table(67).query('mode=="primary" and score=="C227" and omitted=="none"').iloc[0]
    assert np.isclose(ratio,r.ratio) and not r.advance
    print('S64 to S67   entry, reinduced minus late, Holm P, specificity ratio',float(means[0]),float(-means[1]),holm,float(ratio))
    out=pd.read_excel(book,sheet_name=['S41c','S41b','S33','S2'],header=2)
    null=out['S41b'];pairs=out['S41c']
    for cohort,grp in null.groupby('cohort'):
        q=false_discovery_control(grp.p_empirical.values)
        np.testing.assert_allclose(q,grp.q_three_components,atol=1e-10)
        rec=grp[grp.component=='signed'].iloc[0]
        x=pairs.query('cohort==@cohort and method=="AUCell" and component=="signed" and comparator=="endothelial"')
        assert len(x)==rec.n_pairs and x.donor.is_unique
        diff=x.mean_epi-x.mean_stroma
        np.testing.assert_allclose(diff,x.delta,atol=1e-10)
        obs=diff.mean()
        assert np.isclose(rec.observed,obs,atol=1e-10)
        assert (obs<rec.null_lo if cohort=='GSE132465' else rec.null_lo<obs<rec.null_hi)
        print('S41b',cohort,'n, negative, positive, mean, lower, upper, q',len(diff),sum(diff<0),sum(diff>0),obs,rec.null_lo,rec.null_hi,rec.q_three_components)
    f=out['S33'].query('scheme=="top25pct"')
    r=out['S2'].query('method=="AUCell" and direction=="up" and best_stromal=="Endothelial"')
    joined=f.merge(r,on='signature')
    assert len(joined)==len(r)
    np.testing.assert_allclose(joined.auroc,joined.auroc_cancer_vs_stroma_nc,atol=1e-10)
    print('S33 endothelium comparisons reproduced',len(joined))
if __name__=='__main__':
    check(Path(__file__).resolve().parents[1],sys.argv[1])
