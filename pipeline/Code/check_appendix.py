"""Recompute the descriptive Appendix statements from S3, S34 and primary patient-level outputs."""
import sys
from pathlib import Path
import numpy as np,pandas as pd
b=pd.ExcelFile(sys.argv[1])
def t(n):return b.parse('S'+str(n),header=2)
h=t(34).sort_values('n_genes');m=h.iloc[:6]
assert m.n_genes.tolist()==[7,8,8,10,52,69]
assert m.n_comparators.tolist()==[50,50,50,50,18,18]
assert m.size_matched.tolist()==[False]*4+[True]*2
assert (~h.size_matched).sum()==18
assert (h.z_among_hallmark.abs()<1.96).sum()==32
print(m[['signature','direction','n_genes','size_matched','n_comparators']].to_string(index=False))
print('Unmatched',(~h.size_matched).sum(),'of',len(h))
s=t(3).set_index(['signature','direction'])
for key,target in [(('TRADITIOM_dormancy','up'),.003),(('TRADITIOM_dormancy','down'),.002),(('PreAdapted','up'),1),(('NR2F1_axis','up'),.982)]:
 value=s.loc[key,'bimodality_percentile'];assert np.isclose(value,target);print(key,value)
x=t(10)
assert x.z.abs().gt(2).groupby(x.cohort).sum().tolist()==[18,27,28]
r=x[(x.signature=='TRADITIOM_dormancy')&(x.direction=='up')]
np.testing.assert_allclose(r.r_observed,[.560,.692,.735],atol=.0005)
np.testing.assert_allclose(r.z,[8.76,11.41,15.13],atol=.005)
print('S44 estimates and null comparisons verified.')
print('PASS')
