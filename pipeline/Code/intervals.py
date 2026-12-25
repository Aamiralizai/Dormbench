"""Add direct CIs to S57 and verify classification and shift endpoints separately."""
from pathlib import Path
import pandas as pd,numpy as np
D=Path(__file__).resolve().parents[1]/'Tables'
x=pd.read_table(next(D.glob('S56_*')))
f=next(D.glob('S57_*'));s=pd.read_table(f)
for i,r in s.iterrows():
 d=x.loc[(x.atlas==r.atlas)&(x.minimum>=r.cut)&(x.share==r.share)&(x.recipe==r.recipe)]
 assert len(d)==r.n
 idx=np.random.default_rng(510).integers(len(d),size=(5000,len(d)))
 for method in ('raw','adjusted','known'):
  vals=d[method].abs().values
  assert np.isclose(r[method+'_abs'],np.median(vals),atol=1e-9)
  s.loc[i,[method+'_abs_lo',method+'_abs_hi']]=np.quantile(np.median(vals[idx],axis=1),[.025,.975])
s.to_csv(f,sep='\t',index=False,float_format='%.10g')
print('Verified',len(s),'S57 rows and added two-sided 95% bootstrap intervals for each median absolute shift.')
primary=s.query("cut==30 and share==0.5 and recipe=='Equal'").set_index('atlas')
print(primary[['raw_abs','adjusted_abs','known_abs','adjusted_abs_lo','adjusted_abs_hi']].round(6))
a=pd.read_table(next(D.glob('S58_*'))).query("recipe=='Equal' and share==0.5").copy()
a['pass_classification']=(a.zero<=.05)&(a.full>=.80)
a['reduced_tissue_shift']=[primary.loc[r.atlas,r.method+'_abs']<primary.loc[r.atlas,'raw_abs'] if r.method!='raw' else None for r in a.itertuples()]
a['both_endpoints']=[bool(row.pass_classification and row.reduced_tissue_shift) if row.method!='raw' else None for row in a.itertuples()]
a.to_csv(D/'primary_decisions.tsv',index=False,sep='\t',na_rep='reference')
print(a.groupby('method').pass_classification.sum())
