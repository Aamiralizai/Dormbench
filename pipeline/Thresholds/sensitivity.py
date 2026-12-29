"""Descriptive ordering by RNA fraction and one contrast per series. Python 3.13."""
import sys,itertools,math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parents[1]
def source(n):
 f,=(ROOT/'Tables').glob(f'S{n}_*.tsv')
 return pd.read_table(f,keep_default_na=False)
def ordering(t,c):
 # Mann-Whitney probability from average ranks, half credit for a tie.
 a,b=t.ravel(),c.ravel()
 n=len(a)
 return (rankdata(np.r_[a,b])[:n].sum()-n*(n+1)/2)/(n*len(b))
def fractions():
 scores=pd.read_table(ROOT/'Cutoffs/scores.tsv')
 ref=source(84).set_index(['recipe','atlas','model','method','share'])
 keys=['recipe','atlas','model','method']
 result=[]
 for ids,g in scores.query('share>0').groupby(keys):
  g=g.sort_values(['share','donor'])
  assert g.groupby('share').donor.apply(tuple).nunique()==1
  assert not g.duplicated(['share','donor']).any()
  assert np.allclose(g.share.unique(),[.2,.5,.8])
  n=g.donor.nunique()
  assert len(g)==3*n
  mat=g[['score_'+str(j) for j in range(1,7)]].to_numpy().reshape(3,n,6)
  c,t=mat[:,:,:3],mat[:,:,3:]
  row=dict(zip(keys,ids),backgrounds=n)
  grid=np.array([[ordering(a,b) for b in c] for a in t])
  for i,p in enumerate([20,50,80]):
   assert abs(grid[i,i]-ref.loc[ids+(p/100,),'pooled'])<1e-9
   for j,q in enumerate([20,50,80]):row[f'target{p}_comparator{q}']=grid[i,j]
  pooled=ordering(t,c)
  assert abs(pooled-grid.mean())<1e-12
  row.update(mixed=pooled,matched_fraction_mean=np.trace(grid)/3)
  result.append(row)
 a=pd.DataFrame(result)
 assert len(a)==24
 a['mixed_minus_raw']=a.mixed-a.groupby(keys[:3]).mixed.transform(lambda x:x[a.loc[x.index,'method']=='raw'].item())
 print(a[keys+['target50_comparator50','mixed','mixed_minus_raw']].to_string(index=False))
 return a
def choices():
 r=source(47)
 g=r[(r.n_positive>=2)&(r.n_reference>=2)].copy()
 keys=['TRADITIOM_dormancy / signed','G2M_hallmark_control / inverse_proliferation']
 studies=[x[keys].to_numpy() for name,x in g.groupby('accession')]
 assert len(g)==42 and len(studies)==12
 def rho(x):
  a=rankdata(x,axis=1,method='average')
  a-=a.mean(axis=1,keepdims=True)
  numerator=(a[:,:,0]*a[:,:,1]).sum(axis=1)
  return numerator/np.sqrt((a[:,:,0]**2).sum(axis=1)*(a[:,:,1]**2).sum(axis=1))
 observed=rho(np.array([s.mean(0) for s in studies])[None])[0]
 vals=np.concatenate([rho(np.asarray(block)) for block in itertools.batched(itertools.product(*studies),2048)])
 assert np.isfinite(vals).all() and len(vals)==math.prod(map(len,studies))==184320
 data=dict(series=len(studies),eligible=len(g),series_mean_rho=observed,combinations=len(vals),positive=int((vals>0).sum()))
 data.update(dict(zip(['minimum','p025','median','p975','maximum'],np.quantile(vals,[0,.025,.5,.975,1],method='linear'))))
 print(data)
 return pd.DataFrame([data])
if __name__=='__main__':
 out=Path(sys.argv[1])
 out.mkdir(exist_ok=True,parents=True)
 for name,d in [('S91_fractions_crossed',fractions()),('S92_one_per_series',choices())]:
  d.to_csv(out/(name+'.tsv'),sep='\t',index=False,float_format='%.12g')
