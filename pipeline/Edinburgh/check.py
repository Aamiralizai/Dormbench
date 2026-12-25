"""Independent checks against a submitted workbook, with optional fresh recalculation."""
import sys,tempfile,subprocess
from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import linregress
root=Path(__file__).resolve().parent
out=root/'output'
def read(k):return pd.read_table(out/(k+'.tsv'))
def check(a,b):np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-10,equal_nan=True)
book=pd.ExcelFile(sys.argv[1])
for k in ['S17','S18','S29','S29b']:
 a=read(k);b=book.parse(k,header=2)
 pd.testing.assert_frame_equal(a.fillna(''),b.fillna(''),check_dtype=False,rtol=1e-10,atol=1e-12)
 print(k,len(b),'rows match')
w=read('S29');d=read('S18');s=read('S17');b=read('S29b');q=read('sample_scores')
assert len(w)==64 and w.baseline.isna().sum()==2
assert set(w.query("baseline.isna()",engine='python').patient)=={'X147','X399'}
assert len(d)==87 and not d.duplicated(['pre','post']).any()
assert not d.duplicated(['series','window','patient']).any()
assert not q.duplicated(['window','gsm']).any()
assert d[d.window=='week_2'].pre.tolist()==d[d.window=='month_3'].pre.tolist()
assert len(set(d.post)&set(d.pre))==0
assert q.gsm.nunique()==149 and len(q)==174
assert set(w.loc[w.cross_series_id=='possible overlap','patient'].str.lstrip('X'))=={'226','341','373R'}
for j,(window,n) in enumerate([('late_gt120d',37),('month_3',25),('week_2',25)]):
 pair=d[d.window==window];m=w.set_index(['series','patient']).loc[pd.MultiIndex.from_frame(pair[['series','patient']])]
 assert len(pair)==n and list(m.baseline)==list(pair.pre) and list(m[window])==list(pair.post)
 v=q[q.window==window].set_index('gsm')
 check(v.stroma,v[['marker_CAFs','marker_PVL','marker_Endothelial']].mean(1))
 for col in [c[2:] for c in pair if c.startswith('d_')]:
  check(v.loc[pair.post,col].to_numpy()-v.loc[pair.pre,col].to_numpy(),pair['d_'+col])
 x=pair.d_stroma.to_numpy()
 group=s[s.window==window]
 assert len(group)==32
 for row in group.itertuples():
  y=pair['d_'+row.score].to_numpy()
  fit=linregress(x,y)
  rank=pair.d_stroma.rank().corr(pd.Series(y,index=pair.index).rank())
  check([row.pairs,row.mean_change,row.intercept,row.spearman_rho,row.slope,row.increases,row.intercept_over_mean],
        [n,y.mean(),fit.intercept,rank,fit.slope,sum(y>0),fit.intercept/y.mean() if abs(y.mean())>=.05 else np.nan])
  if row.score=='TRADITIOM_dormancy|up':
   idx=np.random.default_rng(20261225+j).integers(n,size=(5000,n))
   beta=np.array([np.linalg.lstsq(np.c_[np.ones(n),x[i]],y[i],rcond=None)[0][0] for i in idx])
   check([row.mean_low,row.mean_high,row.intercept_low,row.intercept_high],np.r_[np.percentile(y[idx].mean(1),[2.5,97.5]),np.percentile(beta,[2.5,97.5])])
   primary=b[(b.window==window)&(b.scoring=='primary')].iloc[0]
   check([primary.mean_change,primary.intercept],[y.mean(),fit.intercept])
   assert b[(b.window==window)&(b.scoring=='exclude_matching_ids')].pairs.item()==n-3
   print(window,n,int(sum(y>0)),y.mean(),fit.intercept,rank)
assert len(b)==9 and (b.mean_change>0).all()
print('Checked sample links, 87 unique sample pairs, 96 regressions, primary bootstrap intervals and 9 sensitivity rows')
if len(sys.argv)>2:
 with tempfile.TemporaryDirectory() as tmp:
  subprocess.run([sys.executable,'-B',str(root/'paired.py'),sys.argv[2],tmp],check=True)
  for f in sorted(out.glob('*.tsv')):
   a=pd.read_table(f);b=pd.read_table(Path(tmp)/f.name)
   pd.testing.assert_frame_equal(a,b,rtol=1e-9,atol=1e-10)
   print('Rescored',f.name,'matched')
print('PASS')
