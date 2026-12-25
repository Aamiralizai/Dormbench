"""Read-only check for the S36 and S37 series. Argument is an XLSX path."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import chi2
P=Path(__file__).resolve().parent/'output'
def t(k):return pd.read_table(P/(k+'.tsv'))
s=pd.ExcelFile(sys.argv[1])
for k,pairs in [('36',['METABRIC','Endocrine']),('37',['TCGA_OS','TCGA_DFS'])]:
 for suffix,name in zip(['','b','c','d','e','f'],['models','comparisons','windows','calibration','models','flow']):
  a=t(name);g=pairs[:1] if suffix in ('','c') else pairs[1:] if suffix=='e' else pairs
  a=a[a.analysis.isin(g)].reset_index(drop=True)
  if k=='37' and name=='calibration':a=a.dropna(axis=1,how='all')
  b=s.parse('S'+k+suffix,header=2)
  pd.testing.assert_frame_equal(a,b,check_dtype=False,rtol=1e-9,atol=1e-12)
  print('Matched S'+k+suffix,len(a))
flow=t('flow').set_index('analysis')
assert (flow.events==flow.early_events+flow.events_after5).all()
assert (flow.events_5_20<=flow.events_after5).all()
assert flow.landmark_n.tolist()==[989,719,183,345]
assert flow.landmark_events.tolist()==[252,185,38,26]
mods=t('models').set_index(['analysis','model'])
for r in t('comparisons').itertuples():
 x=mods.loc[r.analysis,r.reference];y=mods.loc[r.analysis,r.expanded]
 assert x.n==y.n==r.n and x.events==y.events==r.events
 X,Y=[set(m.terms.split(' + ')) for m in [x,y]]
 assert X<Y and len(Y-X)==r.df and Y-X==set(r.added.split(' + '))
 assert abs(r.LR-2*(y.logL-x.logL))<1e-6 and abs(r.P-chi2.sf(r.LR,r.df))<1e-9
for b in t('paired').itertuples():
 z=mods.loc[b.analysis];k=b.measure[6:]
 assert b.successful==1000 and abs(b.estimate-(z.loc[1,k]-z.loc[0,k]))<1e-8
for (co,i),d in t('calibration').groupby(['analysis','model']):
 assert d.n.sum()==flow.loc[co,'landmark_n']
 assert (d.predicted.between(0,1)&d.observed.dropna().between(0,1).reindex(d.index,fill_value=True)).all()
print('Verified flow, event counts, 56 nested comparisons, eight paired changes and calibration groups.')
assert flow.profiles.tolist()==[1980,1980,1095,1095]
for tag,ne,nd in [('METABRIC',151,96),('Endocrine',117,75)]:
 a=t('incidence').query('analysis==@tag').set_index('measure')
 assert a.resamples.eq(2000).all() and a.RFS_by10.eq(ne).all() and a.other_by10.eq(nd).all()
 v=a.estimate
 assert abs(v.net_RFS-v.RFS_CIF-v.net_minus_CIF)<1e-10 and v.RFS_CIF+v.other_death_CIF<=1
 for m,z in t('calibration').query('analysis==@tag').groupby('model'):
  assert z.other_to10.sum()==nd and z.events_to10.sum()==ne
  assert (z.observed+z.other_CIF<=1+1e-10).all() and (z.observed<=z.net_1_KM+1e-10).all()
for key,z in t('curves').groupby(['score','group']):
 assert z.CIF.is_monotonic_increasing and z.death_CIF.is_monotonic_increasing
 assert (z.CIF+z.death_CIF<=1+1e-10).all() and (z.CIF<=z.net+1e-10).all()
assert t('other_death_models').groupby(['analysis','model']).ngroups==12
for tag,z in t('eligibility').groupby('analysis'):
 assert z.n.is_monotonic_decreasing and z.events.is_monotonic_decreasing
 assert np.isclose(z.iloc[0].HR,mods.loc[(tag,1),'HR'])
for tag,n in [('TCGA_OS',32),('TCGA_DFS',24)]:
 z=t('horizons').query('analysis==@tag and endpoint_year==10')
 assert z.followed_beyond.tolist()==[n,n] and z.years_after_entry.eq(10-flow.loc[tag,'entry_y']).all()
print('Verified competing deaths, incidence, follow-up, stage sensitivity and support.')
print('PASS')
