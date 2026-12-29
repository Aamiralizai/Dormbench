"""Recalculate S75 and S82 using the reconstructed ranks and omission contrasts."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
base=Path(__file__).resolve().parent
source=Path(sys.argv[1]) if len(sys.argv)>1 else base
def tab(n):return pd.read_table(next((base.parent/'Tables').glob(f'S{n}_*.tsv')))
x=pd.read_table(source/'ranked_lists.tsv')
y=pd.read_table(source/'omissions.tsv')
assert len(x)==1400 and len(y)==54
assert not y.duplicated(['n','reference','target_omitted','ref_omitted']).any()
for r in tab(75).itertuples():
 t=x.loc[(x.n==r.n)&(x.reference==r.reference)]
 a=y.loc[(y.n==r.n)&(y.reference==r.reference)]
 assert len(t)==2*r.n and t.gene.is_unique and len(a)==9
 assert a.target_omitted.nunique()==a.ref_omitted.nunique()==3
 for arm,g in t.groupby('arm'):
  assert len(g)==r.n and g['rank'].tolist()==list(range(1,r.n+1))
  assert (g['shift'].is_monotonic_increasing if arm=='down' else g['shift'].is_monotonic_decreasing)
 u=t.loc[t.arm=='up','MCF7_change'];v=t.loc[t.arm=='down','MCF7_change']
 assert (u.count(),v.count())==(r.up_measured,r.down_measured)
 np.testing.assert_allclose([u.mean()-v.mean(),a.MCF7_delta.min(),a.MCF7_delta.max()],[r.MCF7_delta,r.leave_out_min,r.leave_out_max],atol=1e-9,rtol=0)
 print(r.n,r.reference,u.count(),v.count(),u.mean()-v.mean(),a.MCF7_delta.min(),a.MCF7_delta.max())
for r in tab(82).itertuples():
 t=x.loc[(x.n==r.n)&(x.arm==r.arm)]
 l=set(t.loc[t.reference=='Matrigel','gene']);h=set(t.loc[t.reference=='Soft','gene'])
 assert len(l&h)==r.intersection and abs(len(l&h)/len(l|h)-r.jaccard)<1e-9
print('S75 and S82 agree with all reconstructed summaries.')
