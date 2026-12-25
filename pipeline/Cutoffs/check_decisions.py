"""Reconstruct 18 training cutoffs and audit every archived binary call from numeric scores."""
from pathlib import Path
import itertools,sys
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent
D=P.parent/'Tables'
R=Path(sys.argv[1]) if len(sys.argv)>1 else P
def t(f):return pd.read_table(f,float_precision='round_trip')
s=t(R/'scores.tsv');v=t(R/'libraries.tsv')
f=t(D/'model_folds.tsv')
assert len(s)==len(f)==3288
assert not s.duplicated(['atlas','specimen','model','recipe','share','method']).any()
for k in ['atlas','donor','source','specimen','minimum','recipe','model','share','method']:
 assert s[k].equals(f[k]),k
calls=0
for model in ['MCF7','Matrix']:
 lib=v[v.model==model]
 assert len(lib)==lib.library.nunique()==6
 pairs=np.array(list(itertools.product(range(3),range(3,6))))
 cut=t(R/(model+'_cutoffs.tsv'))
 assert cut.shape==(9,3)
 assert (lib.library.values[pairs[:,0]]==cut.zero_id).all()
 assert (lib.library.values[pairs[:,1]]==cut.target_id).all()
 mid=np.array([np.delete(lib.score.values,p).mean() for p in pairs])
 np.testing.assert_allclose(mid,cut.raw_midpoint.values,rtol=0,atol=1e-14)
 print(model,'cutoffs',len(mid),'range',mid.min(),mid.max())
 z=s[s.model==model]
 scores=z[['score_'+str(j) for j in range(1,7)]].values
 for number,target in enumerate(['zero','full']):
  binary=scores[:,pairs[:,number]]>=mid
  calls+=binary.size
  assert [''.join(c) for c in np.where(binary,'Y','N')]==f.loc[z.index,target+'_bits'].tolist()
  np.testing.assert_allclose(binary.mean(axis=1),f.loc[z.index,target],rtol=0,atol=1e-9)
 np.testing.assert_allclose(scores[:,3:].mean(axis=1)-scores[:,:3].mean(axis=1),f.loc[z.index,'gap'],rtol=0,atol=1e-9)
print(calls,'individual calls agree, including repeated and zero-background calculations. These are not independent observations.')
if R!=P:
 for prefix,src in [('S55_','source_summary'),('S56_','external_donors'),('S57_','external_summary'),('S58_','model_summary'),('model_folds','model_folds')]:
  ref=t(next(D.glob(prefix+'*.tsv')));new=t(R/(src+'.tsv'))
  pd.testing.assert_frame_equal(ref[new.columns],new,check_dtype=False,atol=1e-9,rtol=1e-8)
  print(prefix,len(ref),'rows reconciled to expression rerun')
print('PASS')
