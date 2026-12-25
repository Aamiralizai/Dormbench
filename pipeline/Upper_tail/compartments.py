"""Summarize the original combined scores for Figure S1 without exporting cell identifiers."""
from pathlib import Path
import sys,hashlib
import pandas as pd
src=Path(sys.argv[1]);O=Path(sys.argv[2]);O.mkdir(exist_ok=True,parents=True)
print(src.name,hashlib.sha256(src.read_bytes()).hexdigest())
p=pd.read_csv(src,usecols=lambda c:c=='celltype_major' or c.endswith('|combined'))
assert p.shape==(100064,23) and p.celltype_major.nunique()==9
out=[]
for label,b in p.groupby('celltype_major'):
 for k in p.columns[1:]:
  method,sig,_=k.split('|')
  v=b[k]
  assert v.notna().all()
  out.append([label,method,sig,len(v),v.mean(),v.median(),v.quantile(.25),v.quantile(.75)])
df=pd.DataFrame(out,columns='compartment method signature cells mean median q25 q75'.split())
df.to_csv(O/'compartments.tsv',sep='\t',index=False,float_format='%.10g')
print(df.loc[df.groupby(['method','signature'])['mean'].idxmax(),['method','signature','compartment']].to_string(index=False))
print('PASS')
