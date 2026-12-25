"""Sensitivity of observed donor rates to split and study weights. No refitting."""
from pathlib import Path
import pandas as pd,numpy as np,sys
P=Path(__file__).resolve().parent;D=P.parent/'Tables';O=Path(sys.argv[1]);O.mkdir(exist_ok=True,parents=True)
f=pd.read_table(D/'model_folds.tsv')
x=f[(f.recipe=='Equal')&(f.share==.5)&(f.minimum>=30)&(f.method.isin(['adjusted','known']))]
spl=[];src=[]
for k,y in x.groupby(['atlas','model','method']):
 assert len(y)==y.donor.nunique()==(75 if k[0]=='Global' else 16)
 a,b=[np.array([[float(v=='Y') for v in s] for s in y[c+'_bits']]) for c in ['zero','full']]
 assert np.allclose(y.zero,a.mean(1)) and np.allclose(y.full,b.mean(1))
 for i,(u,v) in enumerate(zip(a.mean(0),b.mean(0)),1):spl.append((*k,i,u,v,int(u<=.05 and v>=.8)))
 if k[0]=='Global':
  for name,z in y.groupby('source'):
   other=y[y.source!=name]
   src.append((*k,name,len(z),int(round(z.zero.sum()*9)),int((z.zero>0).sum()),z.zero.mean(),z.full.mean(),other.zero.mean(),other.full.mean()))
 print(k,'passing',sum(r[-1] for r in spl[-9:]),'zero-positive donors',sum(y.zero>0),'equal sources',y.groupby('source')[['zero','full']].mean().mean().values)
for n,l,h in [('splits',spl,'split zero full passes'),('sources',src,'source n zero_calls donors_with_call zero full omit_zero omit_full')]:
 pd.DataFrame(l,columns=('atlas model method '+h).split()).to_csv(O/(n+'.tsv'),sep='\t',index=False,float_format='%.12g')
s=pd.read_table(next(D.glob('S57_*')))
print(s[(s.cut==30)&(s.recipe=='Equal')&(s.share==.5)][['atlas','n','improved']])
print('PASS')
