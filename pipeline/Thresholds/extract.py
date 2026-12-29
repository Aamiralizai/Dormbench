"""From the output of Cutoffs/prepare_replay.py, export sufficient statistics for calibration."""
import sys
from pathlib import Path
run=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(run/'src'))
from fixed import *
types=['Tumor','CAF','Endo','Immune']
def matrix(name):
 return read(name+'_counts.tsv.gz',index_col=0),read(name+'_groups.tsv',index_col=0)
def select(m):
 a=m.pivot(index='specimen',columns='group',values='cells').reindex(columns=types).fillna(0)
 v=m.groupby('specimen')[['donor']].first().reset_index()
 v['minimum']=v.specimen.map(a.min(axis=1))
 v['total']=v.specimen.map(a.sum(axis=1))
 v=v.sort_values(['minimum','total','specimen'],ascending=[False,False,True])
 v['preferred']=~v.donor.duplicated()
 return v
out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
panels={k:matrix(k) for k in ('Global','HTAPP')}
available=panels['Global'][0].index.intersection(panels['HTAPP'][0].index)
locks=json.loads((R/'config/frozen_atlases.json').read_text())['panels']
params=[];mass=[]
for label in ('atlas','MCF7','Matrix'):
 ix,func=check(label,available,locks[label])
 panel=ix.isin(markers-up-down)
 for donor in train:
  tum,*other=profiles(wu.loc[ix],donor)
  bg0=np.mean(other,axis=0)
  vals=func(np.array([(1-b)*tum+b*bg0 for b in B]))[0]
  params.append(dict(space=label,omission_id=donor,lo=tum[panel].sum(),hi=bg0[panel].sum(),beta=np.dot(B,vals-vals[0])/np.dot(B,B)))
 pure=unit(anchors(label).loc[ix].values.T) if label!='atlas' else None
 for atlas,(t,m) in panels.items():
  for row in select(m).query('preferred and minimum>=30',engine='python').itertuples():
   ids=[row.specimen+'__'+g for g in types]
   x=unit(t.loc[ix,ids].values.T)
   background=x[1:].mean(axis=0)
   base=x[:1] if pure is None else pure
   for j,u in enumerate(base):
    mass.append(dict(atlas=atlas,donor=row.donor,space=label,library=j+1,pure=u[panel].sum(),background=background[panel].sum()))
for name,data in [('calibration',params),('markers',mass)]:
 pd.DataFrame(data).to_csv(out/(name+'.tsv'),sep='\t',index=False,float_format='%.17g')
 print(name,len(data))
