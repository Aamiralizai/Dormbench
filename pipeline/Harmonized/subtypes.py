"""Post hoc donor-level analysis of differences in compartment contrasts across subtypes."""
from pathlib import Path
import numpy as np,pandas as pd,scipy,sys,platform
from scipy.stats import rankdata,false_discovery_control,wilcoxon
P=Path(__file__).resolve().parent
O=Path(sys.argv[2]);O.mkdir(exist_ok=True,parents=True)
b=pd.read_table(P/'input/donors.tsv')
s26=pd.read_excel(sys.argv[1],sheet_name='S26',header=2)
assert (b.n_cells>=10).all() and b.groupby('donor_id').subtype.nunique().max()==1
print(platform.python_version(),np.__version__,pd.__version__,scipy.__version__)
primary=sorted(b.signature.unique())
assert len(primary)==7
h=b.pivot(index=['donor_id','subtype'],columns=['celltype_major','signature'],values='mean_score')
rows=[];pairs=[]
for comp in ['Endothelial','CAFs','PVL']:
 d=(h['Cancer Epithelial']-h[comp])[primary].dropna()
 assert not (h['Cancer Epithelial']-h[comp])[primary].notna().sum(axis=1).between(1,6).any()
 sub=d.index.get_level_values('subtype')
 for label,mask in [('all',np.ones(len(sub),bool)),('ER+',sub=='ER+'),('non-ER+',sub!='ER+')]:
  v=s26.loc[(s26.compartment==comp)&(s26.cohort==label)].set_index('signature').loc[primary]
  assert (v.n_donors==sum(mask)).all() and np.allclose(d[mask].mean(),v.mean_diff)
  assert np.allclose(wilcoxon(d[mask],axis=0,method='exact').pvalue,v.wilcoxon_p)
 print('Verified against S26',comp,dict(sub.value_counts()))
 ranks=rankdata(d,axis=0)
 rng=np.random.default_rng(1729)
 idx=np.vstack([np.arange(len(d)),rng.random((50000,len(d))).argsort(axis=1)])
 # Randomly reassign entire donor vectors to the fixed subtype positions.
 # H is an increasing affine transform of the rank sum statistic for fixed n.
 stat=sum(np.square(ranks[idx[:,sub==k]].sum(axis=1))/sum(sub==k) for k in sorted(set(sub)))
 assert (d.nunique()==len(d)).all()
 H=12*stat[0]/(len(d)*(len(d)+1))-3*(len(d)+1)
 count=(stat[1:]>=stat[0]-1e-9).sum(axis=0)
 for score,hh,ge in zip(primary,H,count):
  row=dict(compartment=comp,signature=score)
  for k,name in [('ER+','ER_pos'),('TNBC','TNBC'),('HER2+','HER2_pos')]:
   v=d.loc[sub==k,score];row['n_'+name]=len(v);row['median_'+name]=v.median()
  rows.append(dict(**row,H=hh,at_least_observed=ge,permutations=50000,p_perm=(1+ge)/50001))
 pairs.append(d.reset_index().assign(compartment=comp))
res=pd.DataFrame(rows)
res['q_BH_21']=false_discovery_control(res.p_perm)
for name,data in [('S26b',res),('paired_differences',pd.concat(pairs))]:
 data.to_csv(O/(name+'.tsv'),sep='\t',index=False,float_format='%.14g',lineterminator='\n')
print(res.to_string(index=False))
print('q < 0.05',sum(res.q_BH_21<.05))
print('PASS')
