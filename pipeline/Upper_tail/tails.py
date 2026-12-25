"""Donor-level upper-tail analysis. Run with a separate output directory."""
import sys,hashlib,platform
from pathlib import Path
import numpy as np,pandas as pd,scipy
from scipy.stats import rankdata,wilcoxon,false_discovery_control
P=Path(__file__).resolve().parent;O=Path(sys.argv[1]);O.mkdir(exist_ok=True,parents=True)
print(platform.python_version(),np.__version__,pd.__version__,scipy.__version__)
def read(p):
 print(p.name,hashlib.sha256(p.read_bytes()).hexdigest())
 return pd.read_table(p,float_precision='round_trip')
def save(n,x):
 pd.DataFrame(x).to_csv(O/(n+'.tsv'),sep='\t',index=False,float_format='%.13g')
d=read(P/'input/scores.tsv.gz')
test=read(P/'pathways.tsv');state=test[test.state==1].pathway.tolist()
assert len(d)==9133 and d.donor_id.nunique()==9 and d.notna().all().all()
names=['TRADITIOM_dormancy','PreAdapted','Latency','Culture_drift']
C=['AUCell|'+n+'|up' for n in names]
def mask(x,k):
 f=np.zeros(len(x),bool);f[np.argsort(x.to_numpy())[::-1][:k]]=True
 return f
def auc(r,flag):
 k=flag.sum()
 return (r[flag].sum(axis=0)-k*(k+1)/2)/(k*(len(flag)-k))
rng=np.random.default_rng(42)
markers=['endothelial','fibroblast','perivascular']
composition=[];long=[];pairs=[];overlap=[]
for donor,m in d.groupby('donor_id'):
 n=len(m);r=rankdata(m[test.score],axis=0)
 for t in [.01,.05,.1,.2]:
  k=max(5,round(n*t));f=mask(m[C[0]],k)
  s=m[C[0]]
  composition.append([donor,t,n,k,k/n,s[f].median(),s[~f].median(),*auc(rankdata(m[markers],axis=0),f)])
  obs=auc(r,f)
  draws=np.array([(r[rng.choice(n,k,replace=False)].sum(0)-k*(k+1)/2)/(k*(n-k)) for _ in range(200)])
  mu=draws.mean(0);sd=draws.std(0);lo,hi=np.quantile(draws,[.025,.975],axis=0)
  for j,h in enumerate(test.itertuples()):
   long.append([donor,t,h.pathway,h.score,bool(h.state),n,k,obs[j],mu[j],sd[j],lo[j],hi[j],(obs[j]-mu[j])/sd[j]])
  if t!=.05:continue
  for mode in ['AUCell','rank_full','rank_disjoint']:
   st=['rank_'+a+('_disjoint' if mode=='rank_disjoint' and i else '') for i,a in enumerate(names)] if mode!='AUCell' else C
   y=mask(m[st[0]],k)
   for i,nm in enumerate(st):
    hit=mask(m[nm],k)
    if i:overlap.append([mode,donor,names[i]+'|up',(y&hit).sum()/(y|hit).sum()])
    for h,x in zip(test.itertuples(),auc(r,hit)):
     # Mask any readout with the same biological signature as its selector in every mode.
     if h.score==C[i]:continue
     pairs.append([mode,donor,names[i]+'|up',h.pathway,x])
a=pd.DataFrame(composition,columns='donor_id threshold pool_n tail_n tail_frac median_TRADITIOM_up_tail median_TRADITIOM_up_remainder auroc_endothelial auroc_fibroblast auroc_perivascular'.split())
save('S30',a)
print('5% panel medians',a[a.threshold==.05].iloc[:,-3:].median().to_dict())
b=pd.DataFrame(long,columns='donor_id threshold pathway score is_state_pathway pool_n tail_n auroc null_mean null_sd null_lo null_hi z'.split())
save('S31b',b)
summary=[]
for (t,key),u in b.groupby(['threshold','pathway']):
 v=u.auroc-.5
 summary.append([t,key,u.is_state_pathway.iloc[0],len(v),v.median()+.5,v.mean(),(v>0).sum(),(v<0).sum(),max((v>0).mean(),(v<0).mean()),wilcoxon(v).pvalue])
summ=pd.DataFrame(summary,columns='threshold pathway is_state_pathway n_donors median_auroc mean_effect n_above_half n_below_half frac_consistent wilcoxon_p'.split())
summ['q']=summ.groupby('threshold').wilcoxon_p.transform(lambda p:false_discovery_control(p))
save('S31',summ)
ov=pd.DataFrame(overlap,columns=['method','donor','control','jaccard']);save('overlap',ov)
v=ov.groupby(['method','control']).jaccard.agg(median_jaccard='median',n_donors='size').reset_index()
save('S31d',v[v.method=='AUCell'].drop(columns='method'))
p=pd.DataFrame(pairs,columns=['method','donor','defining_signature','pathway','auroc'])
save('donor_comparisons',p)
cs=p.groupby(['method','defining_signature','pathway']).auroc.agg(median_auroc='median',n_donors='size').reset_index()
save('S31c',cs[cs.method=='AUCell'].drop(columns='method'))
assert len(cs)==54*3
bs=np.random.default_rng(821).integers(0,9,(5000,9))
out=[];comp=[]
for method,g in p.groupby('method'):
 for path,x in g.groupby('pathway'):
  u=x.pivot(index='donor',columns='defining_signature',values='auroc')
  primary=u.pop(names[0]+'|up').to_numpy()
  assert len(primary)==9 and u.notna().all().all()
  for label in u:
   gap=primary-u[label].values
   lo,hi=np.quantile(np.median(gap[bs],axis=1),[.025,.975])
   comp.append([method,path,label,np.median(gap),lo,hi,int(sum(gap>0))])
  if path not in state:continue
  best=u.median().idxmax();val=u[best].median()
  out.append([method,path,len(u.columns),np.median(primary),best,val,np.median(primary)-val,np.median(primary)-u.drop(columns='Latency|up').median().max()])
r=pd.DataFrame(out,columns='method pathway n_controls TRAD_median largest_control control_median difference difference_without_Latency'.split())
save('S31e',r)
save('paired',pd.DataFrame(comp,columns='method pathway control median_paired_gap lower upper donors_higher'.split()))
for mode,g in r.groupby('method'):
 print(mode,'positive',sum(g.difference>0),'without Latency',sum(g.difference_without_Latency>0),'median gap',g.difference.median())
 print(g.loc[g.difference>0,['pathway','difference']].to_string(index=False))
print('PASS')
