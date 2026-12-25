"""Recompute S9–S12 from source profiles. Run python bulk.py INPUT_DIRECTORY OUTPUT_DIRECTORY."""
import sys,os,csv,gzip,json,hashlib,platform
from pathlib import Path
import numpy as np, pandas as pd, scipy
from scipy.stats import rankdata
I,O=map(Path,sys.argv[1:3]);O.mkdir(exist_ok=True,parents=True)
print(platform.python_version(),np.__version__,pd.__version__,scipy.__version__)
def save(df,name):df.to_csv(O/(name+'.tsv'),sep='\t',index=False,float_format='%.14g')
def load(name):
 p=I/name
 with p.open('rb') as f:print(name,hashlib.file_digest(f,'sha256').hexdigest())
 return p
def scanmeta():
 tabs=[]
 for key in ('GPL11154','GPL18573'):
  with gzip.open(load(key+'.gz'),'rt') as f:
   cols={}
   for line in f:
    if line.startswith('!Sample_'):
     row=next(csv.reader([line],delimiter='\t'))
     if row[0]=='!Sample_title':cols['title']=row[1:]
     if row[0]=='!Sample_geo_accession':cols['GSM']=row[1:]
     if row[1].startswith('er status: '):cols['ER']=[{'1':'Positive','0':'Negative'}.get(v.split(': ')[-1],'Unknown') for v in row[1:]]
     if row[1].startswith('scan-b external id: '):cols['ext']=[v.split(': ')[-1].split('.')[0] for v in row[1:]]
   tabs.append(pd.DataFrame(cols).assign(platform=key))
 t=pd.concat(tabs).set_index('title',verify_integrity=True)
 t['case']=t.index.str.replace('repl$','',regex=True)
 t['primary']=t.index==t.case
 assert len(t)==3409 and t.primary.sum()==3273 and set(t.case)==set(t[t.primary].index)
 print('SCAN-B validation',t.groupby('case').ER.nunique().value_counts().to_dict(),t.groupby('case').ext.nunique().value_counts().to_dict())
 assert t.groupby('case').ER.nunique().max()==1 and t.groupby('case').ext.nunique().max()==1
 save(t.drop(columns='ext').reset_index(),'SCANB_mapping')
 return t
meta=scanmeta()
mb=pd.read_table(load('mb.txt'),comment='#').set_index('SAMPLE_ID')
tc=pd.read_table(load('tcga.txt'),comment='#').set_index('PATIENT_ID')
panel=pd.read_csv(load('signature_panel.csv'),keep_default_na=False)
markers=json.loads(load('wp3_compartment_markers.json').read_text())
matrices={};common=None
for name,fn in [('METABRIC','wp9_expr_METABRIC.csv'),('SCAN-B','scan.gz'),('TCGA-BRCA','wp9_expr_TCGA.csv')]:
 e=pd.read_csv(load(fn),index_col=0,dtype=None,keep_default_na=False,na_values=[""],low_memory=False).astype('float32')
 assert e.index.is_unique and e.columns.is_unique and not e.isna().all(axis=1).any()
 print(name,e.shape,'missing',e.isna().sum().sum())
 if name=='SCAN-B':
  assert set(meta.index)==set(e.columns)
  matrices['All profiles']=(e,meta.ER.reindex(e.columns))
  e=e.loc[:,meta.primary.reindex(e.columns)]
  assert set(e.columns)==set(meta.case) and len(e.columns)==3273
  er=meta.ER.reindex(e.columns)
 if name=='METABRIC':
  ids=mb.loc[e.columns,'PATIENT_ID']
  assert ids.nunique()==1980==e.shape[1]
  er=mb.loc[e.columns,'ER_STATUS']
 if name=='TCGA-BRCA':
  ids=e.columns.str[:12]
  assert ids.nunique()==1095==e.shape[1] and (e.columns.str[13:15]=='01').all()
  er=pd.Series(tc.ER_STATUS_BY_IHC.reindex(ids).values,index=e.columns)
 print(name,er.value_counts(dropna=False).to_dict())
 m=e.mean(axis=1);g=set(m[m>m.quantile(.25)].index)
 common=g if common is None else common&g
 matrices[name]=(e,er)
print('common genes',len(common));save(pd.DataFrame({'gene':sorted(common)}),'common_genes')
def corr(a,b):
 a=rankdata(a,axis=-1);b=rankdata(b,axis=-1)
 a-=a.mean(axis=-1,keepdims=True);b-=b.mean(axis=-1,keepdims=True)
 return (a*b).sum(axis=-1)/np.sqrt((a*a).sum(axis=-1)*(b*b).sum(axis=-1))
records={k:[] for k in ('S9','S10','S11','S12','Sensitivity','Summary')}
def run(name,e,er,mode,seed):
 rng=np.random.default_rng(seed)
 means=e.mean(axis=1);bins=pd.qcut(means,10,labels=False,duplicates='drop').to_numpy()
 pools={j:np.flatnonzero(bins==j) for j in np.unique(bins)}
 X=e.values.copy();X-=np.nanmean(X,axis=1,keepdims=True);X/=np.nanstd(X,axis=1,ddof=1,keepdims=True)+1e-9
 def idx(genes):return np.array([e.index.get_loc(g) for g in genes if g in e.index],dtype=int)
 comp={k:np.nanmean(X[idx(v)],axis=0) for k,v in markers.items()}
 def avg(labels):return np.mean([comp[k] for k in labels],axis=0)
 st=avg(['CAFs','PVL','Endothelial']);ca=comp['Cancer Epithelial']
 targets=[st,ca,comp['Endothelial'],comp['CAFs'],avg(['T-cells','Myeloid','B-cells','Plasmablasts'])]
 pos=er.eq('Positive').to_numpy();neg=er.eq('Negative').to_numpy()
 assert np.array_equal(e.columns,er.index)
 nulls=[]
 for (sig,d),group in panel.groupby(['signature','direction']):
  ix=idx(group.gene);n=len(ix);label=sig+'|'+d
  if n<3:continue
  z=X[ix];v=np.nanmean(z,axis=0);r=corr(v,st)
  key=dict(cohort=name,signature=sig,direction=d,n_genes=n,r_observed=r)
  if mode=='primary':
   records['S9'].append(dict(cohort=name,score=label,**dict(zip(['r_stroma','r_cancer','r_endothelial','r_CAFs','r_immune'],[corr(v,x) for x in targets]))))
   a,b=v[pos].mean(),v[neg].mean()
   coef=np.polyfit(ca,v,1);res=v-np.polyval(coef,ca)
   records['S12'].append(dict(cohort=name,score=label,er_pos_mean=a,er_neg_mean=b,diff=a-b,diff_purity_adjusted=res[pos].mean()-res[neg].mean(),n_pos=pos.sum(),n_neg=neg.sum()))
  if n<20:continue
  if mode=='primary':
   total=np.nansum(z,axis=0);nobs=np.isfinite(z).sum(axis=0)
   loo=np.concatenate([corr((total-np.nan_to_num(z[j:j+96]))/(nobs-np.isfinite(z[j:j+96])),st) for j in range(0,n,96)])
   worst=np.abs(loo-r).argmax()
   boot=[]
   for _ in range(10):
    ii=rng.integers(len(v),size=(100,len(v)));boot.extend(corr(v[ii],st[ii]))
   lo,hi=np.quantile(boot,[.025,.975])
   records['S11'].append(dict(**key,loo_min=loo.min(),loo_max=loo.max(),max_gene_delta=abs(loo[worst]-r),top_gene=e.index[ix[worst]],boot_ci_low=lo,boot_ci_high=hi))
  cnt=np.unique(bins[ix],return_counts=True)
  draws=[]
  for _ in range(100):
   picked=np.concatenate([rng.choice(pools[b],size=k,replace=False) for b,k in zip(*cnt)])
   draws.append(np.nanmean(X[picked],axis=0))
  rr=corr(np.asarray(draws),st);sd=rr.std();mu=rr.mean();nulls.append(mu)
  result=dict(**key,null_mean=mu,null_sd=sd,z=(r-mu)/sd,p_emp=min(1,2*(min((rr>=r).sum(),(rr<=r).sum())+1)/101))
  if mode=='primary':records['S10'].append(result)
  else:records['Sensitivity'].append(dict(analysis=mode,**result))
  if label=='TRADITIOM_dormancy|up':print(mode,name,n,'rho',float(r),'null',float(mu),'z',float(result['z']))
 records['Summary'].append(dict(cohort=name,analysis=mode,seed=seed,profiles=e.shape[1],genes=len(e),arms=len(nulls),mean_null_r=np.mean(nulls),median_null_r=np.median(nulls)))
 for k,v in records.items():
  if v:save(pd.DataFrame(v),k)
for j,name in enumerate(['METABRIC','SCAN-B','TCGA-BRCA']):
 e,er=matrices[name]
 run(name,e,er,'primary',142+j)
 run(name,e.loc[sorted(common)],er,'common',242+j)
run('SCAN-B',*matrices['All profiles'],'including_replicates',342)
print('COMPLETE', {k:len(v) for k,v in records.items()})
