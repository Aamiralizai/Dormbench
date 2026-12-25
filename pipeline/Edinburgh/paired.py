"""Edinburgh paired analyses. Run python paired.py CACHE OUTPUT from this directory."""
from pathlib import Path
import sys,gzip,json,re,hashlib,platform
import pandas as pd,numpy as np,scipy
from scipy.stats import spearmanr
from fetch import fetch
root=Path(__file__).resolve().parent
inp=root/'input';out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
print(platform.python_version(),pd.__version__,np.__version__,scipy.__version__)
files=fetch(Path(sys.argv[1]))
for f in sorted(inp.glob('*')):print(f.name,hashlib.sha256(f.read_bytes()).hexdigest())
def save(k,d):
 d.to_csv(out/(k+'.tsv'),index=False,sep='\t',float_format='%.13g',lineterminator='\n')
 print(k,d.shape)
ids=['GSE111563','GSE59515']
main='TRADITIOM_dormancy|up'
panel=pd.read_table(inp/'panel.tsv',keep_default_na=False)
assert not panel.duplicated().any()
arms={s+'|'+d:g.gene.tolist() for (s,d),g in panel.groupby(['signature','direction'])}
markers=json.loads((inp/'wp3_compartment_markers.json').read_text())
sets={**arms,**{'marker_'+k:markers[k] for k in ['CAFs','PVL','Endothelial']}}
platform_table=pd.read_table(files['GPL10558'],comment='!',encoding='latin1',usecols=['ID','ILMN_Gene'],keep_default_na=False).set_index('ID').ILMN_Gene
assert platform_table.index.is_unique
data={};wide={};roster=[]
for k in ids:
 x=pd.read_table(files[k],index_col=0,comment='!')
 assert x.index.is_unique and x.columns.is_unique and np.isfinite(x.values).all()
 data[k]=x
 with gzip.open(files[k],'rt',encoding='latin1') as f:
  for line in f:
   if line.startswith('!Sample_title'):titles=line.replace('"','').strip().split('\t')[1:]
   if line.startswith('!Sample_geo_accession'):gsms=line.replace('"','').strip().split('\t')[1:]
   if line.startswith('!series_matrix_table_begin'):break
 assert list(x)==gsms
 records=[]
 for gsm,title in zip(gsms,titles,strict=True):
  if k==ids[0]:
   pat,t=re.fullmatch('Breasttumour_Patient(X.+)_Timepoint([124])',title).groups()
   visit={'1':'baseline','2':'early_0_120d','4':'late_gt120d'}[t]
  else:
   t,pat=re.fullmatch(r'Breast\.Tumour(\.PreLet|wLet|\.3mLet)\.patient(.+)',title).groups()
   visit={'.PreLet':'baseline','wLet':'week_2','.3mLet':'month_3'}[t]
  records.append([pat,visit,gsm])
 wide[k]=pd.DataFrame(records,columns=['patient','visit','gsm']).pivot(index='patient',columns='visit',values='gsm')
 print(k,x.shape,len(wide[k]),x.min().min(),x.max().max())
shared=set(wide[ids[0]].index.str.removeprefix('X')) & set(wide[ids[1]].index)
print('Ambiguous identifiers',sorted(shared))
assert shared=={'226','341','373R'}
common=data[ids[0]].index.intersection(data[ids[1]].index)
mapped=platform_table.reindex(common).dropna()
mapped=mapped[mapped!='']
print('common probes',len(common),'mapped',len(mapped),'genes',mapped.nunique())
frames={}
for k,t in wide.items():
 for pat,row in t.iterrows():
  roster.append([k,pat,row.get('baseline'),row.get('early_0_120d'),row.get('late_gt120d'),row.get('week_2'),row.get('month_3'),'eligible' if pd.notna(row.baseline) else 'no baseline','possible overlap' if pat.removeprefix('X') in shared else 'no matching label'])
 # One value per gene and sample using the original WP6 maximum-probe rule.
 frames[k]=data[k].loc[mapped.index].groupby(mapped).max()
flow=pd.DataFrame(roster,columns=['series','patient','baseline','early_0_120d','late_gt120d','week_2','month_3','pair_status','cross_series_id'])
save('S29',flow)
bb=[data[k].loc[common,wide[k].baseline.dropna()].rank(axis=0) for k in ids]
corr=pd.concat(bb,axis=1).corr().loc[bb[0].columns,bb[1].columns]
cent=pd.concat([x.sub(x.mean(axis=1),axis=0) for x in bb],axis=1).corr().loc[bb[0].columns,bb[1].columns]
links=[]
for pat in sorted(shared):
 a=wide[ids[0]].loc['X'+pat,'baseline'];b=wide[ids[1]].loc[pat,'baseline']
 links.append([pat,a,b,len(common),corr.loc[a,b],cent.loc[a,b]])
save('linkage',pd.DataFrame(links,columns=['label','GSE111563','GSE59515','probes','spearman','centered_rank_correlation']))
print('Top two correlations',corr.stack().nlargest(2).values)
windows=[(ids[0],'late_gt120d',37),(ids[1],'month_3',25),(ids[1],'week_2',25)]
deltas=[];stats=[];sens=[];coverage=[];scores=[]
def fit(y,x):
 slope,intercept=np.polyfit(x,y,1)
 return [np.mean(y),intercept,spearmanr(x,y).statistic,slope]
def boot(y,x,idx):
 a=y[idx];b=x[idx];am=a.mean(1);bm=b.mean(1)
 c=b-bm[:,None];v=(c*c).sum(1)
 assert (v>0).all()
 intercept=am-bm*(c*a).sum(1)/v
 return [*np.quantile(am,[.025,.975]),*np.quantile(intercept,[.025,.975])]
for j,(k,visit,n) in enumerate(windows):
 pairs=wide[k][['baseline',visit]].dropna()
 assert len(pairs)==n and len(set(pairs.to_numpy().ravel()))==2*n
 for mode in ['primary','exclude_matching_ids','within_sample_ranks']:
  p=pairs if mode!='exclude_matching_ids' else pairs[~pairs.index.str.removeprefix('X').isin(shared)]
  assert len(p)==n-(3 if mode=='exclude_matching_ids' else 0)
  X=frames[k][p.baseline.tolist()+p[visit].tolist()]
  if mode=='within_sample_ranks':X=X.rank(axis=0,pct=True)
  sd=X.std(axis=1,ddof=1)
  Z=X.sub(X.mean(1),axis=0).div(sd.where(sd>0),axis=0)
  q={}
  for name,genes in sets.items():
   measured=[g for g in genes if g in Z.index and sd[g]>0]
   if mode=='primary':coverage.append([k,visit,name,len(genes),len(measured)])
   if len(measured)>=3:q[name]=Z.loc[measured].mean(0)
  score=pd.DataFrame(q)
  score['stroma']=score.filter(regex='^marker_').mean(1)
  d=pd.DataFrame(score.loc[p[visit]].values-score.loc[p.baseline].values,columns=score.columns,index=p.index)
  x=d.stroma.values;y=d[main].values
  assert x.min()<0<x.max()
  sens.append([k,visit,mode,len(p),*fit(y,x),int((y>0).sum()),x.min(),x.max()])
  if mode!='primary':continue
  scores.append(score.rename_axis('gsm').reset_index().assign(series=k,window=visit))
  change=d.add_prefix('d_')
  deltas.append(pd.concat([p.rename(columns={'baseline':'pre',visit:'post'}),change],axis=1).reset_index().assign(series=k,window=visit))
  idx=np.random.default_rng(20261225+j).integers(n,size=(5000,n))
  for col in arms:
   if col not in d:continue
   y=d[col].values
   mean,ic,rho,slope=fit(y,x)
   stats.append([k,visit,col,n,mean,ic,rho,slope,int((y>0).sum()),ic/mean if abs(mean)>=.05 else np.nan,*boot(y,x,idx)])
summary=pd.DataFrame(stats,columns=['series','window','score','pairs','mean_change','intercept','spearman_rho','slope','increases','intercept_over_mean','mean_low','mean_high','intercept_low','intercept_high'])
detail=pd.concat(deltas,ignore_index=True)
assert len(detail)==87 and not detail.duplicated(['pre','post']).any()
assert not detail.duplicated(['series','window','patient']).any()
save('S17',summary)
save('S18',detail[['series','window','patient','pre','post','d_stroma']+[c for c in detail if c.startswith('d_') and c!='d_stroma']])
save('S29b',pd.DataFrame(sens,columns=['series','window','scoring','pairs','mean_change','intercept','spearman_rho','slope','increases','min_stromal_change','max_stromal_change']))
save('coverage',pd.DataFrame(coverage,columns=['series','window','score','input_genes','used_genes']))
save('sample_scores',pd.concat(scores,ignore_index=True))
print(summary[summary.score==main].to_string(index=False))
