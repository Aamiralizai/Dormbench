"""Run from the Cohorts directory with python cohorts.py INPUT OUTPUT.
Only aggregate outputs are written. The WP9 primary tumor matrices are required.
"""
import sys,hashlib,platform,json
from pathlib import Path
import pandas as pd,numpy as np,scipy
from scipy.stats import rankdata
P=Path(__file__).resolve().parent
I,O=map(Path,sys.argv[1:3]);O.mkdir(parents=True,exist_ok=True)
def source(p):
 with p.open('rb') as f:print(p.name,hashlib.file_digest(f,'sha256').hexdigest())
 return p
def save(n,v):pd.DataFrame(v).to_csv(O/(n+'.tsv'),sep='\t',index=False,float_format='%.12g')
print(platform.python_version(),pd.__version__,np.__version__,scipy.__version__)
bulk=P.parent/'Bulk'
s=pd.read_csv(source(bulk/'signature_panel.csv'),keep_default_na=False)
genes={k:v.gene.tolist() for k,v in s.groupby(['signature','direction'])}
mk=json.loads(source(bulk/'wp3_compartment_markers.json').read_text())
ms=[mk[k] for k in ['CAFs','PVL','Endothelial']]
proxy=json.loads(source(P/'proxy_lists.json').read_text())
prol='MKI67 PCNA MCM2 CCNB1 CDK1 TOP2A BIRC5 AURKA CCNB2 UBE2C'.split()
arms=pd.read_table(source(P/'S16_arms.tsv'))
uni=set(pd.read_table(source(bulk/'output/common_genes.tsv')).gene)
assert len(uni)==13589
req=set(sum([genes[k,d] for k,d in arms.values],[])+sum(ms,[])+sum(proxy.values(),[])+prol)
def score(z,g):return z.loc[[v for v in g if v in z.index]].mean(axis=0)
def zscore(x,eps=None):
 sd=x.std(axis=1)
 return x.sub(x.mean(axis=1),axis=0).div(sd.replace(0,np.nan) if eps is None else sd+eps,axis=0)
def model(x,purity,pro,stroma,fibro):
 d=pd.DataFrame(dict(x=x,purity=purity,pro=pro,stromal=stroma,fibro=fibro))
 assert np.isfinite(d.values).all() and d.index.is_unique
 def r2(cols):
  m=np.column_stack([np.ones(len(d)),d[cols]])
  y=d.x.to_numpy()
  return 1-((y-m@np.linalg.lstsq(m,y,rcond=None)[0])**2).sum()/((y-y.mean())**2).sum()
 full=r2(['purity','pro'])
 return dict(cohort=co,n=len(d),full_R2=full,composition_delta_R2=full-r2(['pro']),proliferation_delta_R2=full-r2(['purity']),stromal_Pearson_r=d.x.corr(d.stromal),fibroblast_Pearson_r=d.x.corr(d.fibro))
rows=[];off=[];unique=[];controls=[];hyp=[]
for co,n in [('METABRIC',1980),('TCGA',1095)]:
 path=source(I/('wp9_expr_'+co+'.csv'))
 ids=pd.read_csv(path,nrows=0).columns[1:]
 assert ids.is_unique and len(ids)==n
 if co=='TCGA':
  assert (ids.str[13:15]=='01').all() and ids.str[:12].nunique()==n
  patients=ids.str[:12]
 else:
  pat=pd.read_table(source(I/'mb.txt'),comment='#').set_index('SAMPLE_ID',verify_integrity=True).loc[ids]
  assert pat.SAMPLE_TYPE.eq('Primary').all() and pat.PATIENT_ID.nunique()==n
  patients=pat.PATIENT_ID
 raw=pd.concat([f[f.index.isin(req)] for f in pd.read_csv(path,index_col=0,keep_default_na=False,na_values=[''],chunksize=1000)])
 assert raw.index.is_unique and raw.columns.equals(ids)
 z=zscore(raw)
 x=score(z,genes['TRADITIOM_dormancy','up']);pro=score(z,prol)
 pur=pd.read_csv(source(I/('purity_official_'+co+'.csv')),index_col=0)
 assert pur.index.is_unique and set(ids)==set(pur.index)
 pur=pur.loc[ids]
 off.append(model(x,-pur.ESTIMATEScore,pro,pur.StromalScore,pur.Fibroblasts))
 for dedup in [False,True]:
  vals={k:score(z,list(dict.fromkeys(gs)) if dedup else gs) for k,gs in proxy.items()}
  p=1-(vals['ESTIMATE_STROMAL']+vals['ESTIMATE_IMMUNE']).rank(pct=True)
  out=model(x,p,pro,vals['ESTIMATE_STROMAL'],vals['MCP_FIBROBLAST'])
  (unique if dedup else rows).append(out)
 controls.append(dict(cohort=co,profiles=n,primary=n,patients=patients.nunique(),duplicate_patients=0,official_scores=len(pur),TRADITIOM_up=len(z.index.intersection(genes['TRADITIOM_dormancy','up']))))
 print(controls[-1],rows[-1],off[-1])
 if co!='TCGA':continue
 raw.columns=patients
 h=pd.read_table(source(I/'hypoxia.tsv'),comment='#',index_col=0)
 assert h.index.is_unique and h.notna().all().all()
 ids=raw.columns.intersection(h.index)
 assert len(ids)==1079
 hz=zscore(raw.loc[raw.index.isin(uni),ids],1e-9)
 h=h.loc[ids];st=pd.concat([score(hz,m) for m in ms],axis=1).mean(1)
 def resid(v):
  x=rankdata(st);y=rankdata(v)
  return y-np.polyval(np.polyfit(x,y,1),x)
 for k,d in arms.values:
  g=genes[k,d];v=score(hz,g)
  assert np.isfinite(v).all()
  r=h.corrwith(v,method='spearman')
  part=np.corrcoef(resid(v),resid(h.BUFFA_HYPOXIA_SCORE))[0,1]
  hyp.append(dict(signature=k,direction=d,n=len(ids),n_genes=len(hz.index.intersection(g)),Buffa_rho=r.BUFFA_HYPOXIA_SCORE,Winter_rho=r.WINTER_HYPOXIA_SCORE,Ragnum_rho=r.RAGNUM_HYPOXIA_SCORE,Buffa_partial_rho=part))
print('S16',len(hyp),'arms on',len(ids),'participants')
save('S16',hyp);save('S28',rows);save('S28b',off);save('proxy_unique',unique);save('sample_audit',controls)
print('PASS')
