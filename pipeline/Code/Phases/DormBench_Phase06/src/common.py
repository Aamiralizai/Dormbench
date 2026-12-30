from pathlib import Path
import pandas as pd,numpy as np, gzip, re
from scipy.stats import rankdata
R=Path(__file__).resolve().parents[1];I=R/'inputs';O=R/'results';O.mkdir(exist_ok=True)
def read(f,**kw):return pd.read_csv(I/f,sep='\t',**kw)
def save(v,name):
    pd.DataFrame(v).to_csv(O/(name+'.tsv'),sep='\t',index=False,float_format='%.10g')
h=read('hgnc_complete_set.txt',dtype=str,keep_default_na=False).query("status=='Approved'")
valid=set(h.symbol)
a={}
for g,old,alias in zip(h.symbol,h.prev_symbol,h.alias_symbol):
 for k in (old+'|'+alias).split('|'):
  if k and k not in valid:a.setdefault(k,set()).add(g)
alias={k:next(iter(v)) for k,v in a.items() if len(v)==1}
def canonical(x):return alias.get(x,x)
mp=h[h.entrez_id!=''];ent=mp[~mp.entrez_id.duplicated(False)].set_index('entrez_id').symbol
def clean(x,idx):
 x=x.copy();x.index=pd.Index(idx);x=x.loc[x.index.isin(valid)&~x.index.duplicated(False)]
 assert x.min().min()>=0 and not x.isna().any().any()
 return x.loc[x.max(axis=1)>0]
def ncbi(name):
 t=read(name,dtype={'GeneID':str});return clean(t.drop(columns='GeneID'),t.GeneID.map(ent))
def atlas():
 x=read('wu_counts.tsv.gz',index_col=0);m=read('wu_groups.tsv',index_col=0)
 assert (x.sum()==m.umi).all() and m.cells.sum()==100064
 return clean(x,x.index.map(canonical)),m
def groups(m,n=30):
 z=m.pivot(index='donor',columns='type',values='cells')[['Tumor','CAF','Endo','Immune']].fillna(0)
 return list(z.index[z.min(axis=1)>=n])
def anchors(label):
 if label=='MCF7':
  t=ncbi('GSE164428_ncbi.tsv.gz')
  ids=['GSM'+str(i) for i in [5009526,5009527,5009528,5009523,5009524,5009525]]
  return t[ids]
 d=read('GSE182606_Raw_FeatureCounts.counts.txt.gz')
 return clean(d[[j+str(i) for j in ['Matrigel','Stiff'] for i in range(1,4)]],d.Geneid.map(canonical))
s=read('signatures_v1_frozen.tsv')
arms={(k,j):set(z.gene) for (k,j),z in s.groupby(['signature','direction'])}
up,down=[arms['TRADITIOM_dormancy',j] for j in ['up','down']]
G=arms['G2M_hallmark_control','up'];E=arms['E2F_control','up'];pro=G|E|arms['G2M_control','up']
hall={l.split('\t')[0]:set(canonical(g) for g in l.split('\t')[2:] if g) for l in (I/'hallmark.gmt').read_text().splitlines()}
er=hall['Estrogen Response Early']|hall['Estrogen Response Late']
markers=set('COL1A1 COL1A2 COL3A1 FAP DCN LUM COL6A1 COL6A2 PDGFRA PDGFRB ACTA2 TAGLN SPARC VIM PECAM1 VWF EMCN KDR CDH5 ENG RAMP2 PLVAP ESAM CLDN5 ACKR1 PTPRC CD3D CD3E CD8A NKG7 CD79A MS4A1 CD14 CD68 LST1 TYROBP HLA-DRA S100A8 S100A9 C1QA C1QB FCER1G'.split())
def pruned(ex):return (up-ex,down-ex)
sets={'TRADITIOM':(up,down),'Up':(up,set()),'InvDown':(set(),down),'InvG2M':(set(),G),'InvE2F':(set(),E),'NoCycle':pruned(pro),'NoER':pruned(er),'Neither':pruned(er|pro),'NoMarkers':pruned(markers),'ERindependent':(er-up-down-pro,set()),'EMTindependent':(hall['Epithelial Mesenchymal Transition']-up-down-pro,set()),'Markers':(markers,set())}
for key in ['PreAdapted','Latency','Awakening']:
 z=tuple(arms[key,i] for i in ['up','down']);sets['InvAwakening' if key=='Awakening' else key]=z[::-1] if key=='Awakening' else z
def unit(a):
 a=np.asarray(a,dtype=float);return a/a.sum(axis=-1,keepdims=True)
def weights(index,context,which=None):
 names=[];A=[];cv=[]
 for k,(p,n) in sets.items():
  if which and k not in which:continue
  v=np.zeros(len(index));ok=True
  for arm,genes,direction in [('plus',p,1),('minus',n,-1)]:
   if not genes:continue
   use=index.isin(genes);count=int(use.sum());passed=count>=max(20,.6*len(genes))
   cv.append([context,k,arm,len(genes),count,passed]);ok &= passed
   if count:v[use]+=direction/count
  if ok:names.append(k);A.append(v)
 return names,np.array(A).T,cv
def score(x,w,method='Rank'):
 if method=='LogCPM':v=np.log2(1+1e6*x)
 else:
  v=rankdata(x,axis=-1,method='average')/x.shape[-1]
  if method=='Recovery5':v=np.maximum(0,(v-.95)/.05)
  if method=='Top10':v=(v>.90).astype(float)
 return v@w
def summary(x):
 x=np.asarray(x);rng=np.random.default_rng(510);z=np.median(x[rng.integers(len(x),size=(5000,len(x)))],axis=1)
 return dict(n=len(x),positive=int((x>0).sum()),median=np.median(x),lo=np.quantile(z,.025),hi=np.quantile(z,.975),minimum=x.min(),maximum=x.max())
bg={'Equal':np.array([1,1,1])/3,'CAF':np.array([1,0,0]),'Endo':np.array([0,1,0]),'Immune':np.array([0,0,1])}
F=[0,.01,.05,.10,.25,.50,1.]
B=[0,.2,.5,.8]
def profiles(x,d):return unit(x[[d+'_'+j for j in ['Tumor','CAF','Endo','Immune']]].values.T)
def cvsave(rows,key):save(pd.DataFrame(rows,columns=['model','score','arm','defined','observed','eligible']),key)
