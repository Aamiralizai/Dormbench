"""Rebuild minimal cell-score inputs from the Wu GEO count matrix and archived WP2b scores."""
from pathlib import Path
import sys,hashlib,platform
import pandas as pd,numpy as np
P=Path(__file__).resolve().parent
I,S,O=map(Path,sys.argv[1:4]);O.mkdir(exist_ok=True,parents=True)
def hashed(p):
 with p.open('rb') as f:print(p.name,hashlib.file_digest(f,'sha256').hexdigest(),flush=True)
 return p
print(platform.python_version(),np.__version__,pd.__version__)
pan=pd.read_table(hashed(P/'pathways.tsv'))
arms=['TRADITIOM_dormancy','Latency','PreAdapted','Culture_drift']
cols=list(dict.fromkeys(['AUCell|'+k+'|up' for k in arms]+pan.score.tolist()))
m=pd.read_csv(hashed(I/'metadata.csv'),index_col=0).rename(columns={'orig.ident':'donor_id','percent.mito':'percent_mito'})
bc=pd.read_table(hashed(I/'count_matrix_barcodes.tsv'),header=None)[0]
genes=pd.Index(pd.read_table(hashed(I/'count_matrix_genes.tsv'),header=None,keep_default_na=False)[0])
assert len(m)==100064 and m.index.equals(pd.Index(bc)) and m.index.is_unique and genes.is_unique
s=pd.read_csv(hashed(S),usecols=list(m.columns)+cols,float_precision='round_trip')
for k in m.columns:
 if k=='percent_mito':np.testing.assert_allclose(m[k],s[k],atol=1e-7,rtol=2e-7)
 else:np.testing.assert_array_equal(m[k].fillna('-').values,s[k].fillna('-').values)
eligible=m.subtype.str.strip().eq('ER+')&~m.celltype_minor.isin(['Cancer Cycling','Cycling T-cells','Cycling'])
g=s['AUCell|G2M_control|up'].values
cut=np.quantile(g[eligible],.75)
pick=np.where(eligible & m.celltype_major.eq('Cancer Epithelial') & (g<=cut))[0]
assert len(pick)==9133
print('Matched on eight fields. ER noncycling reference, cutoff, tumor cells',eligible.sum(),cut,len(pick))
ix=np.full(len(m),-1,dtype=int);ix[pick]=np.arange(len(pick))
# Stream the sparse file in chunks and retain only the 9133 eligible cells.
mat=np.zeros((len(pick),len(genes)),dtype=np.uint16)
count=0
for f in pd.read_csv(hashed(I/'count_matrix_sparse.mtx'),sep=' ',skiprows=2,header=None,dtype='int32',chunksize=2000000):
 a,b,c=f.values.T;count+=len(c);r=ix[b-1];ok=r>=0
 assert c.min()>=0 and c.max()<65536
 mat[r[ok],a[ok]-1]=c[ok]
assert count==177994136
lib=mat.sum(1)
np.testing.assert_array_equal(lib,m.nCount_RNA.values[pick])
np.testing.assert_array_equal((mat>0).sum(1),m.nFeature_RNA.values[pick])
q=s.iloc[pick][['donor_id']+cols].copy().reset_index(drop=True)
assert q.donor_id.nunique()==9 and q.notna().all().all()
markers=dict(endothelial='VWF EMCN PLVAP ACKR1 KDR PECAM1',fibroblast='COL1A1 COL1A2 COL3A1 DCN COL6A1 COL6A2',perivascular='CAV1 CAV2 RGS5 CSPG4 MCAM')
for nm,labels in markers.items():
 idx=genes.get_indexer(labels.split());assert min(idx)>=0
 q[nm]=np.log1p(mat[:,idx]*10000./lib[:,None]).mean(1)
panel=pd.read_csv(hashed(P.parent/'Bulk/signature_panel.csv'),keep_default_na=False)
sets={}
for name in arms:
 p=panel[(panel.signature==name)&(panel.direction=='up')]
 gs=set(v.gene if v.gene in genes else v.gene_legacy for v in p.itertuples())
 sets[name]=set(genes.intersection(gs))
for k in arms[1:]:sets[k+'_disjoint']=sets[k]-sets[arms[0]]
print('Mapped up genes', {k:len(v) for k,v in sets.items()})
# Independent rank sensitivity. Mean fractional contribution to recovery at ranks 1..K.
# Average the recovery weights across every UMI tie, including ties crossing the cutoff.
K=round(.05*len(genes));print('GEO features, rank cutoff',len(genes),K)
weights=np.stack([genes.isin(sorted(v))/len(v) for v in sets.values()]).T
scores=[]
for lo in range(0,len(q),128):
 rows=[]
 for a in mat[lo:lo+128]:
  freq=np.bincount(a);n=freq[::-1].cumsum()[::-1]
  L=np.maximum(K-n+freq,0);R=np.maximum(K-n,0)
  w=(L*(L+1)-R*(R+1))/(2*K*np.maximum(1,freq))
  rows.append(w[a])
 scores.append(np.stack(rows)@weights)
for k,v in zip(sets,np.vstack(scores).T):q['rank_'+k]=v
q.to_csv(O/'scores.tsv.gz',sep='\t',index=False,compression={'method':'gzip','mtime':0})
print('PASS')
