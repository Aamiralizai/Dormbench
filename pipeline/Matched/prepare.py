"""Subset the public Wu matrix to the study panel and the four compartments."""
from pathlib import Path
import sys,hashlib,platform
import numpy as np,pandas as pd
from scipy import sparse
P=Path(__file__).resolve().parent
I,O=map(Path,sys.argv[1:3]);O.mkdir(exist_ok=True,parents=True)
def file(p):
 with p.open('rb') as f:print(p.name,hashlib.file_digest(f,'sha256').hexdigest(),flush=True)
 return p
def source(p):return file(I/p)
m=pd.read_csv(source('metadata.csv'),index_col=0)
genes=pd.Index(pd.read_table(source('count_matrix_genes.tsv'),header=None,keep_default_na=False)[0])
bc=pd.read_table(source('count_matrix_barcodes.tsv'),header=None)[0]
assert len(m)==100064 and m.index.equals(pd.Index(bc)) and m.index.is_unique and genes.is_unique
p=pd.read_csv(file(P.parent/'Bulk/signature_panel.csv'),keep_default_na=False)
p=p[p.signature=='TRADITIOM_dormancy'].copy()
t=pd.read_csv(file(P/'input/traditiom_expression.csv'),index_col=0,keep_default_na=False)
p=p.set_index('gene_original').loc[t.index]
assert len(p)==1550 and p.gene.is_unique and (t.direction==p.direction).all()
p['wu']=[g if g in genes else alt if alt in genes else '' for g,alt in zip(p.gene,p.gene_legacy)]
p.rename_axis('gene_original').reset_index().to_csv(O/'mapping.tsv',index=False,sep='\t')
v=p[p.wu!=''];assert v.wu.is_unique
ok=(~m.celltype_minor.str.contains('cycling',case=False,na=False))&m.celltype_major.isin(['Cancer Epithelial','CAFs','PVL','Endothelial'])
cells=m.loc[ok,['orig.ident','celltype_major','nCount_RNA']].rename(columns={'orig.ident':'donor','celltype_major':'type','nCount_RNA':'depth'})
cells.to_csv(O/'cells.tsv',sep='\t',index=False)
cc=np.full(len(m),-1);cc[ok]=np.arange(len(cells))
gg=np.full(len(genes),-1);gg[genes.get_indexer(v.wu)]=np.arange(len(v))
mat=np.zeros((len(cells),len(v)),dtype=np.uint16);depth=np.zeros(len(m),dtype=float)
tot=0
for f in pd.read_csv(source('count_matrix_sparse.mtx'),sep=' ',skiprows=2,header=None,dtype='int32',chunksize=2000000):
 i,j,x=f.values.T;tot+=len(i);r=cc[j-1];c=gg[i-1];use=(r>=0)&(c>=0)
 assert x.min()>=0 and x.max()<65536
 mat[r[use],c[use]]=x[use]
 depth+=np.bincount(j-1,weights=x,minlength=len(m))
assert tot==177994136
np.testing.assert_array_equal(depth,m.nCount_RNA)
sparse.save_npz(O/'counts.npz',sparse.csr_matrix(mat))
print('Full counts checked. Noncycling subset, mapped features',mat.shape)
print(pd.crosstab(cells.donor,cells.type))
