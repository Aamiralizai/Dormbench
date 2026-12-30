"""Optional regeneration from extracted Wu et al. 2021 archive. Argument is the folder containing metadata.csv."""
import sys
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];D=Path(sys.argv[1]);I=R/'inputs'
m=pd.read_csv(D/'metadata.csv',index_col=0)
b=(D/'count_matrix_barcodes.tsv').read_text().splitlines()
g=(D/'count_matrix_genes.tsv').read_text().splitlines()
assert len(b)==len(m)==len(set(b)) and set(b)==set(m.index)
m=m.loc[b];assert (m.index.str.split('_').str[0]==m['orig.ident']).all()
key={'Cancer Epithelial':'Tumor','CAFs':'CAF','Endothelial':'Endo','T-cells':'Immune','B-cells':'Immune','Myeloid':'Immune','Plasmablasts':'Immune','PVL':'PVL','Normal Epithelial':'Normal'}
m['group']=m.celltype_major.map(key);assert m.group.notna().all()
idx=m['orig.ident']+'_'+m.group
codes,names=pd.factorize(idx,sort=True)
tot=np.zeros(len(m),dtype='int64')
y=np.zeros((len(g),len(names)),dtype='int64')
with (D/'count_matrix_sparse.mtx').open('rb') as f:
 assert f.readline().startswith(b'%%MatrixMarket matrix coordinate integer')
 nr,nc,nnz=map(int,f.readline().split());assert (nr,nc)==(len(g),len(b))
 n=0
 while True:
  block=f.read(16000000)
  if not block:break
  arr=np.fromstring((block+f.readline()).decode('ascii'),dtype=np.int32,sep=' ').reshape(-1,3)
  i,j,x=arr.T;n+=len(x)
  assert min(x.min(),i.min(),j.min())>0
  np.add.at(y,(i-1,codes[j-1]),x)
  np.add.at(tot,j-1,x)
assert n==nnz and sum(tot)==y.sum()
print(len(b),len(g),nnz,y.sum(),(tot==m.nCount_RNA).sum(),np.corrcoef(tot,m.nCount_RNA)[0,1],flush=True)
assert np.corrcoef(tot,m.nCount_RNA)[0,1]>.99
m['counts']=tot;m['id']=idx
t=m.groupby('id').agg(donor=('orig.ident','first'),type=('group','first'),cells=('group','size'),umi=('counts','sum'),subtype=('subtype','first'))
assert np.array_equal(t.umi,y.sum(axis=0))
t.to_csv(I/'wu_groups.tsv',sep='\t')
pd.DataFrame(y,index=g,columns=names).to_csv(I/'wu_counts.tsv.gz',sep='\t',index_label='gene',compression=dict(method='gzip',mtime=0))
pd.crosstab(m['orig.ident'],m.celltype_major).to_csv(I/'wu_composition.tsv',sep='\t')
print(t.pivot(index='donor',columns='type',values='cells').fillna(0).astype(int))
