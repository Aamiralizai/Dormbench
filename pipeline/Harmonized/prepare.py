"""Prepare the frozen Wu CELLxGENE reference. Usage: prepare.py VERSION.h5ad CACHE"""
from pathlib import Path
import hashlib,sys,h5py
import numpy as np,pandas as pd
from scipy import sparse
P=Path(__file__).resolve().parent
I,O=map(Path,sys.argv[1:3]);O.mkdir(parents=True,exist_ok=True)
with I.open('rb') as fp:print(I.name,hashlib.file_digest(fp,'sha256').hexdigest(),flush=True)
f=h5py.File(I)
def cat(k):
 q=f[k];c=q['codes'][:];assert c.min()>=0
 return q['categories'].asstr()[:][c]
names=pd.Series(cat('raw/var/feature_name'))
seen=set(names);idx=names[names.duplicated()].index
for i in idx:
 base=names[i];k=1
 while base+'-'+str(k) in seen:k+=1
 names[i]=base+'-'+str(k);seen.add(names[i])
print(len(idx),'duplicate names suffixed')
ct=cat('obs/celltype_major');minor=cat('obs/celltype_minor');donor=cat('obs/donor_id')
nc=~pd.Series(minor).str.contains('cycling',case=False,na=False).values
c=pd.read_csv(P.parent/'Figures/Replot/cells.csv.gz',float_precision='round_trip')
assert (ct==c.ct.values).all()
keep=c.keep.values
assert not any(keep&~nc) and sum(keep)==74259 and sum(nc)==92664
print('checked archived filter',sum(keep),sum(nc))
pick=keep&np.isin(ct,['Cancer Epithelial','Endothelial'])
assert pick.sum()==21571
r=f['raw/X'];n,m=r.attrs['shape'];ptr=r['indptr'][:]
assert (n,m)==(100064,28468)
ss=pd.DataFrame(0.,index=names,columns=sorted(set(ct)))
counts=np.zeros(m,dtype=int);parts=[]
for lo in range(0,n,4096):
 hi=min(n,lo+4096);u,v=ptr[lo],ptr[hi]
 mat=sparse.csr_matrix((r['data'][u:v].astype('float32'),r['indices'][u:v],ptr[lo:hi+1]-u),shape=(hi-lo,m))
 mat.eliminate_zeros()
 counts+=np.bincount(mat.indices,minlength=m)
 total=np.asarray(mat.sum(axis=1)).ravel()
 assert min(total)>0
 mat.data/=np.repeat(total/10000,np.diff(mat.indptr))
 np.log1p(mat.data,out=mat.data)
 for k in ss:
  use=(ct[lo:hi]==k)&nc[lo:hi]
  if use.any():ss[k]+=np.asarray(mat[use].sum(axis=0,dtype='float64')).ravel()
 parts.append(mat[pick[lo:hi]])
f.close()
for k in ss:ss[k]/=np.sum((ct==k)&nc)
ok=counts>.01*n
g=ss.loc[ok].copy()
g.index.name='gene'
print('Detected',len(g),'after >1% full-atlas filter')
g.to_csv(O/'means.tsv',sep='\t',float_format='%.12g',lineterminator='\n')
# Construct column selection explicitly. Verify every selected row against its
# original normalized sparse coordinates before exporting.
mat=sparse.vstack(parts,format='csr')
assert mat.has_canonical_format
which=ok[mat.indices]
remap=np.cumsum(ok,dtype=np.int32)-1
ip=np.zeros(mat.shape[0]+1,dtype=np.int32)
ip[1:]=np.cumsum(np.add.reduceat(which,mat.indptr[:-1],dtype=np.int32))
a=sparse.csr_matrix((mat.data[which],remap[mat.indices[which]],ip),shape=(mat.shape[0],int(ok.sum())))
assert a.has_canonical_format and a.nnz==int(which.sum())
orig=np.flatnonzero(ok)
for i in range(a.shape[0]):
 sl=slice(mat.indptr[i],mat.indptr[i+1]);out=slice(ip[i],ip[i+1])
 assert np.array_equal(orig[a.indices[out]],mat.indices[sl][which[sl]])
 assert np.array_equal(a.data[out],mat.data[sl][which[sl]])
print('Verified all selected indices and values in',a.shape[0],'rows')
for arr in [a.indptr,a.indices,a.data]:print(hashlib.sha256(arr).hexdigest())
sparse.save_npz(O/'expr.npz',a)
pd.DataFrame(dict(donor=donor[pick],cancer=(ct[pick]=='Cancer Epithelial').astype(int))).to_csv(O/'labels.tsv',sep='\t',index=False,lineterminator='\n')
print(a.shape,a.nnz,'PASS')
