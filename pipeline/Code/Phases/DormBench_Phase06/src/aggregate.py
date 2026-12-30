"""Optional. Recompute compact count profiles from a CELLxGENE H5AD and a sample mapping."""
from common import *
from scipy.sparse import csr_matrix
import sys,h5py
def col(f,k):
 a=f[k]
 if isinstance(a,h5py.Group):
  v=a['categories'];s=v.asstr()[:] if v.dtype.kind in 'OS' else v[:]
  return pd.Series(pd.Categorical.from_codes(a['codes'][:],s)).astype(str)
 return pd.Series(a.asstr()[:] if a.dtype.kind in 'OS' else a[:]).astype(str)
def run(f,meta,name):
 a=f['raw/X'];var=f['raw/var'];gid=col(var,var.attrs['_index'])
 mp=h[h.ensembl_gene_id!=''];mp=mp[~mp.ensembl_gene_id.duplicated(False)].set_index('ensembl_gene_id').symbol
 g=gid.map(mp).fillna(col(var,'feature_name').map(canonical))
 validix=g.isin(valid)&~g.duplicated(False)
 n,r=a.attrs['shape'];assert a.attrs['encoding-type']=='csr_matrix' and len(meta)==n and len(g)==r
 q=meta[meta.group!='omit'].copy();q['id']=q.specimen+'__'+q.group
 tab=meta.groupby(['source','reason','group','label'],dropna=False).size().reset_index(name='cells')
 tab.to_csv(I/(name+'_labels.tsv'),index=False,sep='\t')
 groups0=q.groupby('id').agg(cells=('id','size'),specimen=('specimen','first'),source=('source','first'),donor=('donor','first'),site=('site','first'),group=('group','first'),receptor=('receptor','first'))
 assert q.groupby('specimen').donor.nunique().max()==1
 codes=groups0.index.get_indexer(q.id)
 z=csr_matrix((np.ones(len(q),dtype='int64'),(codes,q.index)),shape=(len(groups0),n))
 data=np.zeros((r,len(groups0)),dtype='int64');ip=a['indptr'][:];ntot=0
 for j in range(0,n,5000):
  e=min(n,j+5000);u=slice(ip[j],ip[e]);v=a['data'][u]
  assert np.isfinite(v).all() and v.min()>=0 and (v.astype('int64')==v).all()
  mat=csr_matrix((v.astype('int64'),a['indices'][u],ip[j:e+1]-ip[j]),shape=(e-j,r))
  sums=(z[:,j:e]@mat).tocoo()
  np.add.at(data,(sums.col,sums.row),sums.data)
  ntot+=mat.sum(axis=1).A1[meta.group.iloc[j:e].values!='omit'].sum()
 assert data.sum()==ntot
 groups0['full_umi']=data.sum(axis=0)
 data=pd.DataFrame(data[validix],index=g[validix],columns=groups0.index)
 groups0['mapped_umi']=data.sum(axis=0)
 groups0.to_csv(I/(name+'_groups.tsv'),sep='\t')
 data.to_csv(I/(name+'_counts.tsv.gz'),sep='\t',index_label='gene',compression=dict(method='gzip',mtime=0))
 print(name,n,r,len(q),len(data),ntot)
 print(groups0.pivot_table(index=['source','specimen'],columns='group',values='cells').fillna(0).min(axis=1).ge(30).groupby(level=0).agg(['size','sum']))
def ht(f):
 y=lambda k:col(f,'obs/'+k)
 meta=pd.DataFrame(dict(specimen=y('sampleid'),donor=y('donor_id'),source='HTAPP',site=y('tissue'),label=y('cell_type'),receptor=y('ER_biopsy'),reason='mapped'))
 mapping={'malignant cell':'Tumor','fibroblast':'CAF','endothelial cell':'Endo',**dict.fromkeys(['B cell','T cell','macrophage','mast cell','mature NK T cell','monocyte','neutrophil','plasma cell'],'Immune')}
 meta['group']=meta.label.map(mapping).fillna('omit')
 meta.loc[meta.group=='omit','reason']='other'
 return meta
if __name__=='__main__':
 with h5py.File(sys.argv[1],'r') as f:run(f,ht(f),'HTAPP')
