from aggregate import *
with h5py.File(sys.argv[1],'r') as f:
 y=lambda k:col(f,'obs/'+k)
 meta=pd.DataFrame(dict(source=y('batch'),specimen=y('donor_id'),label=y('cell_type'),site=y('tissue'),receptor=y('disease')))
 meta['donor']=meta.specimen.str.replace(r'^(pal_Patient 0029)-[79]C$',r'\1',regex=True).str.replace(r'^BC17086-\d+_Tumor$','BC17086_Tumor',regex=True)
 meta['reason']='mapped'
 def bucket(k):
  if k=='malignant cell':return 'Tumor'
  if 'endothelial cell' in k:return 'Endo'
  if k in ['fibroblast','myofibroblast cell']:return 'CAF'
  if k in ['pericyte','vascular associated smooth muscle cell','cycling stromal cell']:return 'omit'
  assert any(j in k for j in ['T cell','B cell','plasma cell','T follicular','killer cell','mast cell','macrophage','dendritic cell'])
  return 'Immune'
 meta['group']=meta.label.map(bucket)
 meta.loc[meta.group=='omit','reason']='other'
 mask=meta.source.eq('wu_natgen_2021');assert mask.sum()==99876
 meta.loc[mask,['group','reason']]=['omit','training_source']
 assert not meta[~mask].donor.str.contains('CID').any()
 assert meta[~mask].donor.nunique()==108
 run(f,meta,'Global')
