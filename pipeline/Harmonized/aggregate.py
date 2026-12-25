"""Optional regeneration from the full WP2b per-cell AUCell export."""
from common import *
import hashlib
src=Path(sys.argv[1])
with src.open('rb') as fp:print('Per-cell export SHA256',hashlib.file_digest(fp,'sha256').hexdigest())
arms=['E2F_control','EMT_hallmark','G2M_control','Hypoxia_hallmark','PreAdapted','TGFbeta_hallmark','TRADITIOM_dormancy']
ids=['donor_id','celltype_major','subtype']
cols=['AUCell|'+s+'|up' for s in arms]
m=pd.read_csv(src,usecols=ids+cols)
assert len(m)==100064 and m.donor_id.nunique()==26
b=m[m.celltype_major.isin(['Cancer Epithelial','Endothelial','CAFs','PVL'])]
group=b.groupby(ids);n=group.size()
rows=[]
for col in cols:
 h=group[col].mean().rename('mean_score').to_frame();h['n_cells']=n;h['signature']=col[7:]
 rows.append(h[h.n_cells>=10].reset_index())
d=pd.concat(rows,ignore_index=True)
ref=pd.read_table(P/'input/donors.tsv')
pd.testing.assert_frame_equal(d,ref,check_dtype=False,rtol=1e-10,atol=1e-12)
writer(Path(sys.argv[2]),'donors_from_cells',d)
print('PASS. Donor and compartment means agree with archived values.')
