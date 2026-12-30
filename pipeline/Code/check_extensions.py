"""Verify processed summaries S39 through S42c and trace registry entries.
Run python Code/check_extensions.py path/to/workbook.xlsx [output_directory]
Does not regenerate differential expression, null distributions, images or cell scores.
"""
from pathlib import Path
import sys,itertools
import numpy as np,pandas as pd
root=Path(__file__).resolve().parents[1]
out=Path(sys.argv[2] if len(sys.argv)>2 else 'checks')
out.mkdir(exist_ok=True,parents=True)
z=pd.ExcelFile(sys.argv[1])
def read(n):return pd.read_excel(z,'S'+str(n),skiprows=2)
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-9,equal_nan=True)
def check(n,suff,key,val,cols,stats):
 a=read(n).set_index(key).sort_index()
 if n==41:a=a[a.n_pairs>0]  # no eligible pericyte pairs in the lung series
 h=read(str(n)+suff).groupby(key)[val].agg(**stats).sort_index()
 assert h.index.equals(a.index),(n,h.index.difference(a.index))
 for c in cols:eq(a[c],h[c])
 h.to_csv(out/f'S{n}_recomputed.tsv',sep='\t')
 print('S'+str(n),len(a),'groups checked')
def positive(x):return (x>0).sum()
def negative(x):return (x<0).sum()
def signflip(x):
 a=x.to_numpy()
 sums=np.array([np.dot(s,a) for s in itertools.product((-1,1),repeat=len(a))])
 return (abs(sums)>=abs(a.sum())-1e-10).mean()
for n,key,val,stat in [
 (39,['source_strain','breast_cohort','feature_universe','arm_selection'],'growing_minus_arrested',dict(donors='size',donors_with_negative_change=negative,median_paired_change_in_r='median')),
 (40,['atlas','compartment','method','arm'],'difference',dict(n_donors='size',n_negative=negative,n_positive=positive,median='median')),
 (41,['cohort','method','component','comparator'],'delta',dict(n_pairs='size',n_epi_higher=positive,n_epi_lower=negative,mean_delta='mean',median_delta='median')),
 (42,['cohort','arm'],'delta',dict(patients='size',n_stroma_higher=positive,mean_delta='mean',median_delta='median',exact_p=signflip))]:
 check(n,'b' if n in [39,40] else 'c',key,val,list(stat),stat)
p=read('39b');eq(p.growing_minus_arrested,p.r_growing_reference-p.r_arrested_reference)
p=read('39e');eq(p.difference_disjoint_minus_full,p.r_signed_disjoint-p.r_signed_full)
d=read('39d');assert ((d.source_bar_height_px/d.px_per_percentage_point-d.s_phase_percent).abs()<=d.edge_reading_uncertainty_pp).all()
p=read('40b');eq(p.difference,p.cancer_mean-p.stroma_mean)
p=read('41c');eq(p.delta,p.mean_epi-p.mean_stroma)
p=read(41);p=p[(p.method=='AUCell')&(p.comparator=='endothelial')];q=read('41b').merge(p,on=['cohort','component'])
assert len(q)==6
eq(q.observed,q.mean_delta)
p=read('42c');eq(p.delta,p.stromal_score-p.epithelial_score)
d=pd.read_table(next((root/'Tables').glob('S79_*')))
assert len(p)==len(d)
eq(p.delta,d.delta)
reg=pd.read_table(root/'Tables/Index.tsv')
assert list(reg.Table)==['S'+str(i) for i in range(47,105)]
for _,r in reg.iterrows():assert len(pd.read_table(root/'Tables'/r.Filename))==int(r.Rows),r.Filename
print('Checked all digital table row counts and S79 paired deltas.')
