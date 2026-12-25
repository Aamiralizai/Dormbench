"""Check workbook and independently re-run processed upper-tail analysis."""
from pathlib import Path
import pandas as pd,numpy as np,sys,subprocess,tempfile
from scipy.stats import false_discovery_control as bh
P=Path(__file__).resolve().parent;O=P/'output'
def read(k):return pd.read_table(O/(k+'.tsv'))
book=pd.ExcelFile(sys.argv[1])
def sh(k):return book.parse(k,header=2)
with tempfile.TemporaryDirectory() as tmp:
 subprocess.run([sys.executable,'-B',str(P/'tails.py'),tmp],check=True)
 for f in Path(tmp).glob('*.tsv'):
  src=read(f.stem)
  pd.testing.assert_frame_equal(src,pd.read_table(f),rtol=1e-10,atol=1e-12)
  if f.stem.startswith('S'):
   pd.testing.assert_frame_equal(src,sh(f.stem),check_dtype=False,rtol=1e-10,atol=1e-12)
   print('Matched',f.stem,len(src))
q=sh('S3')
np.testing.assert_allclose(q.auroc_q_bh,q.groupby('direction').auroc_p_emp.transform(lambda p:bh(p)))
np.testing.assert_allclose(q.q_all_30,bh(q.auroc_p_emp))
assert ((q.q_all_30<.05)==(q.auroc_q_bh<.05)).all()
assert sum((q.direction=='up')&(abs(q.auroc_z)>2)&(q.q_all_30<.05))==11
assert (q.analysis_note.str.contains('BH by direction')).all()
a=sh('S30')
assert a.groupby('threshold').pool_n.sum().eq(9133).all()
assert a.tail_n.eq((a.threshold*a.pool_n).round().clip(lower=5)).all()
assert a[a.threshold==.01].tail_n.eq(5).sum()==4
b=sh('S31b');u=sh('S31');assert len(b)==504 and len(u)==56
np.testing.assert_allclose(b.groupby(['threshold','pathway']).auroc.median(),u.median_auroc)
np.testing.assert_allclose(u.groupby('threshold').wilcoxon_p.transform(lambda p:bh(p)),u.q)
c=sh('S31c')
assert len(c)==54 and c.n_donors.eq(9).all() and c.notna().all().all()
assert not ((c.pathway=='pre-adapted dormancy')&(c.defining_signature=='PreAdapted|up')).any()
assert not ((c.pathway=='culture drift (control)')&(c.defining_signature=='Culture_drift|up')).any()
d=sh('S31d');assert d.n_donors.eq(9).all() and len(d)==3
np.testing.assert_allclose(sorted(d.median_jaccard),[.02857142857143,.07407407407407,.2867132867133])
e=sh('S31e');assert len(e)==27
assert e.groupby('method').difference.apply(lambda v:sum(v>0)).to_dict()=={'AUCell':1,'rank_full':1,'rank_disjoint':2}
for z in e[e.method=='AUCell'].itertuples():
 v=c[c.pathway==z.pathway].set_index('defining_signature').median_auroc
 trad=v.pop('TRADITIOM_dormancy|up')
 assert len(v)==z.n_controls and v.idxmax()==z.largest_control and np.isclose(trad-v.max(),z.difference)
 assert np.isclose(trad-v.drop('Latency|up').max(),z.difference_without_Latency)
g=sh('S1').query("direction=='up'").groupby('signature').gene.apply(set)
assert len(g['TRADITIOM_dormancy']&g['Latency'])==810
s=read('compartments')
assert s.groupby(['method','signature']).cells.sum().eq(100064).all() and len(s)==198
print('Verified both S3 adjustment families, thresholds, eligible controls, gene overlap and compartment counts.')
print('PASS')
