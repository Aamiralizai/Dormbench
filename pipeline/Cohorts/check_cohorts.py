"""Verify three rescored sheets, selection audit, common genes and donor sensitivities."""
import sys,subprocess,tempfile
from pathlib import Path
import pandas as pd,numpy as np
P=Path(__file__).resolve().parent;O=P/'output'
def t(n):return pd.read_table(O/(n+'.tsv'))
s=pd.ExcelFile(sys.argv[1])
q=t('sample_audit')
assert q.cohort.tolist()==['METABRIC','TCGA']
for n in ['profiles','primary','patients','official_scores']:assert q[n].tolist()==[1980,1095]
assert q.duplicate_patients.sum()==0 and q.TRADITIOM_up.tolist()==[737,781]
assert pd.read_table(P.parent/'Bulk/output/common_genes.tsv').gene.nunique()==13589
for k in ['S16','S28','S28b']:
 a=t(k);b=s.parse(k,header=2)
 if k=='S16':
  assert len(a)==16 and a.n.eq(1079).all() and a.iloc[:,4:].abs().le(1).all().all()
  pd.testing.assert_frame_equal(a.iloc[:,:2],pd.read_table(P/'S16_arms.tsv'))
 else:
  assert a.n.tolist()==[1980,1095] and a.cohort.equals(q.cohort)
  a.columns=list(a.columns[:-2])+(['proxy_stromal_r','proxy_fibroblast_r'] if k=='S28' else ['ESTIMATE_StromalScore_r','MCP_Fibroblasts_r'])
  for j in ['composition_delta_R2','proliferation_delta_R2']:assert a[j].between(0,a.full_R2).all()
 pd.testing.assert_frame_equal(a,b,check_dtype=False,rtol=1e-10,atol=1e-12)
 print('Matched',k,len(a))
with tempfile.TemporaryDirectory() as f:
 subprocess.run([sys.executable,'-B',str(P/'mixture.py'),f],check=True,stdout=subprocess.PIPE)
 for n in ['splits','sources']:pd.testing.assert_frame_equal(t(n),pd.read_table(Path(f)/(n+'.tsv')))
v=t('splits').groupby(['atlas','model','method']).passes.sum().unstack()
assert v.adjusted.tolist()==[0,0,3,0] and v.known.eq(9).all()
a=t('sources').query("method=='adjusted' and model=='Matrix'")
assert a.n.sum()==75 and a.zero_calls.sum()==23 and a.donors_with_call.sum()==3 and a.omit_full.max()<.80
print('PASS')
