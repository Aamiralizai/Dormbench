"""Run from Bulk with the workbook as argument 1. Optional argument 2 selects a new output directory."""
from pathlib import Path
import pandas as pd,numpy as np,sys
D=Path(__file__).resolve().parent
O=Path(sys.argv[2]) if len(sys.argv)>2 else D/'output'
book=pd.ExcelFile(sys.argv[1])
t={}
for k in ['S9','S10','S11','S12']:
 a=pd.read_table(O/(k+'.tsv'));b=book.parse(k,header=2)
 assert list(a.columns)==list(b.columns)
 pd.testing.assert_frame_equal(a,b,check_dtype=False,atol=1e-10,rtol=1e-9)
 print(k,len(a),'rows match');t[k]=a
u=t['S10'];v=t['S11']
assert u.iloc[:,:5].equals(v.iloc[:,:5])
keys=u.signature+'|'+u.direction
for row,key in zip(u.itertuples(),keys):
 j=t['S9'].query('cohort==@row.cohort and score==@key')
 assert len(j)==1 and abs(j.r_stroma.iloc[0]-row.r_observed)<1e-9
case=pd.read_table(O/'SCANB_mapping.tsv')
assert case.case.nunique()==case.primary.sum()==3273 and len(case)==3409
assert set(case.loc[case.primary,'title'])==set(case.case)
a=pd.read_table(O/'Summary.tsv')
assert a.query("analysis=='primary'").profiles.sum()==6348
assert a.query("analysis=='common'").genes.eq(13589).all()
sens=pd.read_table(O/'Sensitivity.tsv')
print('Primary correlations and intervals')
print(v.query("signature=='TRADITIOM_dormancy' and direction=='up'").round(6).to_string(index=False))
print('Alternative gene sets and all-profile sensitivity')
print(sens.query("signature=='TRADITIOM_dormancy' and direction=='up'").round(6).to_string(index=False))
print('Rank correlation between vectors')
print(t['S9'].pivot(index='score',columns='cohort',values='r_stroma').corr('spearman'))
print('All checks passed.')
