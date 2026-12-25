"""Independent cross-check of METABRIC incidence and predictions. Pass the clinical input directory as argument."""
from pathlib import Path
import sys
import pandas as pd,numpy as np
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import CumIncidenceRight
i=Path(sys.argv[1])
P=Path(__file__).resolve().parent/'output'
def cl(n):return pd.read_table(i/(n+'.txt'),comment='#',low_memory=False).set_index('PATIENT_ID',verify_integrity=True)
mb=cl('mb').join(cl('met'))
ids=pd.read_csv(i/'wp9_expr_METABRIC.csv',nrows=0).columns[1:]
d=mb[mb.SAMPLE_ID.isin(ids)&mb.ER_STATUS.eq('Positive')].dropna(subset=['LYMPH_NODES_EXAMINED_POSITIVE','TUMOR_SIZE','AGE_AT_DIAGNOSIS','GRADE','RFS_STATUS','RFS_MONTHS'])
q=d[d.RFS_MONTHS>60].copy()
q['ev']=q.RFS_STATUS.str.startswith('1')
q['death']=~q.ev & q.OS_STATUS.str.startswith('1') & q.OS_MONTHS.eq(q.RFS_MONTHS)
q['yr10']=q.RFS_MONTHS<=120
size=q.TUMOR_SIZE.clip(upper=30)
q['cts5']=.438*np.digitize(q.LYMPH_NODES_EXAMINED_POSITIVE,[1,2,4,10])+.988*(.093*size-.001*size**2+.375*q.GRADE+.017*q.AGE_AT_DIAGNOSIS)
assert q.loc[q.death,'VITAL_STATUS'].eq('Died of Other Causes').all()
assert (q.ev&q.OS_MONTHS.eq(q.RFS_MONTHS)&q.VITAL_STATUS.eq('Died of Disease')).sum()==48
def aj(x):
 a=CumIncidenceRight(x.RFS_MONTHS.clip(upper=120).values,(x.ev.astype(int).values+2*x.death.astype(int).values)*x.yr10.values)
 return a.cinc[0][np.searchsorted(a.times,120,side='right')-1]
def predicted(x):
 t=x.RFS_MONTHS.values
 f=np.unique(t[t<=120])
 at=t[None,:]>=f[:,None]
 hs=[]
 for e in (x.ev,x.death):
  beta=PHReg(t,x[['cts5']],status=e.astype(int),ties='efron').fit().params[0]
  r=np.exp(beta*x.cts5.values)
  inc=((t[None,:]==f[:,None])&e.values[None,:]).sum(1)/(at@r)
  hs.append(inc[:,None]*r[None,:])
 pre=np.vstack([np.ones(len(x)),(1-hs[0]-hs[1]).cumprod(0)[:-1]])
 return (pre*hs[0]).sum(0)
for name,x in [('METABRIC',q),('Endocrine',q[q.HORMONE_THERAPY=='YES'])]:
 a=pd.read_table(P/'incidence.tsv').query("analysis==@name and measure=='RFS_CIF'").iloc[0]
 assert np.isclose(aj(x),a.estimate,atol=1e-10,rtol=0)
 u=pd.read_table(P/'calibration.tsv').query("analysis==@name and model==0").set_index('quintile')
 p=predicted(x)
 for g,r in x.assign(p=p).groupby(pd.qcut(p,5,labels=False)):
  assert len(r)==u.loc[g+1,'n']
  assert np.isclose(aj(r),u.loc[g+1,'observed'],atol=1e-10,rtol=0)
  assert np.isclose(r.p.mean(),u.loc[g+1,'predicted'],atol=1e-5,rtol=0)
 print(name,'AJ, PHReg and Breslow predictions, five baseline groups verified',aj(x))
print('PASS')
