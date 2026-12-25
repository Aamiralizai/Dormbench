"""Donor-held-out projection of an MCF7 classifier. Usage: python classifier.py CACHE OUTPUT [workers]."""
import os
for key in ['MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import sys,hashlib,warnings,platform
import pandas as pd,numpy as np,scipy,sklearn
from scipy import sparse
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,log_loss
from sklearn.exceptions import ConvergenceWarning
from joblib import Parallel,delayed
P=Path(__file__).resolve().parent
I,O=map(Path,sys.argv[1:3]);O.mkdir(exist_ok=True,parents=True)
def read(f):
 print(f.name,hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
 return f
def save(k,d):
 d.to_csv(O/(k+'.tsv'),index=False,sep='\t',float_format='%.17g' if k in ('held_out_scores','weights') else '%.12g',lineterminator='\n')
 print(k,d.shape,flush=True)
print(platform.python_version(),pd.__version__,np.__version__,scipy.__version__,sklearn.__version__)
g=pd.read_table(read(I/'mapping.tsv'),keep_default_na=False)
m=pd.read_table(read(I/'cells.tsv'))
a=sparse.load_npz(read(I/'counts.npz')).astype('float64')
a.data=np.log1p(a.data*10000/np.repeat(m.depth.to_numpy(),np.diff(a.indptr)))
v=g[g.wu.ne('')].reset_index(drop=True)
assert a.shape==(len(m),len(v)) and v.gene.is_unique and v.wu.is_unique
c=pd.read_csv(read(P/'input/traditiom_expression.csv'),index_col=0,keep_default_na=False).drop(columns='direction')
c=c.filter(regex=r'^(POT|U30|U120|U170|T30|T60|AI30|AI60|AI90)\.')
y=c.columns.str.match('^(T|AI)').astype(int)
assert len(y)==20 and y.sum()==10
x=c.loc[v.gene_original].to_numpy().T
caps=[np.inf,2.,1.,.5,.25,.1,.05]
dn=m.donor.to_numpy()
cell=m.type.to_numpy()
ca=cell=='Cancer Epithelial'
eligible=[d for d in sorted(set(dn)) if min(np.sum((dn==d)&ca),np.sum((dn==d)&~ca))>=10]
print('Eligible',len(eligible),eligible,flush=True)
def fit(X,Y):
 with warnings.catch_warnings():
  warnings.simplefilter('error',ConvergenceWarning)
  clf=LogisticRegression(C=.5,l1_ratio=.5,solver='saga',tol=1e-4,max_iter=16000,random_state=42)
  return clf.fit(X,Y)
def fold(d):
 train=dn!=d;test=~train
 pos=train&ca
 def avg(mask):return np.asarray(a[mask].mean(0)).ravel()
 ref=avg(pos)
 spec=np.max([abs(avg(train&(cell==k))-ref) for k in ['CAFs','PVL','Endothelial']],axis=0)
 detected=a[train].getnnz(axis=0)>.01*train.sum()
 mu=avg(train);sd=np.sqrt(np.maximum(0,np.asarray(a[train].power(2).mean(0)).ravel()-mu**2))
 rows=[];models=[]
 for cap in caps:
  ok=detected&(spec<=cap)&(sd>0)
  idx=np.where(ok)[0]
  X=StandardScaler().fit_transform(x[:,idx])
  clf=fit(X,y)
  b=clf.coef_[0]
  use=np.argsort(-abs(b),kind='stable')[:200];use=use[b[use]!=0]
  sel=idx[use];beta=b[use]
  plus=beta>0
  assert sum(plus)>=5 and sum(~plus)>=5
  # Raw positive-only mean is the reference used for cap selection.
  raw=np.asarray(a[:,sel[plus]].mean(axis=1)).ravel()
  train_auc=roc_auc_score(ca[train],raw[train])
  Z=(a[test][:,sel].toarray()-mu[sel])/sd[sel]
  auc=lambda s:roc_auc_score(ca[test],s)
  posauc=auc(raw[test]);signauc=auc(Z@np.sign(beta));wtauc=auc(Z@beta)
  rows.append(dict(donor=d,cap='none' if np.isinf(cap) else str(cap),n_cancer=sum(test&ca),n_stroma=sum(test&~ca),
   detected=sum(detected),available=len(idx),projected=len(sel),positive=int(sum(plus)),train_auc=train_auc,train_gap=abs(train_auc-.5),
   positive_auc=posauc,equal_signed_auc=signauc,weighted_auc=wtauc,weighted_minus_equal=wtauc-signauc,absolute_gap_change=abs(wtauc-.5)-abs(signauc-.5)))
  models.append((sel,beta,raw[test],Z))
 best=int(np.argmin([r['train_gap'] for r in rows]))
 for i,row in enumerate(rows):row['selected']=int(i==best)
 sel,beta,raw,Z=models[best]
 weights=pd.DataFrame(dict(donor=d,gene=v.gene.iloc[sel],wu=v.wu.iloc[sel],coefficient=beta,mean_training=mu[sel],sd_training=sd[sel],specificity=spec[sel]))
 scores=pd.DataFrame(dict(donor=d,cancer=ca[test].astype(int),positive=raw,equal_signed=Z@np.sign(beta),weighted=Z@beta))
 return rows,weights,scores
if __name__=='__main__':
 parts=Parallel(n_jobs=int(sys.argv[3]) if len(sys.argv)>3 else 1,verbose=5)(delayed(fold)(d) for d in eligible)
 allrows=pd.DataFrame([r for rows,_,_ in parts for r in rows])
 selected=allrows[allrows.selected==1].drop(columns='selected').reset_index(drop=True)
 assert len(selected)==20 and len(allrows)==140
 save('S22b',allrows)
 save('S35',selected)
 save('weights',pd.concat([p[1] for p in parts]))
 save('held_out_scores',pd.concat([p[2] for p in parts]))
 summary=[]
 for k,h in allrows.groupby('cap',sort=False):
  summary.append(dict(cap=k,donors=len(h),selected_count=h.selected.sum(),genes_min=h.available.min(),genes_max=h.available.max(),
  positive_mean=h.positive_auc.mean(),equal_signed_mean=h.equal_signed_auc.mean(),weighted_mean=h.weighted_auc.mean(),
  positive_abs_gap=(h.positive_auc-.5).abs().mean(),equal_signed_abs_gap=(h.equal_signed_auc-.5).abs().mean(),weighted_abs_gap=(h.weighted_auc-.5).abs().mean()))
 save('S22',pd.DataFrame(summary))
 print('Selected',selected.cap.value_counts())
 print(selected[['projected','positive','equal_signed_auc','weighted_auc','positive_auc','weighted_minus_equal','absolute_gap_change']].describe().T)
 summaries=[]
 for field in ['positive_auc','equal_signed_auc','weighted_auc','weighted_minus_equal','absolute_gap_change']:
  vals=selected[field].to_numpy();ref=.5 if field.endswith('_auc') else 0
  summaries.append(dict(measure=field,donors=len(vals),mean=vals.mean(),median=np.median(vals),minimum=vals.min(),maximum=vals.max(),reference=ref,
    below_reference=sum(vals<ref),above_reference=sum(vals>ref),mean_absolute_distance=abs(vals-ref).mean(),below_04=sum(vals<.4) if ref else None,above_06=sum(vals>.6) if ref else None,
    omit_one_min=min((vals.sum()-vals)/19),omit_one_max=max((vals.sum()-vals)/19)))
 sm=pd.DataFrame(summaries);save('S35b',sm);print(sm.to_string(index=False))
 # Conditional culture diagnostic only. The published panel was derived from these cultures.
 group=c.columns.str.split('.').str[0]
 X=c.to_numpy().T
 pred=np.full(len(y),np.nan)
 for k in sorted(set(group)):
  tr=group!=k
  scaler=StandardScaler().fit(X[tr]);model=fit(scaler.transform(X[tr]),y[tr])
  pred[~tr]=model.predict_proba(scaler.transform(X[~tr]))[:,1]
 assert np.isfinite(pred).all()
 save('culture_diagnostic',pd.DataFrame(dict(sample=c.columns,held_out_group=group,label=y,probability=pred)))
 print('Internal diagnostic only, fixed source panel',len(set(group)),roc_auc_score(y,pred),log_loss(y,pred))
 print('PASS')
