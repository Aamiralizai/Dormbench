"""Patient-level Cox rerun. Invoke python survival.py INPUT OUTPUT. No patient records exported."""
import os,sys,hashlib,json,platform
from pathlib import Path
import numpy as np, pandas as pd, scipy, lifelines
from scipy.stats import chi2
from lifelines import CoxPHFitter, KaplanMeierFitter
from statsmodels.duration.hazard_regression import PHReg
import statsmodels
print('statsmodels',statsmodels.__version__)
from lifelines.statistics import proportional_hazard_test
from lifelines.utils import concordance_index
I,O=map(Path,sys.argv[1:3]);O.mkdir(parents=True,exist_ok=True)
print('Versions',platform.python_version(),pd.__version__,np.__version__,scipy.__version__,lifelines.__version__)
def path(n):
 p=I/n
 with p.open('rb') as f:print(n,hashlib.file_digest(f,'sha256').hexdigest())
 return p
def save(name,rows):
 pd.DataFrame(rows).to_csv(O/(name+'.tsv'),sep='\t',index=False,float_format='%.12g')
def clinical(name):return pd.read_table(path(name+'.txt'),comment='#',low_memory=False).set_index('PATIENT_ID',verify_integrity=True)
panel=pd.read_csv(path('signature_panel.csv'),keep_default_na=False)
up=panel.query("signature=='TRADITIOM_dormancy' and direction=='up'").gene.tolist()
assert len(up)==821
mk=json.loads(path('wp3_compartment_markers.json').read_text())
genes=sorted(set(sum([mk[c] for c in ['CAFs','PVL','Endothelial']],[])))
flow=[];scales=[]
def scores(co):
 p=path('wp9_expr_'+co+'.csv')
 # These are the WP9 single-primary matrices. Validate BEFORE transforming.
 ids=pd.read_csv(p,nrows=0).columns[1:]
 if co=='TCGA':
  assert len(ids)==ids.str[:12].nunique()==1095 and (ids.str[13:15]=='01').all()
 else:assert len(ids)==1980==ids.nunique()
 frames=[]
 for t in pd.read_csv(p,index_col=0,keep_default_na=False,na_values=[''],chunksize=1000):
  frames.append(t.loc[t.index.isin(up+genes)])
 a=pd.concat(frames).T
 assert a.columns.is_unique and a.index.equals(ids)
 z=(a-a.mean())/a.std()
 u=z[z.columns.intersection(up)].mean(axis=1);s=z[z.columns.intersection(genes)].mean(axis=1)
 print(co,'samples, up, stromal',len(a),len(a.columns.intersection(up)),len(a.columns.intersection(genes)))
 b,c=np.polyfit(s,u,1)
 q=pd.DataFrame(dict(up=u,internal=s,residual=u-b*s-c))
 pur=pd.read_csv(path('purity_official_'+co+'.csv'),index_col=0)[['StromalScore','Fibroblasts']]
 q=q.join(pur.rename(columns={'StromalScore':'estimate','Fibroblasts':'mcp'}),validate='1:1')
 assert q.notna().all().all()
 if co=='TCGA':q.index=q.index.str[:12]
 assert q.index.is_unique
 return q
def cohort(co):
 if co=='METABRIC':
  s=clinical('mb');assert s.SAMPLE_ID.is_unique
  a=s.join(clinical('met'),how='inner',validate='1:1')
  q=scores(co)
  d=q.join(a.reset_index().set_index('SAMPLE_ID'),validate='1:1')
  assert d.PATIENT_ID.nunique()==len(d) and d.SAMPLE_TYPE.eq('Primary').all()
  d.index=d.PATIENT_ID
  n=d.LYMPH_NODES_EXAMINED_POSITIVE
  nc=pd.cut(n,[-np.inf,1,2,4,10,np.inf],labels=False,right=False)
  size=d.TUMOR_SIZE.clip(upper=30)
  d['cts5']=.438*nc+.988*(.093*size-.001*size**2+.375*d.GRADE+.017*d.AGE_AT_DIAGNOSIS)
  d['er']=d.ER_STATUS.eq('Positive')
 else:
  d=scores(co).join(clinical('pan'),validate='1:1')
  d['er']=clinical('tcga').ER_STATUS_BY_IHC.reindex(d.index).eq('Positive')
  for k in 'TN':d[k.lower()+'stage']=d['PATH_'+k+'_STAGE'].str.extract('^'+k+'([0-4])',expand=False).astype(float)
  d['age']=d.AGE
 return d
def prepare(d,endpoint,base,tag,lm,endo=False):
 x=d.loc[d.er].copy()
 if endo:x=x[x.HORMONE_THERAPY=='YES'].copy()
 er=len(x)
 x['time']=x[endpoint+'_MONTHS']/12
 x['E']=x[endpoint+'_STATUS'].str.extract('^([01]):',expand=False).astype(float)
 x=x.dropna(subset=['time','E']);assert x.time.min()>=0
 n=len(x)
 scale=['up','internal','residual','estimate','mcp']+(['age'] if 'age' in base else [])
 x=x.dropna(subset=base+scale).copy()
 for k in scale:
  scales.append([tag,k,len(x),x[k].mean(),x[k].std()])
  x[k]=(x[k]-x[k].mean())/x[k].std()
 x=x.sort_index()
 assert x.index.is_unique
 def window(a,b=np.inf):
  y=x[x.time>a].copy() if a else x.copy()
  y['T']=y.time.clip(upper=b)-a
  y['E']=(y.E.eq(1)&(y.time<=b)).astype(int)
  return y
 early,late,cap=window(0,5),window(5),window(5,20)
 assert early.E.sum()+late.E.sum()==x.E.sum()
 assert cap.E.sum()+(late.E*(late.time>20)).sum()==late.E.sum()
 flow.append(dict(analysis=tag,profiles=len(d),ER_eligible=er,endpoint_known=n,complete=len(x),events=int(x.E.sum()),early_events=int(early.E.sum()),after5=len(late),events_after5=int(late.E.sum()),events_5_20=int(cap.E.sum()),entry_y=lm,landmark_n=len(window(lm)),landmark_events=int(window(lm).E.sum())))
 print(flow[-1])
 return window(lm),[early,late,cap]
def metrics(t,e,r,h):
 # Kaplan-Meier estimate of censoring survival immediately before each case
 u,k=np.unique(t,return_inverse=True)
 count=np.bincount(k);c=np.bincount(k,weights=1-e)
 G=np.r_[1,np.cumprod(1-c/count[::-1].cumsum()[::-1])][k]
 case=(t<=h)&(e==1);control=t>h
 assert G[case].min()>0 and control.any()
 a=np.sort(r[control]);v=r[case]
 score=(np.searchsorted(a,v,'right')+np.searchsorted(a,v,'left'))/(2*len(a))
 return np.array([concordance_index(t,-r,e),np.average(score,weights=1/G[case])])
# Fast unpenalized Efron partial-likelihood fit for paired bootstrap samples.
def fast(t,e,x,h):
 order=np.argsort(-t);t=t[order];e=e[order];x=x[order]
 k=np.cumsum(np.r_[True,np.diff(t)!=0])-1
 end=np.r_[np.diff(k)!=0,True]
 de=np.bincount(k,weights=e).astype(int);ids=np.repeat(np.arange(len(de)),de)
 frac=(np.arange(len(ids))-np.repeat(de.cumsum()-de,de))/de[ids]
 p=x.shape[1];b=np.zeros(p);target=e@x
 q=np.column_stack([np.ones(len(x)),x,(x[:,:,None]*x[:,None,:]).reshape(len(t),-1)])
 for _ in range(30):
  w=np.exp(x@b)[:,None]*q
  event=np.stack([np.bincount(k,weights=a*e) for a in w.T],axis=1)
  v=w.cumsum(0)[end][ids]-frac[:,None]*event[ids]
  v=v[:,1:]/v[:,0:1];m=v[:,:p]
  info=v[:,p:].sum(0).reshape(p,p)-m.T@m
  step=np.linalg.solve(info,target-m.sum(0));b+=step
  if max(abs(step))<1e-8:break
 else:raise ArithmeticError()
 return b,metrics(t,e,x@b,h)
def paired(y,base,h,tag,coefs):
 t=y['T'].to_numpy();e=y.E.to_numpy();x=y[base+['up']].to_numpy()
 def calc(t,e,x,check=False):
  a,m=fast(t,e,x[:,:-1],h);b,n=fast(t,e,x,h)
  if check:
   np.testing.assert_allclose(a,coefs[0],atol=1e-4)
   np.testing.assert_allclose(b,coefs[1],atol=1e-4)
  return n-m
 pt=calc(t,e,x,True);gen=np.random.default_rng(74219);out=[]
 for i in range(1000):
  ix=gen.integers(0,len(t),len(t))
  try:
   v=calc(t[ix],e[ix],x[ix])
   if np.isfinite(v).all():out.append(v)
  except (ArithmeticError,np.linalg.LinAlgError,ZeroDivisionError,ValueError):pass
 assert len(out)>=950
 for j,key in enumerate(['delta_C','delta_AUC10']):
  lo,hi=np.quantile(np.array(out)[:,j],[.025,.975])
  boots.append(dict(analysis=tag,measure=key,estimate=pt[j],lo=lo,hi=hi,successful=len(out)))
  print(boots[-1])
def fit(y,cols):
 data=y[cols+['T','E']].sort_values('T',kind='stable')
 assert data.index.is_unique and data.notna().all().all()
 model=CoxPHFitter().fit(data,duration_col='T',event_col='E',fit_options={'precision':1e-10})
 return model,data
def hr(c,k):
 if k not in c.params_:return {}
 s=c.summary.loc[k]
 return dict(term=k,HR=s['exp(coef)'],lo=s['exp(coef) lower 95%'],hi=s['exp(coef) upper 95%'],Wald_P=s['p'])
boots=[];diagn=[];params=[];wind=[];cals=[];tests=[];models=[]
# All windows are relative to the recorded clock for that endpoint.
# Ties use the risk set immediately before each distinct failure time.
def aj(t,e,d):
 t,e,d=map(np.asarray,(t,e,d))
 assert np.all(e+d<=1)
 times,ix,counts=np.unique(t,return_inverse=True,return_counts=True)
 risk=counts[::-1].cumsum()[::-1]
 f,g=(np.bincount(ix,weights=v)/risk for v in [e,d])
 s=np.cumprod(1-f-g);at=np.r_[1.,s[:-1]]
 cif=np.cumsum(at*f);other=np.cumsum(at*g);net=1-np.cumprod(1-f)
 assert np.allclose(cif+other+s,1) and np.all(cif<=net+1e-10)
 return pd.DataFrame(dict(CIF=cif,death_CIF=other,net=net),index=times)
def eval_at(curve,h):
 idx=curve.index.searchsorted(h,side='right')-1
 return curve.iloc[idx].values if idx>=0 else np.zeros(3)
def prob(y,h):
 return eval_at(aj(y['T'],y.E,y.D),h)
def ci(y,h,tag):
 # Patient bootstrap on the empirical competing-event distribution
 point=prob(y,h)
 rng=np.random.default_rng(98113)
 t,e,d=y[['T','E','D']].values.T
 v=[]
 for _ in range(2000):
  ix=rng.integers(len(t),size=len(t))
  v.append(eval_at(aj(t[ix],e[ix],d[ix]),h))
 v=np.array(v)
 for name,x,arr in zip(['RFS_CIF','other_death_CIF','net_RFS','net_minus_CIF'],list(point)+[point[2]-point[0]],list(v.T)+[v[:,2]-v[:,0]]):
  lo,hi=np.quantile(arr,[.025,.975])
  overall.append(dict(analysis=tag,measure=name,estimate=x,lo=lo,hi=hi,n=len(y),RFS_events=int(y.E.sum()),other_deaths=int(y.D.sum()),RFS_by10=int((y.E*(y['T']<=h)).sum()),other_by10=int((y.D*(y['T']<=h)).sum()),resamples=len(v)))
 print('Year 10, AJ event, AJ death, 1-KM',tag,point)
def predict_cif(y,c,cols,h,tag,j):
 # Fit cause-specific hazards on identical participants with identical terms.
 alt=y.copy();alt['E']=y.D
 c2,data=fit(alt,cols)
 assert c.durations.sort_index().equals(c2.durations.sort_index())
 assert c.baseline_hazard_.index.equals(c2.baseline_hazard_.index)
 assert (c.event_observed.sort_index().astype(int)+c2.event_observed.sort_index().astype(int)<=1).all()
 alt2=PHReg(y['T'].values,y[cols].values,status=y.D.values,ties='efron').fit()
 np.testing.assert_allclose(c2.params_.values,alt2.params,atol=1e-4)
 for k in cols:deathcoef.append(dict(analysis=tag,model=j,**hr(c2,k)))
 hazards=[]
 for fit0 in (c,c2):
  inc=fit0.baseline_hazard_.loc[:h].iloc[:,0].values
  hazards.append(np.outer(inc,fit0.predict_partial_hazard(y).values))
 dr,dd=hazards
 assert (dr+dd).max()<1 and (dr+dd).min()>=0
 surv=np.cumprod(1-dr-dd,axis=0)
 prev=np.vstack([np.ones(len(y)),surv[:-1]])
 p=(prev*dr).sum(0)
 assert np.allclose(p+(prev*dd).sum(0)+surv[-1],1)
 return pd.Series(p,index=y.index)
def sensitivities(y,tag,base,h):
 if tag.startswith('TCGA'):
  flags=y.PATH_M_STAGE.eq('M1')|y.AJCC_PATHOLOGIC_TUMOR_STAGE.eq('STAGE IV')
  known=y.PATH_M_STAGE.eq('M0')&~flags
 else:
  flags=y.TUMOR_STAGE.eq(4)
  known=y.TUMOR_STAGE.isin([1,2,3])
 for rule,sub in [('all',y),('exclude IV or M1',y[~flags]),('M0' if tag.startswith('TCGA') else 'stage I to III',y[known])]:
  c,_=fit(sub,base+['up'])
  stage.append(dict(analysis=tag,eligibility=rule,n=len(sub),events=int(sub.E.sum()),**hr(c,'up')))
 if tag.startswith('TCGA'):
  for j,cols in enumerate([base,base+['up']]):
   c,_=fit(y,cols)
   risk=c.predict_log_partial_hazard(y).values
   for dt in [2,h]:
    m=metrics(y['T'].values,y.E.values,risk,dt)
    support.append(dict(analysis=tag,model=j,years_after_entry=dt,endpoint_year=10-h+dt,events_to_h=int((y.E*(y['T']<=dt)).sum()),followed_beyond=int((y['T']>dt).sum()),AUC=m[1]))
overall=[];deathcoef=[];stage=[];support=[]
def run(d,endpoint,tag,lm,base,endo=False):
 y,windows=prepare(d,endpoint,base,tag,lm,endo)
 if tag in ['METABRIC','TCGA_OS']:
  for n,x in zip(['0–5','>5','>5–20'],windows):
   m,_=fit(x,base+['up'])
   wind.append(dict(analysis=tag,years=n,n=len(x),events=int(x.E.sum()),**hr(m,'up')))
   print(wind[-1])
 h=10-lm
 sensitivities(y,tag,base,h)
 if endpoint=='RFS':
  y=y.copy()
  y['D']=((y.E==0)&(y.VITAL_STATUS=='Died of Other Causes')&(y.OS_MONTHS==y.RFS_MONTHS)).astype(int)
  assert (y.D==((y.E==0)&y.OS_STATUS.str.startswith('1'))).all()
  ci(y,h,tag)
 cc=['internal','estimate','mcp']
 specs=[[],['up'],['residual']]+[['up',z] for z in cc]+[[z] for z in cc]
 f=[]
 for i,extra in enumerate(specs):
  cols=base+extra
  c,data=fit(y,cols);f.append(c)
  prefix=dict(analysis=tag,model=i,terms=' + '.join(cols),entry_y=lm,n=len(y),events=int(y.E.sum()))
  for k in cols:params.append({**prefix,**hr(c,k)})
  diag=proportional_hazard_test(c,data,time_transform='rank').summary
  for k in cols:diagn.append({**prefix,'covariate':k,'rank_PH_P':diag.loc[k,'p']})
  r=c.predict_log_partial_hazard(y).values
  cidx,auc=metrics(y['T'].values,y.E.values,r,h)
  assert abs(cidx-c.concordance_index_)<1e-7
  cross=PHReg(y['T'].values,y[cols].values,status=y.E.values,ties='efron').fit()
  np.testing.assert_allclose(cross.params,c.params_.values,atol=1e-4)
  assert abs(cross.llf-c.log_likelihood_)<1e-6
  model={**prefix,**hr(c,extra[0] if extra else base[0]),'C':cidx,'AUC10':auc,'logL':c.log_likelihood_}
  models.append(model)
  if i<2:print(model)
  if i<=5:
   netpred=1-c.predict_survival_function(y).loc[:h].iloc[-1]
   p=predict_cif(y,c,cols,h,tag,i) if endpoint=='RFS' else netpred
   for ix,a in p.groupby(pd.qcut(p,5,labels=False,duplicates='drop')):
    z=y.loc[a.index];km=KaplanMeierFitter().fit(z['T'],z.E)
    net=1-km.predict(h) if z['T'].max()>=h else np.nan
    row=dict(analysis=tag,model=i,quintile=ix+1,n=len(a),at_risk10=int((z['T']>=h).sum()),events_to10=int((z.E*(z['T']<=h)).sum()),predicted=a.mean(),observed=net)
    if endpoint=='RFS':
     cif,dc,net0=prob(z,h)
     assert np.isclose(net,net0)
     row.update(observed=cif,other_to10=int((z.D*(z['T']<=h)).sum()),other_CIF=dc,net_predicted=netpred.loc[z.index].mean(),net_1_KM=net)
    cals.append(row)
  if tag=='METABRIC' and i==1:
   groups=pd.cut(y.cts5,[-np.inf,3.13,3.86,np.inf],labels=['Low','Intermediate','High'],right=False)
   for key,g in [('CTS5',groups),('TRADITIOM-up',pd.qcut(y.up,3,labels=['Low','Intermediate','High']))]:
    for level,z in y.groupby(g,observed=True):
     dist=aj(z['T'],z.E,z.D)
     for yr in sorted(set(np.arange(0,15.01,.5)).union(z.loc[z['T']<=15,'T'])):
      q,death,net=eval_at(dist,yr)
      curves.append(dict(score=key,group=level,years=yr,at_risk=int((z['T']>=yr).sum()),CIF=q,death_CIF=death,net=net))
 for a,b in [(0,i) for i in range(1,9)]+[(6,3),(7,4),(8,5),(1,3),(1,4),(1,5)]:
  assert set(f[a].params_.index)<set(f[b].params_.index)
  for col in ['durations','event_observed']:assert getattr(f[a],col).equals(getattr(f[b],col))
  df=len(specs[b])-len(specs[a]);lr=2*(f[b].log_likelihood_-f[a].log_likelihood_)
  assert lr>=-1e-7
  tests.append(dict(analysis=tag,reference=a,expanded=b,added=' + '.join(v for v in specs[b] if v not in specs[a]),n=len(y),events=int(y.E.sum()),df=df,LR=lr,P=chi2.sf(lr,df)))
 for k in cc:
  data=y[base+['up','T','E']].assign(stratum=pd.qcut(y[k],3,labels=False))
  s=CoxPHFitter().fit(data,duration_col='T',event_col='E',strata='stratum')
  strat.append(dict(analysis=tag,stratified_by=k,n=len(y),events=int(y.E.sum()),**hr(s,'up')))
 print('All nine Efron fits verified with PHReg',tag)
 paired(y,base,h,tag,[u.params_.values for u in f[:2]])
curves=[];strat=[]
mb=cohort('METABRIC')
run(mb,'RFS','METABRIC',5,['cts5'])
run(mb,'RFS','Endocrine',5,['cts5'],True)
tc=cohort('TCGA')
run(tc,'OS','TCGA_OS',5,['age','tstage','nstage'])
run(tc,'DFS','TCGA_DFS',2,['age','tstage','nstage'])
for name,v in [('models',models),('comparisons',tests),('calibration',cals),('coefficients',params),('diagnostics',diagn),('paired',boots),('windows',wind),('flow',flow),('curves',curves),('scales',pd.DataFrame(scales,columns=['analysis','variable','n','mean','SD']))]:
 save(name,v)
save('stratified',strat)
save('incidence',overall);save('other_death_models',deathcoef);save('eligibility',stage);save('horizons',support)
print('PASS')
