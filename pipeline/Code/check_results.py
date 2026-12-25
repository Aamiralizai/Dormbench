"""Reproduce the POETIC coefficients and secondary sensitivity analyses from the distributed tables.
Run with python check_results.py path/to/workbook.xlsx [output_folder]. Does not write to the workbook.
"""
from pathlib import Path
import json,sys
import numpy as np,pandas as pd
from scipy.stats import norm,false_discovery_control,binomtest
base=Path(__file__).resolve().parents[1]/'Tables'
output=Path(sys.argv[2] if len(sys.argv)>2 else 'checks')
output.mkdir(exist_ok=True,parents=True)
def read(n):
 if Path(sys.argv[1]).is_dir(): return pd.read_csv(Path(sys.argv[1])/f'WS{n}.tsv',sep='\t')
 return pd.read_excel(sys.argv[1],sheet_name='S'+str(n),skiprows=2)
def digital(n):return pd.read_csv(next(base.glob(f'S{n}_*.tsv')),sep='\t')
h=read(25);old=read(27);res=read(24).set_index('score')
t=h.treated.astype(int).values
assert len(h)==h.patient.nunique()==213 and t.sum()==157
v=h.d_stroma.to_numpy();x=v-v.mean()
X=np.column_stack([np.ones(len(h)),t,x,t*x])
Q,R=np.linalg.qr(X);H=np.linalg.solve(R,Q.T);infl=1-(Q**2).sum(axis=1)
rng=np.random.default_rng(42)
new=[]; audit=[]
for name in old.signature:
 y=h['d_'+name].to_numpy()
 b=H@y;e=y-X@b;se=np.sqrt((H**2)@((e/infl)**2))
 lo,hi=b[1]+np.array([-1,1])*norm.ppf(.975)*se[1]
 p=2*norm.sf(abs(b/se))
 # S24 residual difference / unadjusted treated mean. Refit without the treatment term.
 rr=y-np.polyval(np.polyfit(v,y,1),v)
 delta=rr[t==1].mean()-rr[t==0].mean()
 raw=y[t==1].mean()
 f=np.clip(delta/raw,-2,2) if abs(raw)>=.05 else np.nan
 assert np.allclose([raw,delta,f],res.loc[name,['delta_treated','delta_adjusted','fraction_retained']].astype(float),atol=1e-9,equal_nan=True)
 # S27 treated-arm ratio at the fixed pooled mean. Use 1,000 patient resamples in worksheet order.
 xx=x[t==1]; yy=y[t==1]; m=len(xx)
 j=np.array([np.random.RandomState(int(s)).choice(m,m,replace=True) for s in rng.integers(10**9,size=1000)])
 xx1=xx[j];yy1=yy[j];mx=xx1.mean(1);my=yy1.mean(1)
 slope=((xx1-mx[:,None])*yy1).sum(1)/((xx1-mx[:,None])**2).sum(1)
 ok=abs(my)>=.02
 frac=np.clip((my[ok]-mx[ok]*slope[ok])/my[ok],-2,2)
 lower,upper=np.percentile(frac,[2.5,97.5]) if len(frac)>20 else [np.nan]*2
 point=np.clip(np.polyfit(xx,yy,1)[1]/raw,-2,2) if abs(raw)>=.02 else np.nan
 new.append([name,b[1],lo,hi,p[1],b[3],p[3],lower,upper,len(y),0,point,len(frac)])
 audit.append([name,b[1]-b[3]*v.mean(),b[1],delta,raw,f,point])
cols='signature treatment_coef treatment_ci_low treatment_ci_high treatment_p interaction_coef interaction_p treated_ratio_ci_low treated_ratio_ci_high n treatment_q_bh treated_ratio valid_resamples'.split()
d=pd.DataFrame(new,columns=cols);d['treatment_q_bh']=false_discovery_control(d.treatment_p)
d.to_csv(output/'S27_refit.tsv',sep='\t',index=False)
pd.DataFrame(audit,columns='signature beta_at_zero beta_at_mean residual_difference raw_treated S24_fraction S27_treated_ratio'.split()).to_csv(output/'POETIC_comparisons.tsv',sep='\t',index=False)
if 'treated_ratio' in old:
 assert d.signature.equals(old.signature)
 assert np.allclose(d.iloc[:,1:].to_numpy(float),old.iloc[:,1:].to_numpy(float),equal_nan=True,atol=1e-10)
print('Mean',v.mean(),'minimum interaction P',d.interaction_p.min())
print(d[d.signature.str.contains('TRADITIOM.*up|G2M|E2F|Hypoxia|EMT|PreAdapted.*up')].to_string(index=False))
# S38b, S40b and S56, identifiers shared between analyses
a=set(read('38b').donor_id);e=read('40b');aa=set(e.loc[e.atlas=='Bassez','donor']);g=digital(56)
g=g[(g.minimum>=30)&(g.recipe=='Equal')&(g.share==0.5)&(g.atlas=='Global')]
assert len(g)==g.donor.nunique()==75 and len(a&aa)==15 and len(a&set(g.donor))==13
u=g[g.source!='bassez_2021'];assert len(u)==52 and (u.raw>0).all()
u.to_csv(output/'Global_excluding_Bassez.tsv',index=False,sep='\t')
print('Global excluding Bassez',len(u),u[['raw','adjusted']].abs().median().to_dict())
s=digital(58);s=s[(s.share==.5)&(s.recipe=='Equal')].copy()
s['both']=(s.zero<=.05)&(s.full>=.80)
assert s.groupby('method').both.sum().loc[['adjusted','known']].tolist()==[0,4]
s.to_csv(output/'Classification.tsv',sep='\t',index=False)
c=digital(59);c=c[c.cut==30];pairs=[]
for day,sub in c.groupby('day'):
 pairs.append(set(sub.patient));print('FELINE',day,len(sub),(sub.TRADITIOM>0).sum(),sub.TRADITIOM.median(),sub.TRADITIOM.corr(sub.InvE2F,method='spearman'))
assert len(pairs[0]&pairs[1])==15
