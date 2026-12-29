"""Run from any directory. Argument is an output folder. No classification threshold is fitted."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr,binomtest
from itertools import product
import sys,json
P=Path(__file__).resolve().parent
R=P.parent
O=Path(sys.argv[1]);O.mkdir(exist_ok=True,parents=True)
def read(p):return pd.read_table(p,keep_default_na=False)
def table(i):return read(next((R/'Tables').glob(f'S{i}_*.tsv')))
def write(name,rows):
 d=pd.DataFrame(rows)
 d.to_csv(O/(name+'.tsv'),sep='\t',index=False,float_format='%.10g')
 print(name,len(d))
 return d
lock=json.loads((R/'Code/Phases/DormBench_Phase06/config/frozen_atlases.json').read_text())['panels']
scores=read(R/'Cutoffs/scores.tsv')
cols=['score_'+str(i) for i in range(1,7)]
folds=np.array(list(product(range(3),range(3,6))))
s58=table(58);s56=table(56)
def high(vals,cut):return (vals[:,folds]-cut[None,:,None])>=0
def passes(z,f):return int(z<=.05 and f>=.8)
def concordance(v):
 comp=np.sort(v[:,:3].ravel());targ=v[:,3:].ravel()
 return np.mean([np.searchsorted(comp,targ,side) for side in ('left','right')])/len(comp)
summary=[];changes=[];loo=[];est=[];dist=[]
for (atlas,model,recipe,b),rows in scores[scores.share>0].groupby(['atlas','model','recipe','share']):
 key=dict(atlas=atlas,model=model,recipe=recipe,share=b)
 cuts=read(R/'Cutoffs'/(model+'_cutoffs.tsv')).raw_midpoint.values
 d={k:g.sort_values('donor')[cols].to_numpy() for k,g in rows.groupby('method')}
 raw=d['raw'];n=len(raw)
 pure=scores[(scores.model==model)&(scores.share==0)&(scores.method=='raw')][cols].values[0]
 assert np.allclose(cuts,[np.delete(pure,f).mean() for f in folds])
 rcall=high(raw,cuts)
 for method,v in d.items():
  hit=high(v,cuts);z,t=hit.mean(axis=(0,1))
  ref=s58[(s58.method==method)&(s58.atlas==atlas)&(s58.model==model)&(s58.recipe==recipe)&(s58.share==b)].iloc[0]
  assert np.allclose([z,t],[ref.zero,ref.full],atol=1e-9,rtol=0)
  summary.append(dict(**key,method=method,n=n,within_all9=(v[:,3:].min(1)>v[:,:3].max(1)).sum(),within_strict=(v[:,folds[:,1]]>v[:,folds[:,0]]).mean(),pooled=concordance(v),min_target_minus_max_comparator=v[:,3:].min()-v[:,:3].max(),median_shift=np.median(np.median(abs(v-pure),axis=1)),zero=z,zero_lo=ref.zero_lo,zero_hi=ref.zero_hi,full=t,full_lo=ref.full_lo,full_hi=ref.full_hi,passes=passes(z,t)))
  for j in range(2):
   margin=(v[:,folds[:,j]]-cuts).ravel()
   if recipe=='Equal' and b==.5:
    dist.append(dict(**key,method=method,target=j,**dict(zip(['min','p10','p25','median','p75','p90','max'],np.quantile(margin,[0,.1,.25,.5,.75,.9,1])))))
   if method=='raw':continue
   near=abs(v[:,folds[:,j]]-pure[folds[:,j]])<abs(raw[:,folds[:,j]]-pure[folds[:,j]])
   before=rcall[:,:,j]==j;after=hit[:,:,j]==j
   for status,ix in [('smaller',near),('other',~near)]:
    changes.append(dict(**key,method=method,target=j,shift=status,decisions=ix.sum(),both_correct=(ix&before&after).sum(),corrected=(ix&~before&after).sum(),new_error=(ix&before&~after).sum(),both_wrong=(ix&~before&~after).sum()))
A=write('S84_ordering',summary);C=write('S85_transitions',changes)
write('margins',dist)
print(C.query("recipe=='Equal' and share==.5 and method=='adjusted' and shift=='smaller'").to_string(index=False))
mass=read(P/'markers.tsv')
for space,train in read(P/'calibration.tsv').groupby('space'):
 for omitted in ['none']+train.omission_id.tolist():
  lo,hi,beta=train[train.omission_id!=omitted][['lo','hi','beta']].mean()
  assert hi>lo and beta>0
  if omitted=='none':assert np.allclose([lo,hi,beta],[lock[space][i] for i in ['lo','hi','beta']],atol=1e-12)
  for atlas,g in mass[mass.space==space].groupby('atlas'):
   g=g.sort_values(['donor','library']);n=g.donor.nunique()
   key=dict(space=space,atlas=atlas,n=n,omitted=omitted,lo=lo,hi=hi,beta=beta)
   def frac(b):
    return np.clip(((1-b)*g.pure.values+b*g.background.values-lo)/(hi-lo),0,1).reshape(n,-1)
   if omitted=='none':
    for b in [0,.2,.5,.8]:
     v=frac(b)
     if space=='atlas':
      observed=s56[(s56.minimum>=30)&(s56.recipe=='Equal')&(s56.share==b)&(s56.atlas==atlas)].sort_values('donor')
      assert np.allclose(observed.est,v[:,0],atol=1e-9)
     else:
      u=scores[(scores.atlas==atlas)&(scores.model==space)&(scores.recipe=='Equal')&(scores.share==b)]
      vals={k:t.sort_values('donor')[cols].values for k,t in u.groupby('method')}
      assert np.allclose(vals['raw']-v*beta,vals['adjusted'],atol=1e-10)
     est.append(dict(space=space,atlas=atlas,share=b,profiles=v.size if b or space=='atlas' else 6,median=np.median(v),minimum=v.min(),maximum=v.max(),mean_error=(v-b).mean(),mae=abs(v-b).mean(),above_005=(v>.05).sum() if b or space=='atlas' else (v[0]>.05).sum()))
   b=.5
   if space=='atlas':
    g0=s56[(s56.minimum>=30)&(s56.recipe=='Equal')&(s56.share==b)&(s56.atlas==atlas)].sort_values('donor')
    assert list(g0.donor)==list(g.donor)
    raw=g0.raw.values;v=raw-beta*(frac(b)-frac(0)).ravel()
    if omitted=='none':assert np.allclose(v,g0.adjusted,atol=1e-9)
    loo.append(dict(**key,method='adjusted',tissue_abs=np.median(abs(v)),improved=(abs(v)<abs(raw)).sum()))
   else:
    u=scores[(scores.atlas==atlas)&(scores.model==space)&(scores.recipe=='Equal')&(scores.share==b)&(scores.method=='raw')].sort_values('donor')
    assert list(u.donor)==list(g.donor.unique())
    raw=u[cols].values
    cuts=read(R/'Cutoffs'/(space+'_cutoffs.tsv')).raw_midpoint.values
    for method,v in [('adjusted',raw-beta*frac(b)),('known',raw-beta*b)]:
     hits=high(v,cuts);z,f=hits.mean(axis=(0,1))
     err=frac(b)[:,folds]-b
     missed=~hits[:,:,1];fp=hits[:,:,0]
     loo.append(dict(**key,method=method,zero=z,full=f,passes=passes(z,f),underestimate_among_false_high=(err[:,:,0][fp]<0).mean() if fp.any() and method=='adjusted' else None,overestimate_among_misses=(err[:,:,1][missed]>0).mean() if missed.any() and method=='adjusted' else None))
L=write('S86_calibration',loo);write('S87_fractions',est)
print(L[L.omitted!='none'].groupby(['space','atlas','method'])[['zero','full','tissue_abs','passes']].agg(['min','max','sum']).round(5).to_string())
r=table(47)
keys=['accession','block','positive','reference']
s=table(77).rename(columns={'study':'accession','line':'block'})
r=r.merge(s[keys+['family']],on=keys,how='left',validate='one_to_one')
r['replicated']=r[['n_positive','n_reference']].min(axis=1)>=2
r['in_S77']=r.family.notna()
r['signed']=r['TRADITIOM_dormancy / signed']
r['g2m']=r['G2M_hallmark_control / inverse_proliferation']
r['disjoint']=r['G2M_hallmark_control_disjoint / inverse_proliferation']
r['study_weight']=r.replicated/r.groupby('accession').replicated.transform('sum').replace(0,np.nan)/r[r.replicated].accession.nunique()
r['study_weight']=r.study_weight.fillna(0)
write('S88_contrasts',r[keys+['n_positive','n_reference','family','in_S77','replicated','study_weight','signed','g2m','disjoint']])
for name,x in [('selected',r[r.in_S77].groupby('family')),('replicated',r[r.replicated].groupby('accession'))]:
 stats=x[['signed','g2m','disjoint']].mean()
 print(name,len(stats),stats.corr('spearman').signed.to_dict())
 print('leave-one-out range',np.quantile([stats.drop(i).corr('spearman').signed.g2m for i in stats.index],[0,1]))
 if name=='replicated':
  stats['rho_without_study']=[stats.drop(i).corr('spearman').signed.g2m for i in stats.index]
  write('studies',stats.reset_index())
arm=[]
for (cut,day),d in table(59).groupby(['cut','day']):
 assert d.patient.is_unique and np.allclose(d.TRADITIOM,d.Up+d.InvDown,atol=1e-8)
 z=d[d.TRADITIOM>0];u=z.Up>0;v=z.InvDown>0
 arm.append(dict(cut=cut,day=day,n=len(d),rise=len(z),both=(u&v).sum(),up_only=(u&~v).sum(),inverse_down_only=(~u&v).sum(),median_up=d.Up.median(),median_inv_down=d.InvDown.median(),rho_G2M=spearmanr(d.TRADITIOM,d.InvG2M).statistic,rho_E2F=spearmanr(d.TRADITIOM,d.InvE2F).statistic,p=binomtest(len(z),len(d)).pvalue))
from scipy.stats import false_discovery_control
arm=pd.DataFrame(arm)
arm.loc[arm.cut!=30,'p']=np.nan
arm.loc[arm.cut==30,'q_two']=false_discovery_control(arm.p.dropna().values)
ref=table(60).query("score=='TRADITIOM' and cut==30").sort_values('day')
assert np.allclose(arm.q_two.dropna(),ref.q_two.astype(float))
print(write('S89_arms',arm).query('cut==30').to_string(index=False))
mouse=table(63);blocks=[]
for mode,g in mouse[mouse.study=='Mouse'].groupby('mode'):
 x=g.set_index('sample').C227
 for end in ['entry','reversal']:
  vals=[]
  for bio in range(1,6):
   def sc(s):return x[f'{s}_{bio}']
   vals.append(np.mean([sc('D'+i)-(sc('D0') if end=='entry' else sc('R'+i)) for i in ['7','14','28']]))
  a=np.array(vals);p=(abs(np.array(list(product([-1,1],repeat=5)))@a)>=abs(a.sum())-1e-10).mean()
  blocks.append(dict(mode=mode,endpoint=end,mean=a.mean(),positive=(a>0).sum(),p=p,**{f'bio{i+1}':t for i,t in enumerate(vals)}))
for mode in set(z['mode'] for z in blocks):
 pair=sorted([z for z in blocks if z['mode']==mode],key=lambda z:z['p'])
 pair[0]['holm']=min(1,2*pair[0]['p']);pair[1]['holm']=max(pair[0]['holm'],pair[1]['p'])
print(write('S90_blocks',blocks).to_string(index=False))
print('matched subsets at or above shared ratio',sum(table(76).ratio>=table(81).ratio.iloc[0]),len(table(76)))
