from fixed import *
import sys
from scipy.stats import binomtest
atlases=['Global','HTAPP'];cuts=[10,30,50];types=['Tumor','CAF','Endo','Immune']
def matrix(name):
 t=read(name+'_counts.tsv.gz',index_col=0)
 m=read(name+'_groups.tsv',index_col=0)
 assert (t.sum()==m.mapped_umi).all() and t.index.is_unique
 assert not m.source.str.contains('wu_natgen').any()
 return t,m
def select(m):
 a=m.pivot(index='specimen',columns='group',values='cells').reindex(columns=types).fillna(0).astype(int)
 v=m.groupby('specimen')[['donor','source','site','receptor']].first().join(a)
 v['minimum']=a.min(axis=1);v['total']=a.sum(axis=1)
 v=v.reset_index().sort_values(['minimum','total','specimen'],ascending=[False,False,True])
 v['preferred']=~v.donor.duplicated()
 return v
if __name__=='__main__':
 panels={k:matrix(k) for k in atlases}
 available=panels['Global'][0].index.intersection(panels['HTAPP'][0].index)
 if '--freeze' in sys.argv:build('atlases',available);quit()
 # Independent reconstruction from publicly sourced inputs. Verify feature identity,
 # calibration and model weights numerically.
 frozen=json.loads((R/'config/frozen_atlases.json').read_text())
 for fn in ['src/fixed.py','src/common.py','config/plan.md','inputs/GSE164428_ncbi.tsv.gz','inputs/GSE182606_Raw_FeatureCounts.counts.txt.gz']:
  assert filehash(R/fn)==frozen['files'][fn],fn
 lock=frozen['panels']
 for f in sorted(I.iterdir()):
  if f.is_file():print(f.name,filehash(f),flush=True)
 numeric=[];pure_scores=[]
 ix,predict=check('atlas',available,lock['atlas'])
 models={}
 for k in ['MCF7','Matrix']:
  j,fun=check(k,available,lock[k]);a=unit(anchors(k).loc[j].values.T)
  folds=np.array([(i,l) for i in range(3) for l in range(3,6)])
  pure=fun(a)[0];cutoff=np.array([np.delete(pure,f).mean() for f in folds])
  save(pd.DataFrame({'zero_id':anchors(k).columns[folds[:,0]],'target_id':anchors(k).columns[folds[:,1]],'raw_midpoint':cutoff}),k+'_cutoffs')
  for lib,x in zip(anchors(k).columns,pure):pure_scores.append(dict(model=k,library=lib,score=x))
  pd.DataFrame({'zero_id':anchors(k).columns[folds[:,0]],'target_id':anchors(k).columns[folds[:,1]],'raw_midpoint':cutoff}).to_csv(O/(k+'_cutoffs.tsv'),sep='\t',index=False,float_format='%.17g')
  print(k,'Verified locked feature space and calibration',len(j),flush=True)
  models[k]=(j,fun,a,cutoff)
 defs=read('../results/development_classes.tsv',index_col='gene')
 dir0=pd.Series(np.where(defs.arm=='up',1,-1),index=defs.index)
 draws=[];gens=[];rates=[];donors=[];classes=[]
 for label,(t,m) in panels.items():
  allm=select(m);donors.append(allm.assign(atlas=label))
  q=allm[allm.preferred&(allm.minimum>=10)];print(label,len(q),q[q.minimum>=30].source.value_counts(),flush=True)
  for row in q.itertuples():
   key=dict(atlas=label,source=row.source,donor=row.donor,specimen=row.specimen,minimum=row.minimum)
   ids=[row.specimen+'__'+c for c in types]
   arr=t[ids];v=unit(m.loc[ids[1:],'full_umi'].values)
   mat=unit(arr.loc[ix].values.T);p=mat[0]
   for recipe,frac in [('Equal',bg['Equal']),('Observed',v),('CAF',bg['CAF']),('Endo',bg['Endo']),('Immune',bg['Immune'])]:
    bgs=frac@mat[1:]
    shares=B if recipe in ('Equal','Observed') else [0,.5]
    ins=np.array([p*(1-b)+b*bgs for b in shares])
    raw,adj,est=predict(ins)
    for i,b in enumerate(shares):
     draws.append(dict(**key,recipe=recipe,share=b,raw=raw[i]-raw[0],adjusted=adj[i]-adj[0],known=raw[i]-raw[0]-lock['atlas']['beta']*b,est=est[i],pure_est=est[0]))
    if row.minimum<30:continue
    if recipe=='Equal':
     change=(rankdata(ins[2])-rankdata(p))/len(ix)
     gs=pd.Series(change,index=ix).reindex(defs.index)*dir0
     gens.append(gs.rename(label+'|'+row.donor))
     for c,g in defs.groupby('class'):
      if c=='missing':continue
      ids0=g.index.intersection(gs.dropna().index)
      classes.append(dict(**key,category=c,genes=len(ids0),aligned=(gs.loc[ids0]>0).mean(),median=gs.loc[ids0].median()))
    if recipe not in ('Equal','Observed'):continue
    for k,(j,fun,a,cutoff) in models.items():
     vec=frac@unit(arr.loc[j].values.T[1:])
     for b in B:
      if not b and (row.donor!=q.iloc[0].donor or recipe!='Equal'):continue
      mix=(1-b)*a+b*vec
      raw0,adj0,est0=fun(mix)
      for nm,vals in [('raw',raw0),('adjusted',adj0),('known',raw0-b*lock[k]['beta'])]:
       numeric.append(dict(**key,recipe=recipe,model=k,share=b,method=nm,**{f'score_{m+1}':v0 for m,v0 in enumerate(vals)}))
       hits=(vals[folds]>=cutoff[:,None])
       rates.append(dict(**key,recipe=recipe,model=k,share=b,method=nm,zero=hits[:,0].mean(),full=hits[:,1].mean(),gap=vals[3:].mean()-vals[:3].mean(),mae=np.mean(abs(est0-b)),zero_bits=''.join('Y' if r else 'N' for r in hits[:,0]),full_bits=''.join('Y' if r else 'N' for r in hits[:,1])))
save(pd.concat(donors),'donor_inclusion')
d=pd.DataFrame(draws);save(d,'external_donors')
out=[]
def med(x):
 q=summary(x);return {k:q[k] for k in ['median','lo','hi']}
for cut in cuts:
 for (lab,rec,b),g in d[(d.minimum>=cut)&(d.share>0)].groupby(['atlas','recipe','share']):
  r=dict(atlas=lab,cut=cut,recipe=rec,share=b,n=len(g),positive=(g.raw>0).sum(),improved=(g.raw.abs()>g.adjusted.abs()).sum(),mae=(g.est-b).abs().mean())
  for k in ['raw','adjusted','known']:
   r.update({k+'_'+kk:vv for kk,vv in med(g[k].values).items()})
   r[k+'_abs']=g[k].abs().median()
  r.update({'gain_'+kk:vv for kk,vv in med((g.raw.abs()-g.adjusted.abs()).values).items()})
  out.append(r)
z=pd.DataFrame(out);save(z,'external_summary')
print(z.query("recipe=='Equal' and share==.5 and cut==30").round(4).to_string(index=False))
d=d[(d.recipe=='Equal')&(d.share==.5)&(d.minimum>=30)]
u=d.groupby(['atlas','source']).agg(n=('raw','size'),positive=('raw',lambda x:(x>0).sum()),median=('raw','median'),adjusted=('adjusted','median'))
save(u.reset_index(),'source_summary')
cl=pd.DataFrame(classes);save(cl,'donor_class_support')
gs=pd.concat(gens,axis=1)
for label in atlases:
 sub=gs.filter(regex='^'+label+r'\|')
 defs[label+'_aligned_share']=(sub>0).sum(axis=1).div(sub.notna().sum(axis=1).replace(0,np.nan))
 defs[label+'_median']=sub.median(axis=1)
save(defs.reset_index(),'gene_transfer')
c=cl.groupby(['atlas','category']).agg(n=('donor','size'),genes=('genes','first'),median_share=('aligned','median'),median_signed_shift=('median','median')).reset_index()
save(c,'class_summary')
r=pd.DataFrame(rates);save(r,'model_folds')
res=[]
for (lab,k,rec,b,nm),g in r.groupby(['atlas','model','recipe','share','method']):
 rr=dict(atlas=lab,model=k,recipe=rec,share=b,method=nm,n=len(g),gap=g.gap.median(),mae=g.mae.mean())
 for j in ['zero','full']:
  a=g[j].values
  val=np.random.default_rng(654).choice(a,(5000,len(a))).mean(axis=1)
  rr[j]=a.mean();rr[j+'_lo'],rr[j+'_hi']=np.quantile(val,[.025,.975])
 res.append(rr)
z=pd.DataFrame(res);save(z,'model_summary')
print(z.query("share==.5 and recipe=='Equal'").round(4).to_string(index=False))

pd.DataFrame(numeric).to_csv(O/'scores.tsv',sep='\t',index=False,float_format='%.17g')
pd.DataFrame(pure_scores).to_csv(O/'libraries.tsv',sep='\t',index=False,float_format='%.17g')
