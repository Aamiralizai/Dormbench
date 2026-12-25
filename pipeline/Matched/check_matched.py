"""Verify the seven updated sheets and reconstruct summaries from sample and cell values."""
import pandas as pd,numpy as np,sys
from pathlib import Path
from scipy.stats import rankdata
p=Path(__file__).resolve().parent
def table(k):return pd.read_table(p/'output'/(k+'.tsv'),float_precision='round_trip')
def same(x,y):np.testing.assert_allclose(x,y,atol=1e-9,rtol=1e-9)
def frame(a,b):pd.testing.assert_frame_equal(a.reset_index(drop=True),b.reset_index(drop=True),check_dtype=False,rtol=1e-9,atol=1e-10)
book=pd.ExcelFile(sys.argv[1])
for k in ['S7','S19','S20','S22','S22b','S35','S35b']:
 a=table(k);b=book.parse(k,header=2)
 if 'cap' in a:a['cap']=a.cap.replace('none','inf').astype(float);b['cap']=b.cap.replace('none','inf').astype(float)
 frame(a,b)
 print(k,len(a),'rows match')
x=pd.read_csv(p/'input/traditiom_expression.csv',index_col=0,keep_default_na=False)
for k in ['S7','S19']:
 t=table(k);u=x.loc[t.gene]
 def avg(names):return u[[c for c in u if c.split('.')[0] in names]].mean(axis=1).to_numpy()
 ref=avg(['U30'])
 for arm,n in [('T30','tam'),('AI30','deprived')]:
  q=avg([arm])-ref;same(t[n+'_minus_untreated_d30'],q)
  if k=='S7':assert (q>0).all()
 same(t.combined_d30,avg(['AI30','T30'])-ref)
 same(t.pooled_difference,avg(['AI30','AI60','AI90','T30','T60'])-avg(['U30','U120','U170']))
s=table('S20').set_index('peptide');a=table('histone_values')
assert a.L_over_H.isna().sum()==4
def mean(line,*stages):return a[(a.cell_line==line)&a.stage.isin(stages)].groupby('peptide').L_over_H.mean().loc[s.index]
m=mean('MCF7','d30','d60')
same(m/mean('MCF7','baseline'),s.MCF7_dormant_over_baseline)
same(mean('T47D','d30')/mean('T47D','baseline'),s.T47D_d30_over_baseline)
for name,labels in [('awake',['awake']),('TEP',['TEP']),('pooled_post',['awake','TEP'])]:
 same(mean('MCF7',*labels)/m,s['MCF7_'+name+'_over_dormant'])
print('Histone correlation',np.corrcoef(np.log2(s.MCF7_dormant_over_baseline),np.log2(s.T47D_d30_over_baseline))[0,1])
t=table('S22b');u=table('S35');v=table('S35b')
assert len(t)==140 and len(u)==20 and (u.projected==200).all()
same(t.train_gap,abs(t.train_auc-.5))
assert set(t.groupby('donor').train_gap.idxmin())==set(t.index[t.selected==1])
frame(t[t.selected==1].drop(columns='selected').astype({'cap':float}),u)
for r in table('S22').itertuples():
 h=t[t.cap==r.cap];assert len(h)==20 and r.selected_count==h.selected.sum()
 for k in ['positive','equal_signed','weighted']:
  same(h[k+'_auc'].mean(),getattr(r,k+'_mean'));same((h[k+'_auc']-.5).abs().mean(),getattr(r,k+'_abs_gap'))
cells=table('held_out_scores');w=table('weights')
for r in u.itertuples():
 h=cells[cells.donor==r.donor];g=w[w.donor==r.donor]
 assert len(g)==g.wu.nunique()==200 and (g.coefficient>0).sum()==r.positive and g.specificity.max()<=r.cap+1e-10
 pos=h.cancer.eq(1);n=sum(pos);f=sum(~pos)
 assert n==r.n_cancer and f==r.n_stroma
 for k in ['positive','equal_signed','weighted']:
  auc=(rankdata(h[k])[pos].sum()-n*(n+1)/2)/(n*f)
  same(auc,getattr(r,k+'_auc'))
same(u.weighted_auc-u.equal_signed_auc,u.weighted_minus_equal)
same(abs(u.weighted_auc-.5)-abs(u.equal_signed_auc-.5),u.absolute_gap_change)
for r in v.itertuples():
 y=u[r.measure];om=[y.drop(i).mean() for i in u.index]
 same([y.mean(),y.median(),y.min(),y.max(),min(om),max(om),abs(y-r.reference).mean()],[r.mean,r.median,r.minimum,r.maximum,r.omit_one_min,r.omit_one_max,r.mean_absolute_distance])
 assert sum(y<r.reference)==r.below_reference and sum(y>r.reference)==r.above_reference
print('PASS. Matched expression, stage contrasts, 140 fits, 60 rank AUROCs, 20 selected caps and donor summaries.')
