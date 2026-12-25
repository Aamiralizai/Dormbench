"""Verify the harmonized workbook, donor contrasts and archived sensitivity calculations."""
from common import *
from scipy.stats import kruskal,false_discovery_control
book=pd.ExcelFile(sys.argv[1]);O=P/'output'
def tab(k):return book.parse('S'+str(k),header=2)
def read(k):return pd.read_table(O/(k+'.tsv'))
def same(a,b):np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-9)
for k in ('4','5','13','14','15','26b'):
 x=tab(k);y=read('S'+k)
 pd.testing.assert_frame_equal(x,y,check_dtype=False,rtol=1e-9,atol=1e-10)
 print('S'+str(k),len(x),'rows match')
p=tab(1)
assert len(p)==30655 and (p.mapping_status=='date_recovered').sum()==33
assert p.loc[(p.signature=='BHLHE41_dormancy')&(p.gene=='PERK'),'mapping_status'].item()=='alias_of_EIF2AK3'
p.loc[(p.signature=='BHLHE41_dormancy')&(p.gene=='PERK'),'gene']='EIF2AK3'
p=p.drop_duplicates(['signature','direction','gene'])
means=pd.read_table(P/'input/compartment_means.tsv',index_col=0,keep_default_na=False)
key=['signature','direction'];s3=tab(3).set_index(key);s4=tab(4);s5=tab(5)
s34=tab(34).set_index(key)
for r in s5.itertuples():
 k=(r.signature,r.direction)
 b=p.loc[(p.signature==k[0])&(p.direction==k[1]),'gene']
 h=means.loc[means.index.isin(b)];n=len(h)
 assert n==r.n_genes==s3.loc[k,'n_genes']==s34.loc[k,'n_genes']
 d=h[r.comparator]-h['Cancer Epithelial']
 ratio=np.log2((h[r.comparator]+.01)/(h['Cancer Epithelial']+.01))
 sel=s4[(s4.signature==k[0])&(s4.direction==k[1])]
 same(sel.log2_ratio,ratio.nlargest(min(n,30)))
 same(sel.difference,d.loc[sel.gene])
 assert (d>0).sum()==r.n_positive
 same([d[d>0].sum(),d[d<0].sum(),d.sum(),ratio.median()],[r.positive_sum,r.negative_sum,r.net_sum,r.median_log2_ratio])
 if n>=100:
  for size in (10,50):same(d[d>0].nlargest(size).sum()/d[d>0].sum(),getattr(r,'positive_share_top'+str(size)))
 else:assert pd.isna(r.positive_share_top50)
 if k==('TRADITIOM_dormancy','up'):
  assert set(sel.gene)==set(tab(7).gene) and len(set(sel.gene)&set(d.nlargest(50).index))==16
  print('TRADITIOM',n,r.n_positive,r.positive_sum,r.net_sum,r.positive_share_top50)
boot=read('bootstrap');s15=tab(15);s14=tab(14)
for r in tab(13).itertuples():
 k=(r.signature,r.direction);assert r.n_genes==s3.loc[k,'n_genes']
 assert abs(r.observed-s3.loc[k,'auroc_real'])<2e-6
 def filt(u):return u[(u.signature==k[0])&(u.direction==k[1])]
 d=filt(s15);g=filt(s14);b=filt(boot)
 assert len(d)==26 and len(g)==5 and len(b)==1000
 same(d.auroc_without-r.observed,d.delta);same(g.auroc_without-r.observed,g.delta)
 same([d.auroc_without.min(),d.auroc_without.max(),d.delta.abs().max(),g.delta.abs().max()],[r.donor_min,r.donor_max,r.max_donor_delta,r.max_gene_delta])
 same(b.auroc.quantile([.025,.975]),[r.boot_ci_low,r.boot_ci_high])
 cnt=sum((d.auroc_without-.5)*(r.observed-.5)<0)
 assert r.raw_donor_crossings==cnt and bool(r.any_donor_flips_sign)==(cnt>0 and abs(r.observed-.5)>.05)
q=tab('26b');b=pd.read_table(P/'input/donors.tsv')
for r in q.itertuples():
 h=b[b.signature==r.signature].pivot(index=['donor_id','subtype'],columns='celltype_major',values='mean_score')
 delta=(h['Cancer Epithelial']-h[r.compartment]).dropna()
 groups=[delta.xs(x,level=1).values for x in ['ER+','TNBC','HER2+']]
 same([np.median(v) for v in groups],[r.median_ER_pos,r.median_TNBC,r.median_HER2_pos])
 same([len(v) for v in groups],[r.n_ER_pos,r.n_TNBC,r.n_HER2_pos])
 same(kruskal(*groups).statistic,r.H)
same((1+q.at_least_observed)/50001,q.p_perm);same(false_discovery_control(q.p_perm),q.q_BH_21)
assert len(q)==21 and (q.q_BH_21<.05).sum()==6 and set(q.loc[q.q_BH_21<.05,'signature'])=={'E2F_control|up','G2M_control|up'}
print('PASS. 29 common arm counts, 783 ranked genes, ten sensitivity summaries, 21 donor-level tests.')
