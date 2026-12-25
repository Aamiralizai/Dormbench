"""Score the fixed comparison compartments for all 29 S4/S5 arms. Usage: summarize.py OUTPUT [CACHE]"""
from common import *
O=Path(sys.argv[1]);t=panel()
full=len(sys.argv)>2
means=pd.read_table((Path(sys.argv[2])/'means.tsv') if full else P/'input/compartment_means.tsv',index_col=0,keep_default_na=False)
arms=pd.read_table(P/'input/arms5.tsv')
if full:
 small=means.loc[means.index.isin(t.symbol)].copy()
 small.to_csv(O/'compartment_means.tsv',sep='\t',lineterminator='\n',float_format='%.12g')
allgenes=[];lead=[];summary=[]
for r in arms.itertuples():
 k=r.preferred_compartment
 g=genes(t,r,means.index)
 h=means.loc[g];assert len(g)==len(set(g))
 c=h['Cancer Epithelial'];u=h[k]
 d=u-c;pos=d.clip(lower=0);L=np.log2((u+.01)/(c+.01))
 b=pd.DataFrame(dict(signature=r.signature,direction=r.direction,gene=g,target=k,log2_ratio=L.values,expr_target=u.values,expr_cancer=c.values,difference=d.values,rank_ratio=L.rank(ascending=False,method='first').astype(int).values,rank_difference=d.rank(ascending=False,method='first').astype(int).values))
 b=b.sort_values('rank_ratio')
 allgenes.append(b);lead.append(b.head(30))
 use=len(h)>=100
 def share(n):return pos.nlargest(n).sum()/pos.sum() if use else np.nan
 summary.append(dict(signature=r.signature,direction=r.direction,n_genes=len(g),comparator=k,n_positive=sum(d>0),frac_genes_higher_in_target=(d>0).mean(),positive_sum=pos.sum(),negative_sum=d.clip(upper=0).sum(),net_sum=d.sum(),positive_share_top10=share(10),positive_share_top50=share(50),concentration_interpretable=use,median_log2_ratio=L.median()))
v=pd.DataFrame(summary);s4=pd.concat(lead)
writer(O,'S4',s4);writer(O,'S5',v);writer(O,'gene_differences',pd.concat(allgenes))
print(v[v.direction.eq('up')].to_string(index=False))
print('PASS')
