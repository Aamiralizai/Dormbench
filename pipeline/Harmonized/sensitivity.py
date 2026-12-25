"""Recompute leave-one-gene and donor analyses with one canonical Wu panel. Usage: sensitivity.py CACHE OUTPUT BOOK"""
from common import *
from scipy import sparse
from scipy.stats import rankdata
I,O=map(Path,sys.argv[1:3])
u=pd.read_table(I/'means.tsv',index_col=0,keep_default_na=False)
m=pd.read_table(I/'labels.tsv')
X=sparse.load_npz(I/'expr.npz').tocsc().astype('float64')
ca=m.cancer.values==1
assert sum(ca)==14941 and sum(~ca)==6630
t=panel();arms=pd.read_table(P/'input/arms13.tsv')
ref=pd.read_excel(sys.argv[3],sheet_name='S3',header=2).set_index(['signature','direction'])
rng=np.random.default_rng(42);summary=[];loo=[];donors=[];boot=[]
def auc(s,y=ca):
 n=int(y.sum())
 return (rankdata(s)[y].mean()-(n+1)/2)/(len(y)-n)
for r in arms.itertuples():
 key=(r.signature,r.direction)
 g=genes(t,r,u.index);n=len(g);assert n==ref.loc[key,'n_genes']
 h=X[:,u.index.get_indexer(g)]
 total=h.sum(axis=1).A1
 obs=auc(total/n)
 print(key,n,'AUROC',obs,'S3 difference',obs-ref.loc[key,'auroc_real'],flush=True)
 assert abs(obs-ref.loc[key,'auroc_real'])<.00002
 row=dict(signature=r.signature,direction=r.direction)
 ld=np.array([auc((total-h[:,j].toarray().ravel())/(n-1)) for j in range(n)])
 j=np.argmax(abs(ld-obs))
 for b in np.argsort(-abs(ld-obs))[:5]:loo.append(dict(**row,gene=g[b],auroc_without=ld[b],delta=ld[b]-obs))
 bs=[]
 for _ in range(10):
  w=np.array([np.bincount(rng.integers(n,size=n),minlength=n) for a in range(100)]).T
  vals=h@w/n
  bs.extend([auc(s) for s in vals.T])
 lo,hi=np.quantile(bs,[.025,.975])
 for z,v in enumerate(bs,1):boot.append(dict(**row,draw=z,auroc=v))
 dd=[]
 for donor in sorted(set(m.donor)):
  keep=(m.donor!=donor).values
  v=auc(total[keep]/n,ca[keep])
  dd.append(dict(**row,donor=donor,auroc_without=v,delta=v-obs))
 donors.extend(dd)
 top=max(dd,key=lambda q:abs(q['delta']))
 vv=np.array([x['auroc_without'] for x in dd])
 near=abs(obs-.5)<=.05
 def crossing(z):return (z-.5)*(obs-.5)<0
 summary.append(dict(**row,n_genes=n,observed=obs,loo_min=ld.min(),loo_max=ld.max(),max_gene_delta=abs(ld[j]-obs),top_gene=g[j],boot_ci_low=lo,boot_ci_high=hi,donor_min=vv.min(),donor_max=vv.max(),max_donor_delta=abs(top['delta']),top_donor=top['donor'],any_gene_flips_sign=bool(not near and crossing(ld).any()),any_donor_flips_sign=bool(not near and crossing(vv).any()),near_null=near,raw_gene_crossings=crossing(ld).sum(),raw_donor_crossings=crossing(vv).sum(),resamples=len(bs)))
for name,records in [('S13',summary),('S14',loo),('S15',donors),('bootstrap',boot)]:writer(O,name,pd.DataFrame(records))
print(pd.DataFrame(summary).to_string(index=False));print('PASS')
