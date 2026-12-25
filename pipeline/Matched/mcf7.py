"""Recalculate the day-30 contrast from Rosano et al. and separate the protein stages."""
from pathlib import Path
import pandas as pd,numpy as np,hashlib,sys
from scipy.stats import pearsonr,spearmanr
P=Path(__file__).resolve().parent;I=P/'input'
book=pd.ExcelFile(sys.argv[1]);O=Path(sys.argv[2]);O.mkdir(exist_ok=True,parents=True)
def save(k,x):
 x.to_csv(O/(k+'.tsv'),sep='\t',index=False,float_format='%.13g',lineterminator='\n')
 print(k,x.shape)
def src(k):
 p=I/f'source{k}.xlsx';b=p.read_bytes()
 assert hashlib.md5(b).hexdigest()=={7:'e72fc96bb2e0f62f41765511e5cfae0f',8:'6ce4e550441eb25aaeb6ccdbf5056d21'}[k]
 print(p.name,hashlib.sha256(b).hexdigest())
 return pd.ExcelFile(p)
q=src(7)
model=pd.read_csv(I/'traditiom_expression.csv',index_col=0,keep_default_na=False)
data=[]
for arm in ['up','down']:
 u=q.parse('Dormancy '+arm.title(),header=1,index_col=0,keep_default_na=False)
 u.index=u.index.astype(str)
 assert set(u.index)==set(model.index[model.direction==arm])
 data.append(u)
x=pd.concat(data).loc[model.index]
assert list(x.columns)==list(model.drop(columns='direction'))
np.testing.assert_allclose(x,model.drop(columns='direction'),rtol=1e-13,atol=1e-13)
print('Verified 1550 genes x 51 columns against original source and classifier inputs.')
s4=book.parse('S4',header=2)
lead=s4[(s4.signature=='TRADITIOM_dormancy')&(s4.direction=='up')].gene.iloc[:30].tolist()
g=pd.DataFrame(index=x.index)
for nm,regex,count in [('baseline',r'^POT\.',3),('untreated_d30',r'^U30\.',2),('tam_d30',r'^T30\.',2),('deprived_d30',r'^AI30\.',2),('untreated_pool',r'^U(30|120|170)\.',7),('treated_pool',r'^(AI|T)(30|60|90)\.',10)]:
 z=x.filter(regex=regex)
 assert z.shape[1]==count
 g[nm]=z.mean(1)
for nm in ['tam','deprived']:
 g[nm+'_minus_untreated_d30']=g[nm+'_d30']-g.untreated_d30
g['combined_d30']=g[['tam_minus_untreated_d30','deprived_minus_untreated_d30']].mean(1)
g['pooled_difference']=g.treated_pool-g.untreated_pool
g.index.name='gene'
h=g.loc[lead].sort_values('combined_d30',ascending=False)
save('S7',h.reset_index())
print(h.iloc[:,-4:].agg(['median','min','max']).to_string())
print('Gene counts higher at day 30', (h.iloc[:,-4:-1]>0).sum().to_dict())
panels={'Endothelial TF':['LMO2','GATA2'],'Endothelial junction':['MMRN2'],'HIF target':['LDHA','ADM','ANKRD37'],'HIF TF':['EPAS1'],'Vasculogenic mimicry':['LAMC2']}
lab={name:k for k,genes in panels.items() for name in genes}
d=g.loc[list(lab)].reset_index();d.insert(0,'panel',d.gene.map(lab))
save('S19',d);print(d[['gene','combined_d30','pooled_difference']].to_string(index=False))
db=src(8)
def get(cell):
 z=db.parse(cell+' ',index_col=0).iloc[3:].astype(float)
 assert len(z)==32 and z.index.is_unique
 return z
m=get('MCF7');t=get('T47D').loc[m.index]
def stage(c):
 if 'POT' in c:return 'baseline'
 if 'TEP' in c:return 'TEP'
 for k in [7,14,30,60]:
  if ' '+str(k)+'.' in c:return 'd'+str(k)
 return 'awake'
vals=[]
for cell,mat in [('MCF7',m),('T47D',t)]:
 for sample in mat:
  for peptide,value in mat[sample].items():vals.append([cell,peptide,sample,stage(sample),value])
v=pd.DataFrame(vals,columns=['cell_line','peptide','sample','stage','L_over_H'])
save('histone_values',v)
print('Stage counts',v.groupby(['cell_line','stage'])['sample'].nunique().to_dict())
def summarize(mat):
 groups=mat.T.groupby([stage(c) for c in mat.columns])
 return groups.mean().T
y=summarize(m)[['baseline','d7','d14','d30','d60','awake','TEP']].copy()
y['dormant']=m[[c for c in m if stage(c) in ['d30','d60']]].mean(1)
y['dormant_over_baseline']=y.dormant/y.baseline
y['awake_over_dormant']=y.awake/y.dormant
y['TEP_over_dormant']=y.TEP/y.dormant
y['pooled_post_over_dormant']=m[[c for c in m if stage(c) in ['awake','TEP']]].mean(1)/y.dormant
y=y.add_prefix('MCF7_').join(summarize(t).add_prefix('T47D_'))
y['T47D_d30_over_baseline']=y.T47D_d30/y.T47D_baseline
y.index.name='peptide'
save('S20',y.reset_index())
print(y.loc['H4K20me3'])
a=np.log2(y.MCF7_dormant_over_baseline);b=np.log2(y.T47D_d30_over_baseline)
print('32 peptide forms, descriptive Pearson r',pearsonr(a,b).statistic,'rank correlation',spearmanr(a,b).statistic)
print('PASS')
