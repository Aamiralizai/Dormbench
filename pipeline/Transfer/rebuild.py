"""Run on a working copy with the five inputs listed in inputs.json."""
from pathlib import Path
import argparse, hashlib, json, shutil, sys, tempfile
base=Path(__file__).resolve().parent
args=argparse.ArgumentParser()
args.add_argument("inputs",type=Path)
args.add_argument("destination",type=Path)
opts=args.parse_args()
tmp=tempfile.TemporaryDirectory()
root=Path(tmp.name)
(root/'src').mkdir()
(root/'inputs').mkdir()
shutil.copyfile(base.parent/'Code/Phases/DormBench_Phase06/src/common.py',root/'src/common.py')
for name,h in json.loads((base/'inputs.json').read_text())['sha256'].items():
 f=opts.inputs/name
 if hashlib.sha256(f.read_bytes()).hexdigest()!=h:raise ValueError("Input differs from reconstruction: "+name)
 shutil.copyfile(f,root/'inputs'/name)
sys.path.insert(0,str(root/'src'))
from common import *
out=opts.destination
out.mkdir(parents=True,exist_ok=True)
sensitivity=[]
from itertools import product
a=read('GSE182606_Raw_FeatureCounts.counts.txt.gz')
x=clean(a.drop(columns=['Geneid','Length']),a.Geneid.map(canonical))
z=x.rank(pct=True);z=z.loc[~z.index.isin(pro|er|markers)]
p=z.filter(regex='^Stiff');cases=[z.filter(regex='^Matrigel'),z.filter(regex='^Soft')]
dest=anchors('MCF7').rank(pct=True);rec=dest.iloc[:,3:].mean(axis=1)-dest.iloc[:,:3].mean(axis=1)
rr=[];lists=[];sub=[]
def panels(g,size):
 return g.sort_values(kind='stable').index.values[:size],(-g).sort_values(kind='stable').index.values[:size]
def value(k):
 down0,up0=k
 h=rec.reindex(up0);l=rec.reindex(down0)
 return h.mean()-l.mean(), h.count(), l.count()
for n in [50,100,200]:
 refs=[]
 for key,other in zip(['Matrigel','Soft'],cases):
  g=p.mean(axis=1)-other.mean(axis=1);k=panels(g,n);refs.append(k)
  for arm,genes in zip(['down','up'],k):
   for gene in genes:lists.append([n,key,arm,gene,g[gene]])
  vals=[]
  for i,j in product(range(3),repeat=2):
   d=p.drop(columns=p.columns[i]).mean(axis=1)-other.drop(columns=other.columns[j]).mean(axis=1)
   vals.append(value(panels(d,n))[0])
   sensitivity.append([n,key,p.columns[i],other.columns[j],vals[-1]])
  sub.append([n,key,*value(k),min(vals),max(vals)])
 for j,arm in enumerate(['down','up']):
  i=set(refs[0][j]);u=set(refs[1][j]);rr.append([n,arm,len(i&u),len(i&u)/len(i|u)])
ranks=pd.DataFrame(lists,columns=['n','reference','arm','gene','shift'])
ranks['rank']=ranks.groupby(['n','reference','arm']).cumcount()+1
ranks['MCF7_change']=ranks.gene.map(rec)
ranks.to_csv(out/'ranked_lists.tsv',sep='\t',index=False,float_format='%.17g')
pd.DataFrame(sensitivity,columns=['n','reference','target_omitted','ref_omitted','MCF7_delta']).to_csv(out/'omissions.tsv',sep='\t',index=False,float_format='%.17g')
tmp.cleanup()
print('Ranked lists and leave-out results exported to',out)
