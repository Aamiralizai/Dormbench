from common import *
import hashlib,json
wu,wm=atlas();train=groups(wm);assert len(train)==13
def filehash(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load_counts(f):
 t=read(f,index_col=0)
 return clean(t,t.index.map(canonical))
def feature_space(label,available):
 ix=wu.index.intersection(available).sort_values()
 if label in ['MCF7','Matrix']:ix=ix.intersection(anchors(label).index)
 return ix
def fit(ix):
 _,weights0,cv=weights(ix,'training',['TRADITIOM']);w=weights0.ravel()
 panel=ix.isin(markers-up-down)
 x=wu.loc[ix]
 a=np.array([profiles(x,d) for d in train]);tum=a[:,0];other=a[:,1:].mean(axis=1)
 base=score(tum,w);delta=np.array([score((1-b)*tum+b*other,w)-base for b in B])
 beta=np.dot(B,delta.mean(axis=1))/np.dot(B,B)
 lo=tum[:,panel].sum(axis=1).mean();hi=other[:,panel].sum(axis=1).mean()
 assert hi>lo and beta>0
 return dict(size=len(ix),up=int((w>0).sum()),down=int((w<0).sum()),markers=int(panel.sum()),beta=float(beta),lo=float(lo),hi=float(hi),index_sha=hashlib.sha256('\n'.join(ix).encode()).hexdigest())
def predictor(ix,params):
 assert len(ix)==params['size'] and hashlib.sha256('\n'.join(ix).encode()).hexdigest()==params['index_sha']
 _,w,_=weights(ix,'TR',['TRADITIOM']);panel=ix.isin(markers-up-down)
 def predict(p):
  est=np.clip((p[...,panel].sum(axis=-1)-params['lo'])/(params['hi']-params['lo']),0,1)
  raw=score(p,w.ravel())
  return raw,raw-est*params['beta'],est
 return predict
def freeze(label,available):
 ix=feature_space(label,available);p=fit(ix)
 return ix,p
def check(label,available,locked):
 ix,p=freeze(label,available)
 for k,v in locked.items():
  if isinstance(v,float):assert np.isclose(v,p[k],atol=1e-12,rtol=1e-10)
  else:assert v==p[k]
 return ix,predictor(ix,locked)
def build(phase,data):
 fn=R/'config'/('frozen_'+phase+'.json')
 lock={'files':{k:filehash(R/k) for k in ['config/plan.md','src/fixed.py','src/common.py','inputs/wu_counts.tsv.gz','inputs/wu_groups.tsv','inputs/signatures_v1_frozen.tsv','inputs/GSE164428_ncbi.tsv.gz','inputs/GSE182606_Raw_FeatureCounts.counts.txt.gz']},'panels':{k:fit(feature_space(k,data)) for k in (['clinical'] if phase=='clinical' else ['atlas','MCF7','Matrix'])}}
 if fn.exists():
  old=json.loads(fn.read_text());assert old['files']==lock['files']
  for k,params in old['panels'].items():check(k,data,params)
 else:fn.write_text(json.dumps(lock,indent=2))
 print(phase,lock['panels'])
def loadlock(key):
 obj=json.loads((R/'config'/('frozen_'+key+'.json')).read_text())
 for k,v in obj['files'].items():assert filehash(R/k)==v
 return obj['panels']
