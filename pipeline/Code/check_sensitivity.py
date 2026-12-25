"""Recompute the sensitivity checks using S56, S58, recorded calls, S59, S76 and S81."""
import csv,statistics as st
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'Tables'
def data(n):
 with next(root.glob(n+'*.tsv')).open(encoding='utf8') as f:return list(csv.DictReader(f,delimiter='\t'))
def require(x):
 if not x:raise ValueError('Inconsistent input')
folds=data('model_folds')
summary=data('S58_')
for s in summary:
 rows=[r for r in folds if all(r[k]==s[k] for k in ('method','recipe','atlas','model','share'))]
 require(len(rows)==int(s['n']))
 for col in ('zero','full'):
  bits=[r[col+'_bits'] for r in rows]
  require(all(len(b)==9 and set(b)<=set('YN') for b in bits))
  require(abs(sum(b.count('Y') for b in bits)/(9*len(bits))-float(s[col]))<1e-9)
print('Reconciled',len(summary),'S58 rows to',len(folds),'fold records')
for recipe in ['Equal','Observed']:
 for f in ['0.2','0.5','0.8']:
  for m in ['raw','adjusted','known']:
   rows=[r for r in summary if (r['recipe'],r['share'],r['method'])==(recipe,f,m)]
   require(len(rows)==4)
   print(recipe,f,m,'pass counts out of four at ceilings 5%, 10%, 15%:',*[sum(float(r['zero'])<=c and float(r['full'])>=.8 for r in rows) for c in [.05,.1,.15]])
r=[t for t in folds if (t['atlas'],t['model'],t['recipe'],t['share'],t['method'])==('Global','Matrix','Equal','0.5','adjusted')]
rates=[st.mean(t['full_bits'][j]=='Y' for t in r) for j in range(9)]
print('Global matrix full recovery by split',*[round(x,5) for x in rates])
for atlas in ['Global','HTAPP']:
 r=[t for t in data('S56_') if t['minimum'] and int(t['minimum'])>=30 and t['atlas']==atlas and t['recipe']=='Equal' and t['share']=='0.5']
 print(atlas,'n, increased, reduced absolute shift',len(r),sum(float(t['raw'])>0 for t in r),sum(abs(float(t['adjusted']))<abs(float(t['raw'])) for t in r))
for arm in 'ABC':
 r=[float(t['TRADITIOM']) for t in data('S59_') if t['cut']=='30' and t['arm']==arm and t['day']=='180']
 print('FELINE day 180 arm, n, median',arm,len(r),st.median(r))
ratio=float(data('S81_')[0]['ratio'])
r=data('S76_')
print('Shared ratio, draws, at least as large, magnitude passes',ratio,len(r),sum(float(t['ratio'])>=ratio for t in r),sum(t['passes_magnitude'].lower()=='true' for t in r))

