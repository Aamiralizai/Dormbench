"""Read-only verification of recovered outputs against the supplied workbook. Requires openpyxl."""
from pathlib import Path
import sys, openpyxl
base=Path(__file__).resolve().parents[1]
root=base/'Recovered/docs/revision'
w=openpyxl.load_workbook(sys.argv[1],read_only=True,data_only=True)
tabs=[w[n] for n in 'S39 S39b S39c S39d S39e S40 S40b S40c S41 S41b S41c S41d S42 S42b S42c'.split()]
import csv, math, gzip
def csvrows(path):
 with (gzip.open if path.endswith(".gz") else open)(root/path,"rt",encoding="utf-8-sig",newline="") as f:return list(csv.reader(f))
def compare(s,expected,header=True):
 rows=[tuple(r)+(None,)*(len(expected[0])-len(r)) for r in list(w[s].values)[2 if header else 3:]]
 if s=='S3':rows=[r[:len(expected[0])] for r in rows]
 if s.startswith('S40'): expected=[['Bassez' if v=='Global' else v for v in row] for row in expected]
 if s in ('S39','S39b','S39c'):
  k={'S39':4,'S39b':5,'S39c':3}[s];rows.sort(key=lambda r:r[:k]);expected.sort(key=lambda r:r[:k])
 def same(x,y):
  if str(x)==str(y) or (x is None and y in ('','NA')):return True
  try:return math.isclose(float(x),float(y),rel_tol=1e-12,abs_tol=0)
  except:return False
 diffs=[(i,j,x,y) for i,(r,t) in enumerate(zip(rows,expected)) for j,(x,y) in enumerate(zip(r,t)) if not same(x,y)]
 if diffs or len(rows)!=len(expected) or any(len(r)!=len(t) for r,t in zip(rows,expected)):raise ValueError((s,len(rows),len(expected),diffs[:3]))
 print(s,len(rows)-int(header),'records matched')
for s,name in zip(tabs[3:],['reference_extension/secchia_phase_fractions','disjoint_g2m','scoring_benchmark/contrast_summary','scoring_benchmark/donor_contrasts','scoring_benchmark/paired_methods','cross_cancer/summary','cross_cancer/matched_null','cross_cancer/paired_effects','fixed_target/cross_cancer_summary','confoundr_breast/paired_summary','confoundr_breast/enrichment','confoundr_breast/patient_scores']):
 compare(s.title,csvrows(name+'.csv'))

ss=[];dd=[];gg=[]
for atlas,n,neg,_,__,med,lo,hi in csvrows("fixed_target/validation_summary.csv")[1:]:
 ss.append(('WI-38',atlas,'common breast','full',n,neg,med,lo,hi))
for arm,n,med,_,__,neg,lo,hi in csvrows("fixed_target/paired_summary.csv")[1:]:
 ss.append(('WI-38','Wu','discovery','full' if arm=='all_genes' else 'top100',n,neg,med,lo,hi))
for atlas,donor,v1,v2,dx in csvrows("fixed_target/validation_pairs.csv")[1:]:
 dd.append(('WI-38',atlas,'common breast','full',donor,v1,v2,dx))
corr={(c,d):v for c,m,_,d,__,x,y,v in csvrows("fixed_target/donor_correlations.csv")[1:] if m=='common_disjoint'}
for donor,d1,d2 in csvrows("fixed_target/paired_differences.csv")[1:]:
 for arm,suffix,d in [('full','',d1),('top100','_top100',d2)]:
  dd.append(('WI-38','Wu','discovery',arm,donor,corr['vs_asynchronous'+suffix,donor],corr['vs_quiescent'+suffix,donor],d))
for strain,pre,paired in [('LF1','independent_fixed_target/','paired_donors'),('GM07492','reference_extension/secchia_','transfer_donors')]:
 for atlas,arm,n,neg,_,__,med,lo,hi in csvrows(pre+'transfer_summary.csv')[1:]:
  ss.append((strain,atlas,'common breast',arm,n,neg,med,lo,hi))
 for atlas,arm,donor,v1,v2,dx in csvrows(pre+paired+'.csv')[1:]:
  dd.append((strain,atlas,'common breast',arm,donor,v1,v2,dx))
for strain,pre in [('WI-38','fixed_target'),('LF1','independent_fixed_target')]:
 for ref,gene,arm,fc,fdr in csvrows(pre+'/refit_arms.csv')[1:]:
  gg.append((strain,ref.removeprefix('vs_'),gene,arm,fc,fdr))
sec={r[0]:r for r in csvrows('reference_extension/secchia_tested_genes.csv.gz')[1:]}
for ref,idx in [('growing',2),('starved',5)]:
 for gene,_,arm in csvrows('reference_extension/secchia_recovery_vs_'+ref+'.csv')[1:]:
  gg.append(('GM07492',ref,gene,arm,sec[gene][idx],sec[gene][idx+2]))
for s,e in [('S39',ss),('S39b',dd),('S39c',gg)]:compare(s,e,False)

for s,n in [('S3','wp2e_null_control'),('S34','wp2n_module_null')]:compare(s,csvrows('../../Run_records/results/'+n+'.csv'))
w.close()

