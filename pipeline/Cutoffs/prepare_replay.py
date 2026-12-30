"""Prepare a working copy for a complete public-input replay. Arguments are source folder and new run folder."""
from pathlib import Path
import sys,shutil,hashlib,tarfile,json,csv,os,subprocess
P=Path(__file__).resolve().parent
root=P.parent
I=Path(sys.argv[1]).resolve();R=Path(sys.argv[2]).resolve()
code=root/'Code'/'Phases'
shutil.copytree(code/'DormBench_Phase06',R)
src=R/'src';data=R/'inputs';data.mkdir(exist_ok=True);out=R/'results';out.mkdir(exist_ok=True)
records=list(csv.DictReader((R/'config/sources.tsv').open(encoding='utf8'),delimiter='\t'))
lookup={r['name']:r['sha256'] for r in records}
wu='GSE176078_Wu_etal_2021_BRCA_scRNASeq.tar.gz'
lookup[wu]='c64894a9d50ec8af645b97e3e2685bde9389da24ef0004e9f66f9114c6474f57'
def digest(f):
 with f.open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()
for n,h in lookup.items():
 if n==wu or n.endswith('.h5ad') or n.startswith(('GSE164428','GSE182606','hgnc_complete','hallmark.gmt')):
  f=I/n;value=digest(f);print(n,value,flush=True)
  if n.startswith('hgnc'):
   expected='fc4222387a3a348f28f535ceb61155ac4924812ce980af51b7a36c9db09a2165'
   if value!=expected:
    raise ValueError(f'HGNC snapshot mismatch. Expected {expected}, got {value}. Use the recorded replay snapshot. See Cutoffs/README.md for verification from stored inputs.')
  else:assert value==h,n
  if n!=wu and not n.endswith('.h5ad'):shutil.copy2(f,data/n)
shutil.copy2(next((root/'Tables').glob('S61_*')),out/'development_classes.tsv')
shutil.copy2(code/'DormBench_Phase05/src/00_aggregate.py',src)
shutil.copy2(P/'replay_scores.py',src)
with (data/'signatures_v1_frozen.tsv').open('w',encoding='utf8') as f:
 f.write('signature\tdirection\tgene\n')
 for r in csv.DictReader((out/'development_classes.tsv').open(encoding='utf8'),delimiter='\t'):
  f.write('TRADITIOM_dormancy\t'+r['arm']+'\t'+r['gene']+'\n')
 for r in csv.DictReader((root/'Bulk/signature_panel.csv').open(encoding='utf8')):
  if r['signature']!='TRADITIOM_dormancy':f.write(r['signature']+'\t'+r['direction']+'\t'+r['gene']+'\n')
with tarfile.open(I/wu) as t:t.extractall(R,filter='data')
os.environ['OPENBLAS_NUM_THREADS']='1'
for script,args in [('00_aggregate.py',[R/'Wu_etal_2021_BRCA_scRNASeq']),('aggregate.py',[next(I.glob('173f9d7a-*.h5ad'))]),('global_atlas.py',[next(I.glob('0fbf6fa3-*.h5ad'))]),('replay_scores.py',[])]:
 subprocess.run([sys.executable,'-B',str(src/script),*map(str,args)],check=True)
subprocess.run([sys.executable,str(P/'check_decisions.py'),str(out)],check=True)
