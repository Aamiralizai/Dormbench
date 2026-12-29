"""Verify the GSE241252 design against the series SOFT file listed in the Phase 7 source registry."""
import gzip,re,hashlib,sys,csv
from pathlib import Path
from collections import Counter
p=Path(sys.argv[1])
assert hashlib.sha256(p.read_bytes()).hexdigest()=='b24016ff900a03bffbbbabe6352b5780b4c01080c210906778f96cb8aea0d95f'
lines=gzip.open(p,'rt').read().splitlines()
rows=[]
for line in lines:
 if line.startswith('^SAMPLE = '):gsm=line.split()[-1]
 if line.startswith('!Sample_title ='):
  time,drug,bio,run=re.search(r'cells,(8[Hh]r|Day\d+)(,?plusDox)?,Bio(\d+),run(\d+)$',line.replace(' ','')).groups()
  key=(('R' if drug else 'D')+time[3:] if time.startswith('Day') else 'H8')+'_'+bio
  rows.append([gsm,key,run])
c=Counter(t for _,t,_ in rows)
assert len(rows)==60 and len(c)==50
assert set(c)=={k+'_'+str(i) for k in 'D0 H8 D1 D3 D7 D14 D28 R7 R14 R28'.split() for i in range(1,6)}
with open(sys.argv[2],'w',newline='') as f:
 w=csv.writer(f,delimiter='\t')
 w.writerow(['GSM','condition_Bio','run'])
 w.writerows(rows)
print('Verified SOFT SHA256, 60 records, 5 Bio labels, 10 conditions, runs per label and condition',Counter(c.values()))
