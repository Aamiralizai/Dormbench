from pathlib import Path
import sys,hashlib,gzip
import concurrent.futures as cf
BASE='https://ftp.ncbi.nlm.nih.gov/geo/'
urls={k:BASE+'series/'+k[:-3]+'nnn/'+k+'/matrix/'+k+'_series_matrix.txt.gz' for k in ['GSE111563','GSE59515']}
urls['GPL10558']=BASE+'series/GSE111nnn/GSE111563/soft/GSE111563_family.soft.gz'
def fetch(root):
 import requests
 root.mkdir(parents=True,exist_ok=True)
 def one(q):
  k,url=q
  path=root/url.split('/')[-1]
  if k=='GPL10558':
   path=root/'platform.txt'
   if not path.exists():
    with requests.get(url,stream=True,timeout=100) as r:
     r.raise_for_status()
     with gzip.GzipFile(fileobj=r.raw) as z:
      lines=[]
      for line in z:
       if lines or line.startswith(b'!platform_table_begin'):lines.append(line)
       if line.startswith(b'!platform_table_end'):break
      assert lines[-1].startswith(b'!platform_table_end')
      path.write_bytes(b''.join(lines))
  elif not path.exists():
   r=requests.get(url,timeout=100)
   r.raise_for_status()
   assert r.content[:2]==b'\x1f\x8b'
   path.write_bytes(r.content)
  return k,path
 with cf.ThreadPoolExecutor(3) as pool: data=dict(pool.map(one,urls.items()))
 for k,p in data.items():print(k,p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest(),urls[k])
 return data
if __name__=='__main__':fetch(Path(sys.argv[1]))
