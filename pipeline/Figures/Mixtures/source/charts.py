"""Build scientific figure plates from saved table extracts. Run with Python, pandas, NumPy and Inkscape."""
from pathlib import Path
import subprocess,math,sys,html
import pandas as pd,numpy as np
base=Path(__file__).resolve().parents[1];D=base.parents[1]/'Tables';F=base/'source'/'input';F.mkdir(exist_ok=True)
def load(i):return pd.read_table(next(D.glob(f'S{i}_*.tsv')))
N='#102940';T='#007C77';C='#C44652';B='#445DB6';G='#536878';P='#FCFBF7';L='#D4DEDC';O='#AE6620';A='#B7E4D9';W='#FFFFFF'
def t(x,y,s,size=24,c=N,b=400,align='start',serif=False,space=0):
 font='Liberation Serif' if serif else 'Arial'
 z.append(f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" letter-spacing="{space}" fill="{c}" font-weight="{b}" text-anchor="{align}">{html.escape(str(s))}</text>')
def path(d,c=N,w=2,f='none',opt=''):z.append(f'<path d="{d}" fill="{f}" stroke="{c}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round" {opt}/>')
def line(x,y,a,b,c=L,w=2,opt=''):path(f'M{x} {y} L{a} {b}',c,w,opt=opt)
def circ(x,y,r,f,c='none',w=1):z.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{f}" stroke="{c}" stroke-width="{w}"/>')
def rect(x,y,w,h,c,r=0):z.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>')
def polar(x,y,r,a):return x+math.cos(a)*r,y+math.sin(a)*r
tau=2*math.pi
# All plates are designed for full text width. Colours are redundant with marks or labels.
P=W; pale='#EDF5F5';B='#4F5297'
def begin(w=1440,h=1100):
 global z
 z=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'];rect(0,0,w,h,W)
def end(name):
 f=F/(name+'.svg');f.write_text('\n'.join(z+['</svg>']), encoding="utf-8")
 for ext in ['pdf','png']:
  subprocess.run(['inkscape',str(f),'--export-filename='+str(f.with_suffix('.'+ext))]+(['-w','3500'] if ext=='png' else []),check=True)
def tt(x,y,v,s=23,c=N,b=600):t(x,y,v,s,c,b,'middle')
def label(x,y,i,s):
 t(x,y,i,34,T,900);t(x+52,y,s,32,N,800)
def fmt(v,n=4):return f'{v:+.{n}f}'.replace('-','−')
def diamond(x,y,r,c):path(f'M{x} {y-r}l{r} {r} -{r} {r} -{r} -{r}Z',c,1,c)
def close(a,b):np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-8)
def tint(v,lim=.1):
 c=np.array([241,244,246]);s=T if v>0 else '#B13F50';p=np.array([int(s[j:j+2],16) for j in (1,3,5)])
 return '#%02x%02x%02x'%tuple(np.rint(c+(p-c)*min(abs(v)/lim,1)).astype(int))
def scale(x,y,lim):
 for i in range(51):rect(x+6*i,y,6.2,20,tint((i-25)*lim/25,lim))
 for j,u in enumerate(['−%.2f'%lim,'0','+%.2f'%lim]):tt(x+j*153,y+49,u,21,G)
def tissue():
 begin()
 source=load(56);a=source[(source.recipe=='Equal')&(source.share==.5)&(source['minimum']>=30)]
 for j,(atlas,x,title) in enumerate([('Global',32,'Global Atlas excluding Wu'),('HTAPP',1012,'HTAPP')]):
  v=a[a.atlas==atlas].sort_values(['raw','donor']);n=len(v)
  label(x,57,'AB'[j],title+'  (n = '+str(n)+')')
  y0=401;u=x+(100 if j==0 else 96);w=803 if not j else 282
  for k in [-.1,-.05,0,.05,.1]:
   y=y0-k*2400;line(u-10,y,u+w+10,y,'#82949E' if k==0 else L,2.5 if k==0 else 1.5)
   t(u-21,y+7,fmt(k,2) if k else '0',22,G,500,'end')
  for i,row in enumerate(v.itertuples()):
   xx=u+w*i/(n-1);y1=y0-2400*row.raw;y2=y0-2400*row.adjusted
   line(xx,y1,xx,y2,'#96B1BE',2.3);circ(xx,y1,4.6,T);rect(xx-4.4,y2-4.4,8.8,8.8,B if row.adjusted>=0 else C)
  tt(u+w/2,687,'Donors ranked by raw change',22,G,500)
 circ(45,109,7,T);t(62,116,'Unadjusted',23,N,600);rect(271,102,14,14,B);t(300,116,'Adjusted ≥ 0',23);rect(514,102,14,14,C);t(542,116,'Adjusted < 0',23)
 t(1404,116,'Δ score = mixture − malignant profile alone',24,G,600,'end')
 line(25,722,1415,722);label(32,774,'C','Median change at 50% nonmalignant RNA')
 for x,l in zip([166,512,829,1060,1293],['Collection','Unadjusted (95% CI)','Adjusted','Adjusted |Δ|','Smaller |Δ|']):tt(x,835,l,24,G,700)
 for j,atlas in enumerate(['Global','HTAPP']):
  r=load(57).query("atlas==@atlas and cut==30 and recipe=='Equal' and share==.5").iloc[0]
  g=a[a.atlas==atlas];close([len(g),g.raw.median(),g.adjusted.median(),g.adjusted.abs().median(),(g.raw.abs()>g.adjusted.abs()).sum()],[r.n,r.raw_median,r.adjusted_median,r.adjusted_abs,r.improved])
  y=894+61*j
  if not j:rect(20,y-37,1390,56,pale,6)
  for x,l in zip([166,512,829,1060,1293],['Global without Wu' if not j else 'HTAPP',f'{fmt(r.raw_median)} ({r.raw_lo:.4f}–{r.raw_hi:.4f})',fmt(r.adjusted_median),f'{r.adjusted_abs:.4f}',f'{int(r.improved)}/{int(r.n)}']):tt(x,y,l,24,N,700)
 t(33,1025,'Each line connects two values for one donor. All unadjusted changes were positive.',24,N,500)
 t(33,1070,'|Δ| denotes absolute change. The last column counts donors with smaller absolute changes after adjustment.',23,G,500)
 end('Figure_03_Donor_mixtures')
def treatment():
 begin()
 label(18,47,'A','Percentage of simulated mixtures meeting the score cutoff after adjustment')
 t(26,100,'Nonmalignant RNA represents 50% of each mixture. Target share refers to the remaining malignant RNA.',24,G)
 s=load(58).query('recipe=="Equal" and share==.5 and method=="adjusted"');assert len(s)==4
 f=pd.read_table(D/'model_folds.tsv').query('recipe=="Equal" and share==.5 and method=="adjusted"')
 t(25,169,'Background',24,N,800);t(240,169,'Model',24,N,800)
 for j,(k,th,ttl) in enumerate([('zero',.05,'0% target   ·   criterion ≤5%'),('full',.80,'100% target   ·   criterion ≥80%')]):
  x=487+j*490;tt(x+189,169,ttl,25,N,800)
  for v in [0,.25,.5,.75,1]:
   a=x+v*295;line(a,195,a,436,L,1.6);tt(a,468,str(round(100*v)),21,G)
  a=x+th*295;line(a,195,a,436,G,2.5,'stroke-dasharray="6 5"')
  for i,r in enumerate(s.itertuples()):
   y=225+i*62;v=getattr(r,k);lo=getattr(r,k+'_lo');hi=getattr(r,k+'_hi');yes=v<=th if not j else v>=th
   u=f[(f.atlas==r.atlas)&(f.model==r.model)]
   assert len(u)==r.n;close(np.mean([b.count('Y')/9 for b in u[k+'_bits']]),v)
   close(np.quantile(np.random.default_rng(654).choice(u[k].values,(5000,len(u))).mean(axis=1),[.025,.975]),[lo,hi])
   if not j:
    t(25,y+7,('Global' if r.atlas=='Global' else 'HTAPP')+f' (n = {r.n})',23,N,600)
    t(240,y+7,'MCF7' if r.model=='MCF7' else 'MDA-MB-231',23,N,600)
   col=T if yes else C;line(x+lo*295,y,x+hi*295,y,col,4)
   for b in [lo,hi]:line(x+b*295,y-8,x+b*295,y+8,col,3)
   if yes:circ(x+v*295,y,9,col)
   else:diamond(x+v*295,y,10,col)
   t(x+425,y+8,f'{100*v:.2f}%',25,col,800,'end')
 circ(42,518,8,T);t(61,525,'Meets criterion',23);diamond(290,518,9,C);t(310,525,'Misses criterion',23)
 t(1410,525,'Lines show 95% donor bootstrap intervals. Dashed lines mark criteria.',23,G,500,'end')
 line(18,562,1420,562);label(18,617,'B','Within-patient TRADITIOM changes in FELINE cancer nuclei')
 t(25,665,'Follow-up minus baseline   ·   one column per patient',24,G,600)
 d=load(59).query('cut==30').pivot(index='patient',columns='day',values='TRADITIOM')
 d=d.assign(grp=np.where(d[14].isna(),2,np.where(d[180].isna(),1,0))).sort_values(['grp',14])
 assert d.grp.value_counts().to_dict()=={0:15,1:9,2:1}
 raw=pd.read_table(D/'patient_scores.tsv');r=raw[raw.nuclei>=30].pivot(index='patient',columns='days treated',values='TRADITIOM')
 for j,(ix1,ix2,txt) in enumerate([(0,14,'Both visits (15)'),(15,23,'Day 14 only (9)'),(24,24,'Day 180 only (1)')]):
  left=221+39*ix1;right=221+39*ix2
  line(left-15,745,right+15,745,G,2)
  if j==2:line(left,745,left+30,716,G,2);t(left+40,720,txt,21,G,700)
  else:tt((left+right)/2,727,txt,22,G,700)
 for j,day in enumerate([14,180]):
  y=798+j*91;t(24,y+8,'Day '+str(day),28,N,700)
  actual=(r[day]-r[0]).dropna()
  assert set(actual.index)==set(d[day].dropna().index);close(actual,d.loc[actual.index,day])
  summary=load(60).query('score=="TRADITIOM" and cut==30 and day==@day').iloc[0]
  close([actual.median(),len(actual),sum(actual>0)],[summary['median'],summary.n,summary.positive])
  for ix,v in enumerate(d[day]):
   x=221+ix*39
   if pd.isna(v):
    path(f'M{x-7} {y-7} l14 14 M{x-7} {y+7} l14 -14','#7D8D96',3);continue
   rect(x-16.5,y-34,33,68,tint(v,.15),16)
   tt(x,y+8,'+' if v>0 else '−',22,W if abs(v)>.075 else N,900)
  t(1413,y+8,f'{sum(actual>0)}/{len(actual)} increased',24,N,700,'end')
 scale(66,996,.15);t(438,1012,'×   No eligible pair',23,G,600)
 t(1414,1012,'Median Δ at day 14, +0.0460   |   Day 180, +0.0425',24,N,700,'end')
 t(1414,1062,'Spearman ρ with inverse G2M     0.925 and 0.924, respectively',22,G,600,'end')
 end('Figure_04_Mixtures_and_FELINE')
def reentry():
 begin()
 label(18,47,'A','HER2-dependent mouse cultures   ·   227-gene score relative to day 0')
 d=load(63).query('mode=="primary" and study=="Mouse"').set_index('sample').C227
 a=np.array([[d[g+'_'+str(k)] for g in ['D0','H8','D1','D3','D7','D14','D28','R7','R14','R28']] for k in range(1,6)])
 u=a-a[:,0,None]
 for x1,x2,txt,col in [(138,979,'Withdrawal time course',T),(1014,1410,'After HER2 reinduction',B)]:
  tt((x1+x2)/2,107,txt,25,col,800);line(x1,129,x2,129,col,3)
 for j,g in enumerate(['Day 0','8 h','Day 1','Day 3','Day 7','Day 14','Day 28','Day 7','Day 14','Day 28']):
  x=195+121*j if j<7 else 1077+134*(j-7)
  tt(x,169,g,23,N,700)
  for i in range(5):
   y=216+54*i;v=u[i,j]
   if not j:t(26,y+8,'Block '+str(i+1),23,N,600)
   rect(x-56,y-23,112,46,tint(v),7);tt(x,y+8,fmt(v,3) if j else '0',24,W if abs(v)>.055 else N,700)
 scale(68,483,.10);t(1413,515,'Reinduction columns refer to the matched withdrawal days.',23,G,600,'end')
 line(18,555,1418,555)
 label(18,607,'B','Mean changes in mouse cultures and human comparison groups')
 b=load(64).query('mode=="primary"').pivot(index='bio',columns='endpoint',values='C227')
 entry=u[:,4:7].mean(axis=1);react=u[:,7:].mean(axis=1)-entry
 close(entry,b.entry);close(react,-b.reversal)
 comparisons=[('Mouse, late − day 0',entry),('Mouse, reinduced − late',react)]
 h=load(66).query('mode=="primary" and score=="C227"')
 assert list(h.contrast)==['Doxo','Cisplatin','Palbo','LowSerum','HD','SS','FLOW']
 for st,r in zip(['MCF7, doxorubicin','MCF7, cisplatin','MCF7, palbociclib','BJ-5ta, low serum','HUVEC, high density','HUVEC, low serum','HUVEC, flow'],h.itertuples()):
  mat=load(63).query('mode=="primary"');mat=mat[mat.study==r.study]
  get=lambda k:mat[mat['sample'].str.startswith(k+'_')].C227.values
  diff=(get(r.contrast)[:,None]-get(r.control)[None,:]).flatten()
  assert len(diff)==9;close([diff.mean(),diff.min(),diff.max()],[r.shift,r.pair_min,r.pair_max]);comparisons.append((st,diff))
 for k in [-.10,-.05,0,.05,.10,.15,.20]:
  xx=650+2380*k;line(xx,679,xx,1012,G if not k else L,2 if not k else 1.5)
  tt(xx,661,fmt(k,2) if k else '0',21,G)
 t(1400,661,'Mean Δ',22,G,800,'end')
 for i,(txt,vs) in enumerate(comparisons):
  y=697+i*37;co=T if i<2 else C if i<5 else B
  t(26,y+8,txt,23,N,600);xx=650+2380*vs.mean()
  lo,hi=650+2380*min(vs),650+2380*max(vs)
  line(lo,y,hi,y,co,4)
  for xi in [lo,hi]:line(xi,y-8,xi,y+8,co,2.7)
  if i<2:circ(xx,y,8,co)
  else:diamond(xx,y,9,co)
  t(1400,y+8,fmt(vs.mean()),24,co,800,'end')
 t(24,1080,'Ranges span five mouse blocks or nine pairwise differences for each human comparison. Each human group has three samples.',22,G)
 end('Figure_05_Reinduction')
if __name__=='__main__':
 tissue();treatment();reentry()
