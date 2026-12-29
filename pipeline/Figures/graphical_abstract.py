"""Build the graphical abstract from the study tables and illustration assets."""
from pathlib import Path
from xml.sax.saxutils import escape
import base64, csv, os, shutil, subprocess, sys

P=Path(__file__).resolve().parent
W=P/'Illustrations'
D=Path(sys.argv[1]) if len(sys.argv)>1 else P.parent/'artwork'
D.mkdir(exist_ok=True,parents=True)
def table(i):
 f,=(P.parent/'Tables').glob(f'S{i}_*.tsv')
 with f.open(encoding='utf-8-sig',newline='') as src:
  return list(csv.DictReader(src,delimiter='\t'))
def equal(r):return r['recipe']=='Equal' and float(r['share'])==.5
def result(x):return str(sum(x))+'/'+str(len(x))
rise=[result([float(r['raw'])>0 for r in table(56) if equal(r) and r['atlas']==k and int(r['minimum'])>=30]) for k in ('Global','HTAPP')]
passes=[result([float(r['zero'])<=.05 and float(r['full'])>=.80 for r in table(58) if equal(r) and r['method']==k]) for k in ('adjusted','known')]
pairs=[result([float(r['TRADITIOM'])>0 for r in table(59) if int(r['cut'])==30 and int(r['day'])==k]) for k in (14,180)]
assert rise+passes+pairs==['75/75','16/16','0/4','4/4','21/24','14/16']
ink='#16304b';navy='#122a46';gray='#364f68';teal='#00776f';violet='#614999';blue='#375e9c'
z=[]; add=z.append
add('<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="12.8in" height="5.12in" viewBox="0 0 2000 800">')
add('<title>DormBench and the interpretation of breast cancer dormancy scores</title>')
add('<desc>In simulations with equal nonmalignant RNA shares and a fixed malignant profile, signed TRADITIOM scores rose for all 75 Global Atlas donors and 16 HTAPP biopsies. The two fixed cutoff criteria were met in none of four settings with marker estimates and all four with known fractions by point estimate. Separately, scores in paired FELINE cancer nuclei rose from baseline for 21 of 24 patients at day 14 and 14 of 16 at day 180.</desc>')
def rect(x,y,w,h,c,r=0):
 add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="{r}"/>')
def line(x,y,x2,y2,c,w=2):
 add(f'<path d="M{x},{y} L{x2},{y2}" fill="none" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>')
def t(x,y,s,size=28,c=ink,b=False,a="middle"):
 add(f'<text x="{x}" y="{y}" font-family="Arial" font-weight="{700 if b else 400}" font-size="{size}" fill="{c}" text-anchor="{a}">{escape(s)}</text>')
def vignette(key,box,x,y,w):
 l,top,r,bot=box
 sc=w/(r-l)
 data=base64.b64encode((W/(key+'.png')).read_bytes()).decode()
 add(f'<image id="{key}" x="{x}" y="{y}" width="{w}" height="{(bot-top)*sc}" xlink:href="data:image/png;base64,{data}"/>')
def arrow(x,y,x2):
 line(x,y,x2-10,y,'#536d82',4.8)
 add(f'<path d="M{x2-19} {y-12}l23 12 -23 12 z" fill="#536d82"/>')
def circle(x,y,r,c,outline='none',ww=0):
 add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}" stroke="{outline}" stroke-width="{ww}"/>')
def plus(x,y):
 line(x-13,y,x+13,y,gray,5);line(x,y-13,x,y+13,gray,5)
def up(x,y,c):
 add(f'<path d="M{x} {y+10}v-22 m-9 9 9-9 9 9" fill="none" stroke="{c}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>')
def mark(x,y,ok):
 color=teal if ok else '#aa5054'
 circle(x,y,15,color)
 path='m-7 0 5 5 9 -11' if ok else 'm-5 -5 10 10m-10 0 10-10'
 add(f'<path d="M{x} {y} {path}" fill="none" stroke="#fff" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>')
rect(0,0,2000,800,'white')
t(609,51,'DormBench',34.5,teal,True)
line(732,23,732,55,'#a8bdc6',2)
t(764,51,'Interpreting breast cancer dormancy scores',34.5,navy,True,'start')
rect(28,79,1280,61,'#e3f4f2',9)
rect(1336,79,636,61,'#f0ecfa',9)
t(668,121,'Simulated mixtures with 50% nonmalignant RNA',32,teal,True)
t(1654,121,'Paired biopsies during endocrine therapy',30,violet,True)
line(1322,161,1322,700,'#c7d2df',2)
vignette('tumour',(109,12,673,500),64,161,236)
plus(351,264)
vignette('nonmalignant',(805,34,1460,446),429,163,319)
arrow(813,264,911)
vignette('expression',(57,571,693,991),966,161,304)
vignette('biopsy',(782,540,1520,1012),1477,148,354)
t(184,405,'Malignant cells',29,ink,True)
t(184,441,'Fixed RNA profile',28,gray)
t(588,405,'Equal RNA shares',29,ink,True)
t(588,440,'Fibroblasts, endothelial and immune cells',27,gray)
t(1118,405,'RNA mixture',29,ink,True)
t(1118,441,'Signed TRADITIOM score',27,gray)
t(1654,405,'FELINE trial',29,ink,True)
t(1654,441,'Scores in pooled cancer nuclei',28,gray)
line(47,467,1293,467,'#b8d9d6')
line(1353,467,1954,467,'#d1c8e9')
line(626,488,626,697,'#c7d2df')
t(323,516,'Higher scores after mixing',31,teal,True)
t(975,516,'Settings meeting both cutoff criteria',30,blue,True)
t(1654,516,'Patients with higher scores',31,violet,True)
for row,y in enumerate([580,639]):
 x=100
 up(x,y-11,teal)
 t(128,y,rise[row],34.5,teal,True,'start')
 t(242,y,['Global Atlas donors','HTAPP biopsies'][row],30,ink,False,'start')
 t(683,y,['Marker estimate','Known fraction'][row],29,ink,False,'start')
 for j in range(4):mark(968+47*j,y-11,row==1)
 t(1165,y,passes[row],34.5,blue,True,'start')
 t(1392,y,['Day 14','Day 180'][row],30,ink,False,'start')
 up(1556,y-11,violet)
 t(1583,y,pairs[row],34.5,violet,True,'start')
 cols=int(pairs[row].split('/')[1])//2
 for j in range(2*cols):
  on=j < int(pairs[row].split('/')[0])
  circle(1727+17*(j%cols),y-19+16*(j//cols),5.4,violet if on else 'white',violet,1.8)
t(323,693,'Compared with malignant RNA alone',27,gray)
t(975,693,'≤5% high at 0% target, ≥80% at 100% target',27,gray)
t(1654,693,'Compared with each patient’s baseline',27,gray)
rect(0,726,2000,74,'#DDF3EE')
t(1000,774,'A higher signed TRADITIOM score alone cannot establish reversible dormancy.',33,'#125653',True)
add('</svg>')
(D/'graphical_abstract.svg').write_text('\n'.join(z),encoding='utf8')


candidates=[os.environ.get('INKSCAPE'),shutil.which('inkscape.com'),shutil.which('inkscape'),
            'C:/Program Files/Inkscape/bin/inkscape.com']
exe=next((p for p in candidates if p and Path(p).is_file()),None)
if not exe:
 raise SystemExit('SVG saved. Set INKSCAPE to the Inkscape executable to render PDF and PNG.')
for suffix in ('pdf','png'):
 out=D/('graphical_abstract.'+suffix)
 cmd=[exe,str(D/'graphical_abstract.svg'),'--export-area-page','--export-filename='+str(out)]
 if suffix=='png':cmd.append('--export-dpi=600')
 subprocess.run(cmd,check=True)
