"""Graphical abstract. Requires Python, pandas, Inkscape and Arial."""
from pathlib import Path
from html import escape
import pandas as pd,subprocess
P=Path(__file__).resolve().parent
def tab(n):return pd.read_table(next((P.parent/'Tables').glob(f'S{n}_*tsv')))
v=tab(56);a=v[(v.recipe=='Equal')&(v['minimum']>=30)&(v.share==.5)]
b=tab(58).query("recipe=='Equal' and share==0.5")
c=tab(59).query("cut==30")
assert (a.raw>0).all()
z=['<svg xmlns="http://www.w3.org/2000/svg" width="10in" height="4in" viewBox="0 0 1500 600"><title>DormBench tests the interpretation of breast cancer dormancy scores</title>']
navy='#102940';teal='#007873';blue='#4457A4';red='#B64B3E';soft='#D2E2E6';gray='#496074'
def rect(x,y,w,h,color):z.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')
def t(x,y,what,size=26,co=navy,bold=False):
 z.append(f'<text x="{x}" y="{y}" font-family="Arial" font-weight="{700 if bold else 400}" font-size="{size}" fill="{co}">{escape(str(what))}</text>')
def circle(x,y,r,co,fill):
 z.append(f'<circle cx="{x}" cy="{y}" r="{r}" stroke="{co}" stroke-width="3" fill="{fill}"/>')
rect(0,0,1500,600,'white')
t(42,54,'DormBench',33,teal,True); t(270,54,'What can raise a breast cancer dormancy score?',33,navy,True)
rect(42,82,1416,2,soft)
for x in (496,1003):rect(x,119,2,331,soft)
for i,(x,co,title,lines) in enumerate([(42,teal,'Fixed malignant profile',['Half the RNA came from','nonmalignant cells.']), (534,blue,'50% background RNA',['Zero target ≤5% high calls.','Full target ≥80% high calls.']), (1040,red,'Paired cancer nuclei',['Changes from baseline during','endocrine treatment in FELINE.'])]):
 t(x,143,title,29,co,True)
 for j,txt in enumerate(lines):t(x,191+33*j,txt,26,gray)
for i,(key,label) in enumerate([('Global','Global Atlas'),('HTAPP','HTAPP')]):
 n=len(a[a.atlas==key]);y=278+103*i
 t(42,y,label,25,navy,True);t(318,y,f'{n}/{n} higher',25,teal,True)
 for j in range(n):rect(42+16.8*(j%25),y+15+15*(j//25),12,10,teal)
for i,(method,name) in enumerate([('adjusted','Estimated RNA fraction'),('known','Known RNA fraction')]):
 q=b[b.method==method];n=((q.zero<=.05)&(q.full>=.80)).sum();y=278+103*i
 t(533,y,name,25,navy,True)
 for j in range(4):
  x=552+j*52;circle(x,y+41,16,blue,blue if j<n else 'white')
  if j<n:z.append(f'<path d="M{x-8} {y+41}l6 6 10 -12" fill="none" stroke="white" stroke-width="3"/>')
 t(745,y+50,f'{n}/4 passed both',25,blue,True)
for i,day in enumerate([14,180]):
 h=c[c.day==day];n=(h.TRADITIOM>0).sum()
 y=278+103*i
 t(1040,y,f'Day {day}',25,navy,True);t(1304,y,f'{n}/{len(h)} higher',25,red,True)
 for j in range(len(h)):
  x=1049+17*j;circle(x,y+39,5.25,red if j<n else gray,red if j<n else 'white')
t(352,488,'Fixed cutoffs. Point estimates for two models crossed with two cohorts.',25,gray)
rect(0,508,1500,92,navy)
t(42,547,'The signed TRADITIOM score rose with added nonmalignant RNA and during treatment in cancer nuclei.',27,'white',True)
t(42,581,'Neither observation alone establishes survival followed by re-entry into growth.',26,'white')
z.append('</svg>')
f=P/'graphical_abstract.svg';f.write_text('\n'.join(z),encoding='utf8');subprocess.run(['inkscape',str(f),'--export-filename='+str(f.with_suffix('.pdf'))],check=True)
