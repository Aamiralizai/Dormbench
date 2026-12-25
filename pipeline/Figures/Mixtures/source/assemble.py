"""Assemble Figures 2 and 3 from the vector panels created by charts.py."""
from pathlib import Path
from html import escape
import re,subprocess,base64,sys
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parent;D=R/'input';O=R.parent/'art';O.mkdir(exist_ok=True)
teal='#007C77';ink='#102940';grey='#536878';violet='#4F5297';rule='#C8D6DB'
def start(h,w=1440):
 global z
 z=[f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{w}" height="{h}" viewBox="0 0 {w} {h}">']
 box(0,0,w,h,'white')
def t(x,y,s,sz=24,c=ink,b=600,a='start'):
 z.append(f'<text x="{x}" y="{y}" font-family="Arial" font-size="{sz}" fill="{c}" font-weight="{b}" text-anchor="{a}">{escape(str(s))}</text>')
def line(x,y,xx,yy,c=rule,w=2):z.append(f'<path d="M{x} {y}L{xx} {yy}" fill="none" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>')
def box(x,y,w,h,c):z.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
def dot(x,y,r,c):z.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
def dia(x,y,r,c):z.append(f'<path d="M{x} {y-r} l{r} {r} -{r} {r} -{r} -{r}Z" fill="{c}"/>')
def grouptitle(x,y,p,s):
 t(x,y,p,35,teal,900);t(x+50,y,s,32,ink,800)
def end(n,tag,wide=3400):
 f=O/f'Figure_{n:02d}_{tag}.svg';f.write_text('\n'.join(z+['</svg>']),encoding='utf8')
 for typ in ['pdf','png']:
  subprocess.run(['inkscape',str(f),'--export-filename='+str(f.with_suffix('.'+typ))]+(['-w',str(wide)] if typ=='png' else []),check=True)
def vector(n,top,ren={},split=None):
 l=next(D.glob(f'Figure_{n:02d}_*.svg')).read_text(encoding='utf8').splitlines()[2:-1]
 if split:
  at=next(i for i,s in enumerate(l) if 'M18 562 L1420' in s);l=l[:at] if split==1 else l[at+1:]
 s='\n'.join(l)
 s=re.sub(r'>([AB])</text>',lambda m:'>'+ren.get(m[1],m[1])+'</text>',s)
 if n==2:s=s.replace('Scales in A','Scales in B').replace('In B, diamonds','In C, diamonds')
 if n==4:s=s.replace('Percentage of simulated mixtures meeting the score cutoff after adjustment','Simulated mixtures at or above the score cutoff after adjustment')
 z.append(f'<g transform="translate(0 {top})">'+s+'</g>')
def f2():
 start(1642);vector(3,0);line(20,1098,1420,1098);vector(4,1101,{'A':'D'},1);end(2,'Mixtures_and_thresholds')
def f3():
 start(1650);vector(4,-564,{'B':'A'},2);line(18,533,1420,533);vector(5,545,{'A':'B','B':'C'});end(3,'Treatment_and_reinduction')
if __name__=='__main__':f2();f3()
