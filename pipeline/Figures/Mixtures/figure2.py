"""Main Figure 2. Usage: python Figures/Mixtures/figure2.py output_folder"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
src=Path(__file__).resolve().parents[2]
out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True)
def t(n):return pd.read_table(next((src/'Tables').glob(f'S{n}_*.tsv')))
def subset(d):return d[(d.recipe=='Equal')&(d.share==.5)]
a=subset(t(56));a=a[a.minimum>=30]
z=subset(t(84));m=pd.read_table(src/'Thresholds/margins.tsv')
navy='#182F44';muted='#40576B';grid='#D7E1E7';teal='#00746D';red='#AD460B';blue='#335DA1'
methods=['raw','adjusted','known'];cols=[muted,red,teal];marks=['o','D','s']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':grid,'text.color':navy,'xtick.color':muted,'ytick.color':muted,'axes.labelcolor':navy,'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'DormBench'})
f=plt.figure(figsize=(7.12,9),facecolor='white')
def txt(x,y,s,size=8,c=navy,b=False,ha='left'):
 f.text(x,y,s,fontsize=size,color=c,weight='bold' if b else 'normal',ha=ha,va='center')
def title(x,y,s):
 txt(x,y,s[0],12,navy,True);txt(x+.038,y,s[2:],9.1,navy,True)
def axis(x,y,w,h):
 ax=f.add_axes([x,y,w,h]);ax.tick_params(length=2,pad=3,labelsize=7.7);ax.set_axisbelow(True)
 return ax
def rule(y):
 f.add_artist(plt.Line2D([.016,.985],[y,y],transform=f.transFigure,color=grid,lw=.8))
for k,atlas in enumerate(['Global','HTAPP']):
 data=a[a.atlas==atlas].sort_values('raw');xx=np.arange(len(data));x=.095+.47*k
 title(.016+.49*k,.972,['A Displacement in Global Atlas','B Displacement in HTAPP'][k]+f'   (n = {len(data)})')
 ax=axis(x,.783,.399,.152)
 ax.axhline(0,color=muted,ls=':',lw=.85)
 ax.vlines(xx,data.raw,data.adjusted,color='#A1B3BE',lw=.75)
 ax.scatter(xx,data.raw,c=muted,s=10,edgecolors='white',lw=.25,zorder=3)
 ax.scatter(xx,data.adjusted,c=red,s=10,marker='D',edgecolors='white',lw=.25,zorder=3)
 ax.set(xlim=(-1,len(xx)),xticks=[0,len(xx)-1],xticklabels=['1',str(len(xx))],ylim=(-.13,.13),yticks=[-.1,0,.1])
 if k==0:ax.set_ylabel('Score change',labelpad=1)
 ax.set_xlabel('Donors ordered by raw change',labelpad=1)
 txt(x+.198,.716,'Median |change|    %.4f  →  %.4f'%(data.raw.abs().median(),data.adjusted.abs().median()),8,navy,False,'center')
rule(.694);title(.016,.67,'C Fixed-cutoff decisions and ordering across donor backgrounds')
for x,name,col,mark in zip([.213,.443,.715],['Unadjusted','Marker estimate','Known fraction'],cols,marks):
 f.add_artist(plt.Line2D([x],[.638],marker=mark,ms=5,color=col,transform=f.transFigure))
 txt(x+.017,.638,name,8.3,col,True)
groups=[('Global','MCF7'),('Global','Matrix'),('HTAPP','MCF7'),('HTAPP','Matrix')]
def labelrows(bottom,height):
 for j,(at,model) in enumerate(groups):
  ty=bottom+height*(3.5-j)/4
  txt(.018,ty+.009,at,8,navy,True);txt(.018,ty-.009,model,8,muted)
def axes(x,y,w,h):
 ax=axis(x,y,w,h);ax.set(ylim=(-.5,3.5),yticks=[])
 for v in [.5,1.5,2.5]:ax.axhline(v,color=grid,lw=.6)
 ax.spines['left'].set_visible(False)
 return ax
labelrows(.389,.199)
for x,key,head,lim in [(.163,'zero','No target (%)',5),(.466,'full','Full target (%)',80)]:
 ax=axes(x,.389,.257,.199);txt(x+.128,.606,head,8.3,navy,True,'center')
 ax.set(xlim=(-3,103),xticks=[0,25,50,75,100]);ax.axvline(lim,ls='--',lw=.9,c=navy)
 ax.axvspan(*( [0,lim] if lim==5 else [lim,100]),color='#E0F2E9')
 for j,(at,model) in enumerate(groups):
  for i,method in enumerate(methods):
   r=z[(z.atlas==at)&(z.model==model)&(z.method==method)].iloc[0];y=3-j+(.25-i*.25)
   ax.plot([r[key+'_lo']*100,r[key+'_hi']*100],[y,y],c=cols[i],lw=1.4)
   ax.plot(r[key]*100,y,marks[i],color=cols[i],ms=4)
   if key=='zero':
    txt(.848,.389+.199*(y+.5)/4,f'{r.pooled*100:.2f}',7.7,cols[i],False,'center')
txt(.848,.606,'Ordered pairs (%)',8.3,navy,True,'center')
txt(.50,.341,'Shading marks ≤5% and ≥80%. Intervals resample donors with calibration and libraries fixed.',8,muted,False,'center')
rule(.32);title(.016,.296,'D Distance from the cutoff across repeated held-out decisions')
labelrows(.077,.165)
for target,x in enumerate([.164,.597]):
 ax=axes(x,.077,.367,.165);ax.set(xlim=(-.121,.151),xticks=[-.1,-.05,0,.05,.1,.15])
 ax.axvline(0,ls='--',lw=.9,c=navy)
 txt(x+.183,.261,['No target','Full target'][target],8.3,navy,True,'center')
 for j,(at,model) in enumerate(groups):
  for i,method in enumerate(methods):
   r=m[(m.atlas==at)&(m.model==model)&(m.method==method)&(m.target==target)].iloc[0];y=3-j+(.25-i*.25)
   assert r.p10>-.121 and r.p90<.151
   ax.plot([r.p10,r.p90],[y,y],c=cols[i],lw=.8)
   ax.plot([r.p25,r.p75],[y,y],c=cols[i],lw=2.9,solid_capstyle='butt')
   ax.plot(r['median'],y,marks[i],color=cols[i],ms=4.3,mec='white',mew=.4)
txt(.56,.023,'Score minus midpoint     •     Values at or above zero give a high call',8.2,navy,False,'center')
assert a[['adjusted','raw']].abs().max().max()<.13
for ext in ('pdf','svg','png'):f.savefig(out/('Figure_2.'+ext),dpi=600,metadata=({"Date":None} if ext=="svg" else {"CreationDate":None,"ModDate":None} if ext=="pdf" else {}))
f.savefig(out/'preview.png',dpi=130)
