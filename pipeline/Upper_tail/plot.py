"""Make vector and inline artwork from the distributed aggregate results."""
from pathlib import Path
import sys,numpy as np,pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
D=Path(__file__).resolve().parent/'output';O=Path(sys.argv[1]);O.mkdir(parents=True,exist_ok=True)
def t(s):return pd.read_table(D/(s+'.tsv'))
navy='#113047';gray='#445d6b';muted='#d4e0e4';teal='#006f71';red='#a73c32';blue='#225e92'
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':8.4,'text.color':navy,'axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy,'axes.edgecolor':muted,'axes.spines.right':False,'axes.spines.top':False,'xtick.major.size':0,'ytick.major.size':0})
def save(n):
 for ext,dpi in [('.png',450),('.pdf',450),('_proof.png',118)]:
  fig.savefig(O/(n+ext),dpi=dpi,**({'metadata':{'CreationDate':None}} if ext=='.pdf' else {}))
def label(x,y,s,c=navy,b=True,fs=10,align='left'):
 fig.text(x,y,s,fontsize=fs,color=c,weight='bold' if b else 'normal',ha=align,va='center')
def title(x,y,letter,s,size=10):
 label(x,y,letter,teal,True,12);label(x+.038,y,s,fs=size)
def grid(ax,z,colors,rows,cols,font=8,highlight=False,fmt='.3f'):
 cm=LinearSegmentedColormap.from_list('contrast',['#21639a','#e1eff7','#f9fbfc','#f8e2d5','#aa3d2a'])
 cm.set_bad('#e0e5e8')
 nr,nc=z.shape
 ax.imshow(colors,cmap=cm,aspect='auto',vmin=-1,vmax=1)
 ax.set_xticks(np.arange(nc),cols,fontsize=8)
 ax.xaxis.tick_top();ax.set_yticks(np.arange(nr),rows,fontsize=8.1)
 ax.tick_params(axis='both',pad=5)
 for i in range(nr):
  for j in range(nc):
   a=z[i,j]
   ax.text(j,i,format(a,'.4f' if abs(a)<.0005 else fmt).replace('-','−') if np.isfinite(a) else '—',ha='center',va='center',color='white' if abs(colors[i,j])>.79 else navy,fontsize=font,weight='bold' if highlight and j==0 else 'normal')
 for v in np.arange(.5,nc,1):ax.axvline(v,color='white',lw=1.1)
 for v in np.arange(.5,nr,1):ax.axhline(v,color='white',lw=1.1)
 for sp in ax.spines.values():sp.set_visible(False)
 if highlight:
  ax.get_xticklabels()[0].set_weight('bold')
  ax.add_patch(mpl.patches.Rectangle((-.5,-.5),1,nr,fill=False,ec=navy,lw=1.35,clip_on=False))
fig=plt.figure(figsize=(7.15,8.05))
f=t('compartments')
cells=['Cancer Epithelial','Normal Epithelial','Endothelial','CAFs','PVL','Myeloid','T-cells','B-cells','Plasmablasts']
names=['Cancer\nepith.','Normal\nepith.','Endo-\nthelial','CAFs','PVL','Myeloid','T cells','B cells','Plasma-\nblasts']
sig=['TRADITIOM_dormancy','PreAdapted','Quiescence_core','Culture_drift','Culture_drift_d120','Latency','Latency_AI','Latency_TAM','Awakening','Awakening_AI','Awakening_TAM']
labs=['TRADITIOM','PreAdapted','Quiescence','Drift day 170','Drift day 120','Latency','Latency AI','Latency TAM','Awakening','Awakening AI','Awakening TAM']
for j,method in enumerate(['AUCell','scanpy']):
 y=.975-j*.48
 title(.01,y,'AB'[j],['AUCell','Scanpy'][j]+'   /   Mean signed score in each compartment')
 z=f[f.method==method].pivot(index='signature',columns='compartment',values='mean').loc[sig,cells].values
 col=2*(z-z.min(1,keepdims=True))/np.ptp(z,axis=1,keepdims=True)-1
 grid(fig.add_axes([.177,y-.413,.81,.347]),z,col,labs,names,7.8,True)
label(.012,.034,'Within each row',fs=8.5)
for x,c,l in [(.211,'#21639a','Lowest mean'),(.421,'#aa3d2a','Highest mean')]:
 fig.add_artist(mpl.patches.Rectangle((x,.025),.021,.018,transform=fig.transFigure,fc=c))
 label(x+.03,.034,l,gray,False,8.3)
label(.65,.034,'Outline marks cancer epithelium',gray,False,8)
save('S1')
fig=plt.figure(figsize=(7.12,7.18))
a=t('S30').query('threshold==.05')
title(.01,.975,'A','TRADITIOM-up by donor',9.4)
title(.545,.975,'B','Stromal markers',9.4)
ax=fig.add_axes([.134,.697,.348,.206])
for j,r in enumerate(a.itertuples()):
 x=r.median_TRADITIOM_up_remainder;y=r.median_TRADITIOM_up_tail
 ax.plot([x,y],[j,j],color='#aec0c8',lw=1.5)
 ax.plot(x,j,'o',ms=4,c=blue);ax.plot(y,j,'D',ms=4,c=red)
ax.set(yticks=range(9),yticklabels=a.donor_id,ylim=(8.6,-.6),xlabel='Median AUCell score')
label(.135,.93,'●  Remainder',blue,False,8.2);label(.309,.93,'◆  Top 5%',red,False,8.2)
ax=fig.add_axes([.72,.697,.26,.206]);ax.axvline(.5,color=gray,ls='--',lw=.8)
for j,k in enumerate(['endothelial','fibroblast','perivascular']):
 v=a['auroc_'+k].values
 ax.scatter(v,j+np.linspace(-.2,.2,len(v)),s=12,c=blue,alpha=.78,edgecolors='none')
 ax.plot(np.median(v),j,'D',c=red,ms=5)
ax.set(yticks=range(3),yticklabels=['Endothelial','Fibroblast','Perivascular'],ylim=(2.6,-.6),xlabel='Tail vs remainder AUROC',xlim=(.30,.70))
label(.578,.93,'●  Each donor',blue,False,8.2);label(.793,.93,'◆  Median',red,False,8.2)
title(.01,.601,'C','Threshold sensitivity',9.3);title(.605,.601,'D','Top 5% by selector',9.3)
keys=['EMT','stress / apoptosis (p53)','inflammatory (TNFa/NFkB)','hypoxia','TGF-beta','NR2F1 axis','pre-adapted dormancy','quiescence','BHLHE41 axis']
labels=['EMT','p53 / stress','TNFα / NFκB','Hypoxia','TGF-β','NR2F1','PreAdapted','Quiescence','BHLHE41']
z=t('S31').pivot(index='pathway',columns='threshold',values='median_auroc').loc[keys].values
grid(fig.add_axes([.178,.285,.362,.252]),z,(z-.5)/.3,labels,['1%','5%','10%','20%'],8.3,fmt='.2f')
v=t('S31c').pivot(index='pathway',columns='defining_signature',values='median_auroc')
z=v.loc[keys,[j+'|up' for j in ['TRADITIOM_dormancy','PreAdapted','Latency','Culture_drift']]].values
grid(fig.add_axes([.597,.285,.387,.252]),z,(z-.5)/.3,['']*9,['TRAD','PreAd.','Latency','Drift'],8.2,True,fmt='.2f')
label(.178,.256,'Median AUROC     Blue < 0.5     Red > 0.5     — Same-score comparison omitted',gray,False,8)
title(.01,.209,'E','TRADITIOM-up minus the highest eligible control median',9.1)
v=t('S31e').pivot(index='method',columns='pathway',values='difference')
z=v.loc[['AUCell','rank_full','rank_disjoint'],keys].values
grid(fig.add_axes([.178,.043,.81,.096]),z,z/.15,['AUCell','Rank, full','Rank, disjoint'],['EMT','p53','TNFα','Hypoxia','TGF-β','NR2F1','PreAd.','Quiesc.','BHLHE41'],7.5,fmt='+.4f')
label(.178,.014,'Blue indicates a higher control median. Red indicates a higher TRADITIOM-up median.',gray,False,7.7)
save('S7')
