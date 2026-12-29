"""Print layout for Figure 6. Run with the workbook path and an output directory."""
import sys
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
P=Path(__file__).resolve().parent
out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
book=pd.ExcelFile(sys.argv[1])
def table(n):return book.parse('S'+str(n),header=2)
blue='#27669d';red='#bc3e34';teal='#007b74';dark='#152b3d';grey='#718091';pale='#c0cfdb';gold='#ac6800'
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':7.9,'axes.edgecolor':grey,'xtick.color':dark,'ytick.color':dark,'axes.labelcolor':dark,'text.color':dark,'axes.titlecolor':dark,'axes.titleweight':'bold','axes.titlesize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.55,'xtick.major.size':2,'ytick.major.size':0,'xtick.major.pad':2,'ytick.major.pad':3,'legend.frameon':False,'legend.fontsize':7.7,'legend.handlelength':1.3,'legend.columnspacing':1,'legend.handletextpad':.4,'lines.linewidth':.95,'axes.unicode_minus':True})
def new(ratio):
 global fig
 fig=plt.figure(figsize=(7.12,7.12*ratio),facecolor='white')
def ax(letter,title,x,y,w,h,labx=None):
 a=fig.add_axes([x,1-y-h,w,h])
 a.set_axisbelow(True);a.grid(axis='x',color='#e0e6ed',lw=.45)
 fig.text(x if labx==None else labx,1-y+(.029 if title.startswith(('Bimodality','Share')) else .012),letter,fontsize=10,weight='bold',color=teal)
 fig.text((x if labx==None else labx)+.033,1-y+(.03 if title.startswith(('Bimodality','Share')) else .013),title,fontsize=8.6,weight='bold')
 return a
def save(name):
 with mpl.rc_context({'svg.fonttype':'none','svg.hashsalt':'DormBench'}):
  fig.savefig(out/(name+'.svg'),dpi=480,metadata={'Title':name,'Date':None})
 fig.savefig(out/(name+'.pdf'),dpi=480,metadata={'Title':name,'CreationDate':None})
 fig.savefig(out/(name+'.png'),dpi=450)
 fig.savefig(out/(name+'_proof.png'),dpi=150)
 plt.close(fig)
def sig(s):
 for k,v in [('_dormancy',''),('G2M_hallmark_control','G2M Hallmark'),('G2M_control','G2M control'),('E2F_control','E2F control'),('_hallmark',''),('TNFa_NFkB','TNFα / NFκB'),('TGFbeta','TGFβ'),('Culture_drift_d120','Drift d120'),('Quiescence_core','Quiescence'),('NR2F1_axis','NR2F1'),('_',' ')]:s=s.replace(k,v)
 return s
def yt(a,labs,sz=7.9):
 a.set_yticks(range(len(labs)),labels=labs,fontsize=sz);a.set_ylim(len(labs)-.45,-.6)
 for label in a.get_yticklabels():
  if 'TRADITIOM' in label.get_text():label.set_color(red);label.set_fontweight('bold')
 a.spines['left'].set_visible(False)
def zero(a,x=0):a.axvline(x,color=grey,lw=.7,ls='--',zorder=1)
def compact(a):a.xaxis.set_major_locator(MaxNLocator(4))
def legend(a,n=2):a.legend(loc='lower center',bbox_to_anchor=(.5,1.0),ncol=n,borderaxespad=0)
def f6():
 mpl.rcParams.update({'font.size':8.3,'legend.fontsize':8,'axes.labelsize':8.3,'xtick.labelsize':8})
 new(1.075)
 for j in range(2):
  a=ax('AB'[j],['Paired scores by tumor type','Observed and matched null'][j],.103+.5*j,.047,.372,.074,.004+.5*j)
  for i,co in enumerate(['GSE132465','GSE131907']):
   def pick(n):
    t=table(n)
    return t[(t.cohort==co)&(t.component=='signed')&(t.get('method','AUCell')=='AUCell')&(t.get('comparator','endothelial')=='endothelial')]
   if not j:
    v=pick(41).iloc[0];u=pick('41c')
    a.scatter(u.delta,i+np.linspace(-.12,.12,len(u))-.115,s=7,color=blue)
    a.plot([v.mean_ci_low,v.mean_ci_high],[i+.22]*2,c=dark,lw=1.3)
    a.scatter(v.mean_delta,i+.22,c=red,marker='D',s=14,zorder=3)
   else:
    v=pick('41b').iloc[0]
    a.plot([v.null_lo,v.null_hi],[i]*2,c=pale,lw=6,solid_capstyle='butt')
    a.scatter(v.null_median,i,c=dark,s=37,marker='|',zorder=3);a.scatter(v.observed,i,c=red,s=21,marker='D',zorder=5,edgecolor='white',lw=.4)
    a.text(.02,.75-.48*i,'q = %.3f'%v.q_three_components,transform=a.transAxes,va='center',fontsize=7.6)
  yt(a,['Colorectal\n(n = 17)','Lung\n(n = 9)'],8);zero(a);a.set_xlim(-.047,.021)
  a.set_xlabel('Δ AUCell (epithelium − endothelium)')
 t=table(9);t=t[t.score.str.endswith('|up')].copy()
 t['name']=t.score.str.split('|',regex=False).str[0]
 for j,co in enumerate(['METABRIC','SCAN-B','TCGA-BRCA']):
  a=ax('CDE'[j],co,.166+.275*j,.218,.227,.293)
  order=t[t.cohort=='METABRIC'].sort_values('r_stroma',ascending=False).name.to_list()
  b=t[t.cohort==co].set_index('name',drop=False).loc[order]
  a.barh(range(len(b)),b.r_stroma,color=[red if 'TRADITIOM' in name else blue for name in b.name],height=.68)
  yt(a,list(map(sig,b.name)) if not j else ['']*len(b),8.1);a.set_xticks([-.5,0,.5]);a.set_xlim(-.7,1);zero(a)
  a.set_xlabel('Stromal ρ')
 a=ax('F','Compartment scores',.08,.608,.218,.102,.003)
 for j,co in enumerate(['METABRIC','SCAN-B','TCGA-BRCA']):
  b=t[t.cohort==co]
  a.scatter(b.r_cancer,b.r_stroma,s=10,c=[blue,teal,gold][j],marker='os^'[j],alpha=.83,label=co,lw=0)
 a.set(xlabel='Cancer epithelial ρ',ylabel='Stromal ρ',xlim=(-.75,.75),ylim=(-.75,1))
 a.set_xticks([-.5,0,.5]);a.set_yticks([-.5,0,.5,1]);zero(a)

 a=ax('G','POETIC marker changes',.476,.599,.172,.118,.324)
 p=table(25);assert len(p)==213
 v=p[[s for s in p if s.startswith('d_comp_')]].mean().sort_values()
 a.barh(range(len(v)),v,color=np.where(v<0,red,blue),height=.66)
 yt(a,[x[7:].replace(' Epithelial',' epith.') for x in v.index],8);zero(a);a.set_xlabel('Mean paired Δ');compact(a)
 a=ax('H','POETIC paired scores',.749,.599,.231,.118,.674)
 x=p.d_stroma;y=p['d_TRADITIOM_dormancy|up'];b,d=np.polyfit(x,y,1)
 a.scatter(x,y,s=4,c=blue,lw=0,alpha=.65)
 a.plot([x.min(),x.max()],b*np.array([x.min(),x.max()])+d,c=red)
 a.set(xlabel='Δ stromal score',ylabel='Δ TRADITIOM up')
 a.text(.02,.98,f'ρ = {x.corr(y,method="spearman"):.3f}',va='top',transform=a.transAxes,fontsize=8.1)
 a.text(.98,.035,f'Intercept {d:+.3f}',va='bottom',ha='right',transform=a.transAxes,fontsize=8.1)

 u=table(24);u=u[u.delta_treated.abs()>=.05].copy();assert len(u)==29
 u['label']=u.score.str.split('|',regex=False).str[0];labs=list(u.groupby('label').fraction_retained.max().sort_values(ascending=False).index)
 for j,sub in enumerate([labs[:11],labs[11:]]):
  a=ax('I' if j==0 else '','POETIC residual contrast / treated change' if j==0 else '',.165+j*.321,.794,.135,.173,.004 if j==0 else None)
  for k,mark,c in [('up','o',red),('down','s',blue)]:
   v=u[u.score.str.endswith('|'+k) & u.label.isin(sub)]
   a.scatter(v.fraction_retained,[sub.index(l)+(-.125 if k=='up' else .125) for l in v.label],s=13,marker=mark,c=c,label=k.capitalize())
  yt(a,list(map(sig,sub)),8.35);zero(a);a.set_xticks([-.5,0,.5,1],labels=['−.5','0','.5','1']);a.set_xlim(-.55,1.05)
  if j==1:
   fig.legend(*a.get_legend_handles_labels(),loc='center right',ncol=2,fontsize=8.2,borderpad=0,handlelength=1,handletextpad=.2,columnspacing=.7,bbox_to_anchor=(.625,.224))
 for j,co in enumerate(['Endothelial','CAFs','PVL']):
  m=pd.read_csv(P/'meansTrue.csv')[['Cancer Epithelial',co]].dropna()
  n=len(m);k=(m.iloc[:,0]<m.iloc[:,1]).sum()
  a=ax('J' if not j else '','ER+ paired scores' if not j else '',.703+j*.102,.798,.082,.131,.654 if not j else None)
  for row in m.values:a.plot([0,1],row,c=blue if row[0]<row[1] else grey,marker='o',ms=2,lw=.65,alpha=.82)
  a.scatter([0,1],m.median(),marker='_',s=100,color=dark,zorder=5)
  a.set(xlim=(-.25,1.25),ylim=(.02,.093),xticks=[0,1],xticklabels=['Cancer',co.replace('Endothelial','Endo.')])
  a.tick_params(axis='x',labelsize=7.95,rotation=34)
  a.text(.5,.965,f'{k}/{n}',ha='center',va='top',transform=a.transAxes,weight='bold',fontsize=8)
  if not j:a.set_yticks([.02,.05,.08],labels=['.02','.05','.08'])
  else:a.set_yticklabels([])
 save('Figure_06_Tissue_and_clinical_cohorts')
if __name__=='__main__':f6()
