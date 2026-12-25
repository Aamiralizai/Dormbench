"""Rebuild Appendix Figures S9 and S10 from aggregate outputs and Tables S48 and S51."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
R=P/'output';D=P.parent/'Tables'
O=Path(sys.argv[1]);O.mkdir(parents=True,exist_ok=True)
def t(n):return pd.read_table(R/(n+'.tsv'))
def save(fig,n):
 for ext,dpi in [('.png',450),('.pdf',450),('_proof.png',130)]:
  fig.savefig(O/(n+ext),dpi=dpi,**({'metadata':{'CreationDate':None}} if ext=='.pdf' else {}))
blue='#2368a1';red='#b24037';teal='#007d76';dark='#142f47';grey='#708293'
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':8.3,'text.color':dark,'axes.edgecolor':grey,'axes.labelcolor':dark,'axes.spines.right':False,'axes.spines.top':False,'axes.titlesize':9,'axes.titlecolor':dark,'axes.titleweight':'bold','legend.frameon':False,'legend.fontsize':7.4,'xtick.color':dark,'ytick.color':dark,'xtick.major.size':2,'ytick.major.size':2})
fig,axs=plt.subplots(2,2,figsize=(7.12,4.93))
fig.subplots_adjust(top=.93,bottom=.104,left=.09,right=.975,wspace=.33,hspace=.65)
cur=t('curves')
for j,key in enumerate(['CTS5','TRADITIOM-up']):
 a=axs[0,j];a.set_title('AB'[j]+'   '+key+[' risk groups',' tertiles'][j],loc='left')
 for i,(lab,c) in enumerate(zip(['Low','Intermediate','High'],[teal,blue,red])):
  b=cur[(cur.score==key)&(cur.group==lab)]
  a.step(b.years,b.CIF,where='post',color=c,lw=1.35,label=lab+' ('+str(b.at_risk.iloc[0])+')')
 a.set(xlim=(0,15),ylim=(0,.60),xticks=[0,5,10,15],ylabel='RFS event incidence',xlabel='Years after landmark')
 a.legend(loc='upper left',borderpad=.1,handlelength=1.2,labelspacing=.22)
a=axs[1,0];a.set_title('C   Year-10 cumulative incidence',loc='left')
a.plot([0,.35],[0,.35],color=grey,ls='--',lw=1)
for j,(lab,c,m) in enumerate([('CTS5',blue,'o'),('CTS5 + up',teal,'s')]):
 b=t('calibration').query("analysis=='METABRIC' and model==@j")
 a.scatter(b.predicted,b.observed,s=20,c=c,marker=m,label=lab)
a.set(xlim=(0,.35),ylim=(0,.35),xlabel='Predicted incidence',ylabel='Observed incidence');a.legend(loc='upper left',borderpad=0)
a=axs[1,1];a.set_title('D   Change after adding TRADITIOM-up',loc='left',fontsize=8.4)
a.axvline(0,c=grey,ls='--',lw=1)
for j,x in enumerate(t('paired').query("analysis=='METABRIC'").itertuples()):
 a.plot([x.lo,x.hi],[j,j],c=blue,lw=2)
 a.scatter([x.estimate],[j],c=red,s=23,zorder=3)
 a.text(x.estimate,j-.19,f'{x.estimate:+.4f}',ha='center')
a.set(yticks=[0,1],yticklabels=['C','AUC'],ylim=(1.48,-.59),xlabel='Difference with 95% bootstrap interval',xticks=[0,.005,.01]);a.spines['left'].set_visible(False)
save(fig,'S9')
fig=plt.figure(figsize=(7.12,7.0))
def txt(x,y,s,sz=8.6,c=dark,b=False,ha='left'):
 fig.text(x,1-y,s,ha=ha,va='center',color=c,fontsize=sz,weight='bold' if b else 'normal')
def head(y,k,title):
 txt(.008,y,k,12,teal,True);txt(.05,y,title,10.8,dark,True)
def stripe(y):
 fig.add_artist(mpl.patches.Rectangle((.008,1-y-.016),.985,.032,transform=fig.transFigure,facecolor='#eff5f7',edgecolor='none'))
head(.03,'A','DormBench study design')
txt(.01,.076,'21 signatures and controls    /    33 direction-specific scores    /    TRADITIOM 821 up and 729 down genes',8.1,grey,True)
for i,row in enumerate([('Experiments','57 contrasts across 14 series','12 contrasts in 10 study families'),('RNA mixtures','Wu calibration, 13 donors','Global Atlas, 75 donors · HTAPP, 16'),('Treatment','FELINE, 25 patients','227 genes · 5 mouse blocks · 7 human contrasts'),('Endothelium','Wu, 9 ER+ donors','Bassez, 14 of 15 donors'),('Letrozole','37 late pairs in GSE111563','25 patients at both early visits in GSE59515'),('Clinical cohorts','POETIC, 213 pairs','METABRIC, %d patients at year 5'%t('flow').landmark_n.iloc[0])]):
 y=.115+.034*i
 if i%2==0:stripe(y)
 for j,s in enumerate(row):txt([.014,.228,.532][j],y,s,8.1,teal if j==0 else dark,j==0)
head(.345,'B','Changes in TRADITIOM components across study families')
txt(.01,.391,'Signed change = change in the mean rank of up genes minus the change for down genes',8.7,grey)
cols=[.013,.399,.595,.716,.834,.975]
for j,s in enumerate(['Contrast','Series','Δ up','−Δ down','Signed Δ','Inverse G2M']):txt(cols[j],.438,s,8.4,dark,True,'right' if j>1 else 'left')
labels=['Persisters vs expanding persisters','D2.0R, BME vs BME + collagen','CDK4/6 inhibition, day 29 vs day 0','WT hypoxia vs normoxia, 24 h','Hypoxia vs normoxia','Senescence vs repopulation','Stiff matrix vs Matrigel','Doxorubicin vs control, 96 h','Starvation vs control','Slow vs rapidly cycling']
accessions=['231525','112094','248294','122059','279443','280381','182606','222984','121378','267759']
for i,v in enumerate(pd.read_table(next(D.glob('S48_*'))).sort_values('signed',ascending=False).itertuples()):
 y=.475+.034*i
 if not i%2:stripe(y)
 txt(cols[0],y,labels[i],8.3);txt(cols[1],y,'GSE'+accessions[i],8,grey)
 for j,a in enumerate([v.up,-v.down,v.signed,v.g2m]):
  txt(cols[j+2],y,f'{a:+.4f}',8.6,red if a<0 else [teal,blue,dark,grey][j],j==2,'right')
head(.842,'C','Signed changes in two additional experiments')
a=fig.add_axes([.51,.059,.35,.068]);a.axvline(0,c=grey,ls='--',lw=1)
for i,v in enumerate(pd.read_table(next(D.glob('S51_*'))).query("score=='TRADITIOM_dormancy' and source in ['human','mouse']").sort_values('delta',ascending=False).itertuples()):
 y=.892+.043*i;txt(.012,y,['MCF7, dormant vs activated','Mouse lung, control vs outgrowth'][i],8.5,dark,True);txt(.351,y,v.study,8,grey)
 c=[teal,red][i];a.plot([v.min_pair,v.max_pair],[i,i],c=c,lw=1.6,marker='|');a.plot(v.delta,i,'D',c=c,ms=5)
 txt(.978,y,f'{v.delta:+.4f}',9,c,True,'right')
a.set(yticks=[],ylim=(1.15,-.43),xlim=(-.085,.085),xticks=[-.08,-.04,0,.04,.08]);a.spines['left'].set_visible(False)
save(fig,'S10')
