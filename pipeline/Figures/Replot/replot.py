"""Rebuild vector Figures 4–6. Run with the workbook path and an output directory."""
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
def f4():
 new(1.2595)
 t=pd.read_csv(P/'cells.csv.gz');u=t[t.keep];g=t.groupby('ct').signed.mean().sort_values(ascending=False)
 lab=['Cancer epith.' if i=='Cancer Epithelial' else 'Normal epith.' if i=='Normal Epithelial' else i for i in g.index]
 a=ax('A','TRADITIOM and G2M',.089,.064,.37,.208,.01)
 colors=[teal,blue,'#a05385','#69945c',gold,'#adb551','#775493','#0498aa',red]
 for typ,c in zip(g.index,colors):
  f=t[t.ct==typ];a.scatter(f.cycle,f.signed,s=.65,c=c,alpha=.22,rasterized=True,lw=0)
 a.set(xlabel='G2M AUCell score',ylabel='Signed TRADITIOM score')
 a.text(.96,.92,'r = %.3f'%t.cycle.corr(t.signed),ha='right',transform=a.transAxes)
 a=ax('B','Mean by compartment',.627,.064,.355,.208,.515)
 y=np.arange(len(g));z=u.groupby('ct').signed.mean().loc[g.index]
 a.hlines(y,g,z,color=pale,lw=2)
 a.scatter(g,y,c=colors,s=19,edgecolors='none',zorder=3)
 a.scatter(z,y,facecolor='white',edgecolor=dark,s=14,marker='s',lw=.85,zorder=4)
 yt(a,lab);zero(a);a.set_xlim(-.012,.034)
 a.set_xlabel('Signed TRADITIOM score')
 fig.text(.515,.676,'Colors in A and B indicate compartment.');fig.text(.515,.66,'● All cells       □ After cell-cycle filtering')
 a=ax('C','Filtered cancer epithelium',.09,.395,.345,.207,.01)
 y=u[u.ct.eq('Cancer Epithelial')].signed
 a.hist(y,bins=44,color=blue);zero(a);compact(a);a.set(xlabel='Signed TRADITIOM score',ylabel='Cells')
 a.text(.96,.92,f'n = {len(y):,}',ha='right',transform=a.transAxes)
 a=ax('D','Association with G2M',.661,.391,.319,.22,.51)
 s=table(2).query("method=='AUCell'");m=s.pivot(index='signature',columns='direction',values='corr_g2m').sort_values('up')
 yt(a,[sig(i) for i in m.index],7.65);zero(a)
 for d,mark,c in [('up','o',blue),('down','s',red)]:
  a.scatter(m[d],range(len(m)),color=c,label=d.capitalize(),marker=mark,s=10)
 legend(a);a.set_xlabel('Correlation with G2M');compact(a)
 a=ax('E','Cancer versus highest-scoring stroma',.161,.694,.288,.262,.01)
 b=s.query("direction=='up'").sort_values('auroc_cancer_vs_stroma_nc');v=b.auroc_cancer_vs_stroma_nc
 a.barh(range(len(b)),v,color=[red if 'TRADITIOM' in l else blue for l in b.signature],height=.66)
 yt(a,list(map(sig,b.signature)));zero(a,.5);a.set(xlim=(0,1),xlabel='AUROC')
 a=ax('F','Awakening AI, upregulated arm',.641,.694,.337,.262,.515)
 data=[u.loc[u.ct==k,'awake'].values for k in g.index]
 q=a.boxplot(data,vert=False,positions=range(9),widths=.56,patch_artist=True,showfliers=False,medianprops={'color':dark},whiskerprops={'color':grey},capprops={'color':grey})
 for b,c in zip(q['boxes'],colors):b.set(facecolor=c,edgecolor=c,alpha=.75)
 yt(a,lab);a.set_xlabel('AUCell score after filtering');compact(a)
 save('Figure_04_Cell_cycle_and_compartments')
def large():
 mpl.rcParams.update({'font.size':8.3,'legend.fontsize':8,'axes.labelsize':8.3,'xtick.labelsize':8})
 new(1.075)
def f5():
 large()
 q=table(39).query("feature_universe=='common breast' and arm_selection=='full'")
 for j,k in enumerate(['Wu','Bassez']):
  b=q[q.breast_cohort==k];n=b.donors.iloc[0]
  a=ax('A' if j==0 else '',k+f'  (n = {n} donors)',.122+.5*j,.052,.35,.09,.006+.5*j)
  for i,r in enumerate(b.itertuples()):
   a.plot([r.ci_low,r.ci_high],[i,i],c=dark);a.scatter(r.median_paired_change_in_r,i,color=[blue,red][j],s=16,zorder=3)
  yt(a,b.source_strain.tolist(),8.2);zero(a);a.set_xlim(-.4,.66);a.set_xlabel('Δr  (growing − arrested reference)')
 t=table(3);t['high']=abs(t.auroc_z)>2
 for j,arm in enumerate(['up','down']):
  a=ax('B' if not j else '',('Up' if not j else 'Down')+' arms and matched nulls',.162+j*.5,.24,.304,.326,.005+j*.5)
  b=t[t.direction==arm].sort_values('auroc_real',ascending=False);y=np.arange(len(b))
  a.hlines(y,b.auroc_null_mean-2*b.auroc_null_sd,b.auroc_null_mean+2*b.auroc_null_sd,lw=3,color=pale)
  a.scatter(b.auroc_real,y,s=14,c=np.where(b.high,red,blue),zorder=3)
  yt(a,[sig(r.signature) for r in b.itertuples()],8)
  zero(a,.5);a.set_xlim(-.025,1.025);a.set_xticks([0,.25,.5,.75,1]);a.set_xlabel('Cancer versus stroma AUROC')
 a=ax('C','Matched nulls',.077,.676,.193,.117,.006)
 for d,m in [('up','o'),('down','s')]:
  v=t[t.direction==d];a.scatter(v.n_genes,v.auroc_null_sd,c=np.where(v.high,red,blue),s=12,marker=m)
 a.set(xscale='log',xlabel='Genes per arm',ylabel='Null SD',ylim=(0,.164))
 a.set_xticks([10,100,1000],labels=['10','100','1,000']);a.set_yticks([0,.07,.14])
 a=ax('D','Bimodality',.444,.666,.157,.267,.29)
 b=t.query("direction=='up'").sort_values('bimodality_real',ascending=False);y=np.arange(len(b))
 a.hlines(y,b.bimodality_null_mean,b.bimodality_real,color=pale,lw=1.5)
 a.scatter(b.bimodality_null_mean,y,c=grey,marker='|',s=24);a.scatter(b.bimodality_real,y,c=blue,s=9)
 yt(a,[sig(x) for x in b.signature],7.95);zero(a,.555);a.set_xlabel('Coefficient');a.set_xticks([.35,.45,.55])
 a=ax('E','Share of positive differences',.784,.659,.191,.187,.638)
 fig.text(.703,.354,'●  Top 10',fontsize=8,color='#b45218',weight='bold')
 fig.text(.842,.354,'●  Top 50',fontsize=8,color=blue,weight='bold')
 b=table(5).query("direction=='up' and concentration_interpretable==True").sort_values('positive_share_top50',ascending=False)
 y=np.arange(len(b));a.barh(y,100*b.positive_share_top50,color=blue,height=.75);a.barh(y,100*b.positive_share_top10,color='#e88434',height=.42)
 yt(a,[sig(x) for x in b.signature],7.95);a.set_xticks([0,50,100],labels=['0','50','100%']);a.set_xlabel('')
 a=ax('F','Genes ranked by ratio',.077,.882,.194,.066,.006)
 b=table(4).query("direction=='up'");a.scatter(b.expr_cancer,b.expr_target,s=4,c=blue,alpha=.52,lw=0)
 a.plot([0,2.1],[0,2.1],ls='--',c=grey);a.set(xlabel='Cancer',ylabel='Other');compact(a)
 a=ax('G','TGFβ log₂ ratios',.732,.902,.246,.035,.636)
 v=b[b.signature.str.startswith('TGF')].nlargest(6,'log2_ratio')
 a.plot(range(len(v)),v.log2_ratio,'o',c=teal,ms=4)
 a.vlines(range(len(v)),0,v.log2_ratio,color=teal,lw=1)
 a.set_xticks(range(len(v)),labels=v.gene.tolist(),rotation=35,ha='right',fontsize=8)
 a.set_ylim(0,6);a.set_yticks([0,5])
 save('Figure_05_Reference_and_gene_set_controls')
def f6():
 large()
 for j in range(2):
  a=ax('AB'[j],['Paired scores by tumor type','Observed and matched null'][j],.103+.5*j,.061,.372,.077,.004+.5*j)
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
  a=ax('CDE'[j],co,.166+.275*j,.235,.227,.299)
  order=t[t.cohort=='METABRIC'].sort_values('r_stroma',ascending=False).name.to_list()
  b=t[t.cohort==co].set_index('name',drop=False).loc[order]
  a.barh(range(len(b)),b.r_stroma,color=[red if 'TRADITIOM' in name else blue for name in b.name],height=.68)
  yt(a,list(map(sig,b.name)) if not j else ['']*len(b),8.1);a.set_xticks([-.5,0,.5]);a.set_xlim(-.7,1);zero(a)
  a.set_xlabel('Stromal ρ')
 a=ax('F','Compartment scores',.08,.625,.218,.102,.003)
 for j,co in enumerate(['METABRIC','SCAN-B','TCGA-BRCA']):
  b=t[t.cohort==co]
  a.scatter(b.r_cancer,b.r_stroma,s=10,c=[blue,teal,gold][j],marker='os^'[j],alpha=.83,label=co,lw=0)
 a.set(xlabel='Cancer epithelial ρ',ylabel='Stromal ρ',xlim=(-.75,.75),ylim=(-.75,1))
 a.set_xticks([-.5,0,.5]);a.set_yticks([-.5,0,.5,1]);zero(a)

 a=ax('G','POETIC marker changes',.476,.618,.172,.12,.324)
 p=table(25);assert len(p)==213
 v=p[[s for s in p if s.startswith('d_comp_')]].mean().sort_values()
 a.barh(range(len(v)),v,color=np.where(v<0,red,blue),height=.66)
 yt(a,[x[7:].replace(' Epithelial',' epith.') for x in v.index],8);zero(a);a.set_xlabel('Mean paired Δ');compact(a)
 a=ax('H','POETIC paired scores',.749,.618,.231,.12,.674)
 x=p.d_stroma;y=p['d_TRADITIOM_dormancy|up'];b,d=np.polyfit(x,y,1)
 a.scatter(x,y,s=4,c=blue,lw=0,alpha=.65)
 a.plot([x.min(),x.max()],b*np.array([x.min(),x.max()])+d,c=red)
 a.set(xlabel='Δ stromal score',ylabel='Δ TRADITIOM up')
 a.text(.02,.98,f'ρ = {x.corr(y,method="spearman"):.3f}',va='top',transform=a.transAxes,fontsize=8.1)
 a.text(.98,.035,f'Intercept {d:+.3f}',va='bottom',ha='right',transform=a.transAxes,fontsize=8.1)

 u=table(24);u=u[u.delta_treated.abs()>=.05].copy();assert len(u)==29
 u['label']=u.score.str.split('|',regex=False).str[0];labs=list(u.groupby('label').fraction_retained.max().sort_values(ascending=False).index)
 for j,sub in enumerate([labs[:11],labs[11:]]):
  a=ax('I' if j==0 else '','POETIC residual / treated change' if j==0 else '',.163+j*.319,.816,.14,.15,.004 if j==0 else None)
  for k,mark,c in [('up','o',red),('down','s',blue)]:
   v=u[u.score.str.endswith('|'+k) & u.label.isin(sub)]
   a.scatter(v.fraction_retained,[sub.index(l)+(-.125 if k=='up' else .125) for l in v.label],s=13,marker=mark,c=c,label=k.capitalize())
  yt(a,list(map(sig,sub)),8.15);zero(a);a.set_xticks([-.5,0,.5,1],labels=['−.5','0','.5','1']);a.set_xlim(-.55,1.05)
  if j==1:a.legend(loc='lower right',fontsize=8,borderpad=0,handletextpad=.1,bbox_to_anchor=(1.03,-.02))
 for j,co in enumerate(['Endothelial','CAFs','PVL']):
  m=pd.read_csv(P/'meansTrue.csv')[['Cancer Epithelial',co]].dropna()
  n=len(m);k=(m.iloc[:,0]<m.iloc[:,1]).sum()
  a=ax('J' if not j else '','ER+ paired scores' if not j else '',.701+j*.102,.83,.082,.105,.654 if not j else None)
  for row in m.values:a.plot([0,1],row,c=blue if row[0]<row[1] else grey,marker='o',ms=2,lw=.65,alpha=.82)
  a.scatter([0,1],m.median(),marker='_',s=100,color=dark,zorder=5)
  a.set(xlim=(-.25,1.25),ylim=(.02,.093),xticks=[0,1],xticklabels=['Cancer',co.replace('Endothelial','Endo.')])
  a.tick_params(axis='x',labelsize=7.95,rotation=34)
  a.text(.5,.965,f'{k}/{n}',ha='center',va='top',transform=a.transAxes,weight='bold',fontsize=8)
  if not j:a.set_yticks([.02,.05,.08],labels=['.02','.05','.08'])
  else:a.set_yticklabels([])
 save('Figure_06_Tissue_and_clinical_cohorts')
if __name__=='__main__':f4();f5();f6()
