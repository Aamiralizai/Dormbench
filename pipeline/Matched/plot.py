"""Plot current Appendix Figures S2, S3, S6 and S8 using the workbook."""
from pathlib import Path
import sys
import pandas as pd,numpy as np,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
P=Path(__file__).resolve().parent
wb=pd.ExcelFile(sys.argv[1]);O=Path(sys.argv[2]);O.mkdir(parents=True,exist_ok=True)
def sheet(n):return wb.parse('S'+str(n),header=2)
ink='#132f46';grey='#526a7d';teal='#007866';blue='#225e99';rust='#b54725';pale='#d7e3e9';gold='#b67413'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8a9eac','axes.spines.left':False,'axes.linewidth':.6,'text.color':ink,'axes.labelcolor':ink,'xtick.color':grey,'ytick.color':ink,'xtick.major.size':2.5,'ytick.major.size':0,'legend.frameon':False,'legend.fontsize':8.5,'legend.handlelength':1.4,'legend.columnspacing':1.2,'legend.handletextpad':.45})
def init(h):
 global fig
 fig=plt.figure(figsize=(7.1,h),facecolor='white')
def axes(x,y,w,h,grid='x'):
 a=fig.add_axes([x,1-y-h,w,h]);a.set_axisbelow(True);a.grid(axis=grid,color='#dfE8ef',lw=.6)
 return a
def title(letter,txt,x,y):
 fig.text(x,1-y,letter,weight='bold',color=teal,size=11,va='top')
 fig.text(x+.034,1-y-.002,txt,weight='bold',size=9.8,va='top')
def save(k):
 fig.savefig(O/(k+'.pdf'),metadata={'CreationDate':None,'Title':'DormBench Appendix Figure '+k})
 with mpl.rc_context({'svg.fonttype':'none','svg.hashsalt':'DormBench'}):
  fig.savefig(O/(k+'.svg'),metadata={'Date':None,'Title':'DormBench Appendix Figure '+k})
 for suffix,dpi in [('',600),('_proof',112)]:fig.savefig(O/(k+suffix+'.png'),dpi=dpi)
 plt.close(fig)
def legend(labels,y,colors=(blue,rust,teal),symbols=('o','s','D')):
 handles=[Line2D([],[],color=c,marker=m,lw=0,markersize=5,label=l) for c,m,l in zip(colors,symbols,labels)]
 fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,1-y),ncol=len(labels),borderaxespad=0)
def ref(a,x=.5):a.axvline(x,color=grey,ls='--',lw=.8)
def s2():
 init(6.35);s=sheet(7);c1='tam_minus_untreated_d30';c2='deprived_minus_untreated_d30'
 title('A','Mean expression at day 30',.012,.009)
 title('B','Treatment differences by gene',.523,.009)
 a=axes(.084,.074,.36,.27,'y')
 mat=s[['untreated_d30','tam_d30','deprived_d30']].to_numpy()
 for row in mat:a.plot(range(3),row,color='#b8c9d4',lw=.65,alpha=.8)
 for j,c in enumerate([grey,blue,rust]):
  a.scatter(np.full(len(s),j),mat[:,j],s=9,c=c,zorder=3)
  a.plot([j-.19,j+.19],[np.median(mat[:,j])]*2,color=ink,lw=2.2,zorder=4)
 a.set_xticks([0,1,2],labels=['Untreated','Tamoxifen','−E2']);a.set(xlim=(-.35,2.35),ylabel='log₂(count + 1)')
 a=axes(.619,.074,.345,.27,'both');a.spines['left'].set_visible(True)
 a.plot([0,6.4],[0,6.4],color=grey,ls='--',lw=.85)
 a.scatter(s[c1],s[c2],c=teal,s=17,edgecolors='white',linewidths=.35,zorder=4)
 a.set(xticks=[0,2,4,6],yticks=[0,2,4,6],xlim=(0,6.4),ylim=(0,6.4),xlabel='Tamoxifen − untreated',ylabel='−E2 minus untreated')
 title('C','Day-30 expression difference from untreated cultures',.012,.459)
 legend(['Tamoxifen','Estrogen deprivation (−E2)'],.497)
 for j in [0,1]:
  a=axes(.154+.502*j,.552,.315,.376)
  b=s.iloc[j*15:(j+1)*15];y=np.arange(15)
  a.hlines(y,b[c1],b[c2],color=grey,lw=1.1)
  a.scatter(b[c1],y-.085,marker='o',s=15,c=blue,zorder=3)
  a.scatter(b[c2],y+.085,marker='s',s=13,c=rust,zorder=3)
  a.set_yticks(y,b.gene,fontsize=8.2);a.set(ylim=(14.55,-.55),xlim=(0,6.15),xticks=[0,2,4,6],xlabel='Difference in log₂ expression')
 save('S2')
def s3():
 init(6.3)
 v=pd.read_table(P/'output/histone_values.tsv');q=sheet(20).set_index('peptide')
 for k,(name,letter) in enumerate(zip(['H4K20me3','H3K27me3','H3K9me2','H3K9me3'],'ABCD')):
  x=.012+.504*(k%2);y=.012+.324*(k//2)
  title(letter,name+' in MCF7',x,y)
  a=axes(x+.066,y+.057,.388,.191,'y')
  b=v[(v.cell_line=='MCF7')&(v.peptide==name)]
  for j,stage in enumerate(['baseline','d7','d14','d30','d60','awake','TEP']):
   z=b[b.stage==stage].L_over_H.dropna();color=[grey,grey,grey,blue,blue,rust,teal][j]
   a.scatter(j+np.linspace(-.17,.17,len(z)),z,s=13,c=color,zorder=3,alpha=.75)
   a.plot([j-.28,j+.28],[z.mean()]*2,color=ink,lw=1.7,zorder=4)
  a.set_xticks(range(7),['Base','D7','D14','D30','D60','Awake','TEP'],rotation=30,ha='right',fontsize=8.25)
  a.set_xlim(-.48,6.5);a.set_ylabel('L/H ratio',labelpad=2)
  a.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
 title('E','H4K20me3 by stage',.012,.666)
 # Use the nonmissing sample measurements plotted in A, pooling days 30 and 60.
 measured=v[(v.cell_line=='MCF7') & (v.peptide=='H4K20me3')].dropna(subset=['L_over_H'])
 stages=[('Dormant',['d30','d60']),('Awake',['awake']),('TEP',['TEP'])]
 samples=[measured.loc[measured.stage.isin(labels),'L_over_H'] for _,labels in stages]
 ratios=np.array([group.mean() for group in samples])/samples[0].mean()
 yy=q.loc['H4K20me3']
 np.testing.assert_allclose(ratios,[1,yy.MCF7_awake_over_dormant,yy.MCF7_TEP_over_dormant],rtol=1e-7)
 columns=[(.052,'left'),(.222,'right'),(.462,'right')]
 for (cx,align),label in zip(columns,['Stage','n','Relative mean']):
  fig.text(cx,.231,label,ha=align,va='center',color=ink,size=8.6,weight='bold')
 for i,((label,_),group,ratio) in enumerate(zip(stages,samples,ratios)):
  for (cx,align),value in zip(columns,[label,str(group.size),f'{ratio:.2f}']):
   fig.text(cx,.183-.049*i,value,ha=align,va='center',color=ink,size=9.4)
 title('F','Entry changes across 32 peptides',.512,.666)
 a=axes(.612,.734,.36,.18,'both')
 x=np.log2(q.MCF7_dormant_over_baseline);y=np.log2(q.T47D_d30_over_baseline)
 a.axhline(0,color=grey,lw=.65);a.axvline(0,color=grey,lw=.65)
 a.scatter(x,y,c=blue,s=14,alpha=.77)
 a.scatter(x.H4K20me3,y.H4K20me3,c=rust,marker='D',s=21)
 a.annotate('H4K20me3',(x.H4K20me3,y.H4K20me3),xytext=(-5,1),textcoords='offset points',ha='right',fontsize=8,color=rust)
 a.set(xlabel='MCF7 log₂ fold change',ylabel='T47D log₂ fold change',ylim=(-5.2,3.3))
 save('S3')
def s6():
 init(6.1)
 s=sheet(13).sort_values('observed');ys=np.arange(len(s))
 labels=[z.signature.replace('_dormancy','').replace('_hallmark','').replace('_control','').replace('TNFa_NFkB','TNFα/NFκB')+(' ↑' if z.direction=='up' else ' ↓') for z in s.itertuples()]
 title('A','Gene resampling',.012,.01)
 title('B','Leaving out one donor',.508,.01)
 for j in [0,1]:
  a=axes(.183+j*.498,.073,.28,.302)
  ref(a)
  if not j:
   a.hlines(ys,s.boot_ci_low,s.boot_ci_high,color='#aec5d6',lw=4)
   a.hlines(ys,s.loo_min,s.loo_max,color=ink,lw=1.3)
  else:
   v=sheet(15)
   for i,b in enumerate(s.itertuples()):
    u=v[(v.signature==b.signature)&(v.direction==b.direction)]
    a.scatter(u.auroc_without,np.full(len(u),i),s=9,c=grey,alpha=.45)
  a.scatter(s.observed,ys,color=rust,zorder=3,s=14)
  a.set_yticks(ys,labels,fontsize=8.1);a.set(ylim=(len(s)-.5,-.6),xlim=(-.02,1.02),xticks=[0,.25,.5,.75,1],xlabel='Compartment AUROC')
 q=sheet(22);nm=['Positive only','Equal signed','Fitted signed']
 title('C','Held-out AUROC at fixed caps',.012,.48)
 title('D','Absolute distance from 0.5',.52,.48)
 legend(nm,.528)
 for j in [0,1]:
  a=axes(.083+j*.505,.591,.382,.293,'y')
  for k,(col,c,m) in enumerate(zip(['positive','equal_signed','weighted'],[blue,rust,teal],['o','s','D'])):
   # The caps are discrete settings. Do not interpolate between them.
   a.plot(range(7),q[col+('_mean' if not j else '_abs_gap')],c=c,marker=m,ms=4,linestyle='none')
  if j==0:a.axhline(.5,c=grey,ls='--',lw=.7)
  a.set_xticks(range(7),['None','2','1','0.5','0.25','0.1','0.05'],fontsize=8.3,rotation=32)
  a.set(ylabel='Donor mean',ylim=(0,.61 if not j else .36),xlabel='Specificity cap')
 save('S6')
def s8():
 init(5.0)
 t=sheet(33)
 title('A','Cell-cycle sensitivity',.012,.01)
 title('B','Fraction of cells removed',.531,.01)
 a=axes(.167,.098,.296,.321);b=axes(.68,.098,.292,.321)
 q=t[t.signature=='TRADITIOM_dormancy']
 names=['No filter','Annotated','Top 10%','Top 20%','Top 25%','Top 30%','Top 40%','Residuals','G2M match']
 for h in (a,b):h.set_yticks(range(9),names,fontsize=8.3);h.set_ylim(8.6,-.6)
 for j,(k,l) in enumerate(zip(['TRADITIOM_dormancy','E2F_control','G2M_control'],['TRAD','E2F','G2M'])):
  a.scatter(t[t.signature==k].auroc,np.arange(9)+(j-1)*.21,marker=['o','s','D'][j],color=[blue,rust,teal][j],s=12,label=l)
 a.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=3,borderaxespad=0,fontsize=7.7,columnspacing=.7)
 ref(a);a.set(xlim=(0,.76),xticks=[0,.25,.50,.75],xlabel='AUCell AUROC')
 for j,(k,l) in enumerate(zip(['cancer','stroma'],['Cancer','Stroma'])):
  b.barh(np.arange(9)+(j-.5)*.34,q['frac_'+k+'_removed'],height=.31,color=[blue,rust][j],label=l)
 b.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=2,borderaxespad=0,fontsize=7.7)
 b.set(xlim=(0,.76),xticks=[0,.25,.50,.75],xlabel='Fraction removed')
 title('C','Hallmark comparator',.012,.56)
 z=sheet(34);z=z[z.signature=='TRADITIOM_dormancy'].set_index('direction')
 a=axes(.081,.657,.374,.239,'y')
 u=pd.read_csv(P/'input/wp2n_hallmark_reference.csv')
 a.hist(u.auroc,bins=np.linspace(0,1,16),color='#b1c9d8',edgecolor='white')
 for k,col in [('up',rust),('down',teal)]:
  val=z.loc[k,'auroc'];a.axvline(val,color=col,lw=1.6);a.text(val+.02,.94,k.title(),color=col,transform=a.get_xaxis_transform(),va='top',weight='bold',size=8.5)
 a.set(xlim=(0,1),xticks=[0,.25,.5,.75,1],xlabel='Mean-expression AUROC',ylabel='Modules')
 title('D','Twenty held-out Wu donors',.525,.56)
 s=sheet(35).sort_values('equal_signed_auc')
 a=axes(.615,.649,.358,.247,'y')
 for i,r in enumerate(s.itertuples()):
  a.plot([0,1,2],[r.positive_auc,r.equal_signed_auc,r.weighted_auc],color='#afc1ce',lw=.65)
 for j,col in enumerate(['positive_auc','equal_signed_auc','weighted_auc']):
  a.scatter(np.full(len(s),j),s[col],s=10,color=[blue,rust,teal][j],zorder=3)
  a.plot([j-.18,j+.18],[s[col].mean()]*2,color=ink,lw=2,zorder=5)
 a.axhline(.5,color=grey,lw=.8,ls='--')
 a.set(ylim=(0,.76),xlim=(-.42,2.42),ylabel='AUROC',yticks=[0,.25,.5,.75])
 a.set_xticks(range(3),['Positive\nonly','Equal\nsigned','Fitted\nsigned'],fontsize=8.6)
 save('S8')
s2();s3();s6();s8()
