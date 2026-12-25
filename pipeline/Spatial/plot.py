"""Rebuild S4 from section summaries and S5 from the per-cell scores in S38b."""
from pathlib import Path
import sys
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

D = Path(sys.argv[3]) if len(sys.argv)>3 else Path(__file__).resolve().parent / "output"
navy, teal, rust, slate = "#132e46", "#007769", "#ad3e2e", "#436076"
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42,
    "axes.edgecolor":"#97acb8","text.color":navy,"xtick.color":navy,"ytick.color":navy,
    "axes.labelcolor":navy,"axes.spines.top":False,"axes.spines.right":False})
cmap = LinearSegmentedColormap.from_list("rho",[rust,"#fffefd",teal])


def save(fig, out, name):
    for ext, dpi in [(".pdf",450),(".png",450),("_proof.png",125)]:
        options = {"metadata":{"CreationDate":None}} if ext==".pdf" else {}
        fig.savefig(out/(name+ext), dpi=dpi, **options)
    plt.close(fig)


def spatial(out):
    df = pd.read_table(D/"sections.tsv")
    r = df[df.signature=="TRADITIOM_up"].set_index("sample")
    filtered = df[df.signature=="TRADITIOM_up_corr"].set_index("sample").loc[r.index]
    fig = plt.figure(figsize=(7.6,7.0))
    def label(x,y,s,size=9,color=navy,bold=False,align="left"):
        fig.text(x,1-y,s,va="center",ha=align,fontsize=size,color=color,
                 weight="bold" if bold else "normal")
    def title(y,key,text):
        label(.01,y,key,13,teal,True)
        label(.055,y,text,11,navy,True)
    title(.025,"A","Spearman correlation with stromal markers by tissue section")
    names=["TRADITIOM-up","Filtered up","TRADITIOM-down","PreAdapted-up","Ren-15","EMT","E2F","G2M"]
    d = df.pivot(index="signature",columns="sample",values="rho_stromal").loc[df.signature.unique(),r.index]
    assert df.signature.unique().tolist()==["TRADITIOM_up","TRADITIOM_up_corr","TRADITIOM_down",
                                             "PreAdapted_up","Ren15","EMT","E2F","G2M"]
    for j,sample in enumerate(r.index):
        label(.287+.128*j,.081,sample,8.5,slate,True,"center")
    for i,name in enumerate(names):
        y=.122+.038*i
        label(.012,y,name,8.8,navy,i==0)
        for j,v in enumerate(d.iloc[i]):
            x=.287+.128*j
            fig.add_artist(mpl.patches.Rectangle((x-.063,1-y-.018),.126,.036,
                           transform=fig.transFigure,facecolor=cmap(.5+v/1.6),edgecolor="none"))
            label(x,y,f"{v:+.3f}".replace("-","−"),9,"white" if abs(v)>.58 else navy,i==0,"center")
    title(.458,"B","TRADITIOM-up and the matched-gene comparison")
    for j,(values,heading,lo,hi) in enumerate([
        ([r.rho_null_mean,r.rho_stromal],"Spearman ρ",-.4,.55),
        ([filtered.z_rho,r.z_rho],"Standardized difference from null",0,14)]):
        a=fig.add_axes([.166+.462*j,.294,.353,.176])
        y=np.arange(6)
        a.axvline(0,ls="--",lw=.8,color="#809aa8",zorder=0)
        a.hlines(y,values[0],values[1],color="#90acb7",lw=1.8)
        a.scatter(values[0],y,marker="s",s=32,facecolor="white",edgecolor=rust,lw=1.3,zorder=3)
        a.scatter(values[1],y,s=30,color=teal,zorder=4)
        a.set(ylim=(5.6,-.6),xlim=(lo,hi),yticks=y)
        a.set_yticklabels(r.index if not j else [""]*6,fontsize=8.7)
        a.set_xticks([-.4,-.2,0,.2,.4] if not j else [0,3,6,9,12])
        a.tick_params(axis="y",length=0)
        a.tick_params(axis="x",labelsize=8,length=2)
        a.spines["left"].set_visible(False)
        a.set_title(heading,fontsize=9.1,color=navy,pad=5,weight="bold")
    label(.014,.769,"●  TRADITIOM-up",9,teal,True)
    label(.303,.769,"□  Null mean (left) or filtered TRADITIOM-up (right)",9,rust,True)
    title(.82,"C","Regional AUROC for TRADITIOM-up at ≥20 spots per group")
    xx=[.013,.185,.365,.551,.672,.797,.941]
    def row(y,vs,head=False):
        for j,(x,v) in enumerate(zip(xx,vs)):
            label(x,y,v,8.4 if head else 9,slate if head else navy,head,"left" if j<2 else "center")
    row(.864,["Section","Rule","Cancer / stroma","AUROC","Null mean","Difference","Depth adj."],True)
    for i,(k,rule) in enumerate([("CID4535","broad"),("CID44971","broad"),("CID4535","pure")]):
        y=.898+.036*i
        if i!=1:fig.add_artist(mpl.patches.Rectangle((.008,1-y-.017),.99,.034,
                 transform=fig.transFigure,facecolor="#eef4f6",edgecolor="none"))
        a=r.loc[k];v=a["auroc_"+rule];u=a["auroc_null_mean_"+rule]
        pair=f"{a['n_cancer_'+rule]} / {a['n_stroma_'+rule]}"
        row(y,[k,"Strict" if rule=="pure" else "Broad",pair,f"{v:.3f}",f"{u:.3f}",
               f"{v-u:+.3f}".replace("-","−"),f"{a['auroc_depthadj_'+rule]:.3f}"])
    save(fig,out,"S4")


def replication(book,out):
    d=pd.read_excel(book,sheet_name="S38b",header=2).pivot(
        index="donor_id",columns="compartment",values="TRADITIOM_dormancy")
    fig,axes=plt.subplots(1,3,figsize=(8.2,3.06))
    fig.subplots_adjust(left=.091,right=.99,bottom=.23,top=.87,wspace=.17)
    for j,(a,key,name) in enumerate(zip(axes,["Endothelial","CAFs","PVL"],
              ["Endothelium","Fibroblasts (CAF)","Perivascular-like"])):
        x,y=d[key],d["Cancer Epithelial"]
        assert len(d)==15 and (x>y).all()
        a.set_title("ABC"[j]+"   "+name,loc="left",fontsize=10.4,weight="bold",color=navy,pad=8)
        a.plot([-.01,.115],[-.01,.115],ls="--",color=slate,lw=1.05)
        a.scatter(x,y,s=30,facecolor=teal,edgecolor="white",lw=.55,zorder=4)
        a.set(xticks=[0,.03,.06,.09],yticks=[0,.03,.06,.09],
              xlim=(-.01,.115),ylim=(-.01,.115),aspect="equal")
        a.grid(color="#e2ebef",lw=.75)
        a.tick_params(length=2,labelsize=8.4,labelleft=not j)
        a.text(.04,.925,f"{(x>y).sum()}/{len(d)} lower in cancer",transform=a.transAxes,
               fontsize=8.6,weight="bold",color=teal)
    axes[0].set_ylabel("Cancer epithelial score",fontsize=9.7)
    fig.text(.54,.036,"Paired stromal score",ha="center",fontsize=9.7)
    save(fig,out,"S5")


if __name__=="__main__":
    book,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True,parents=True)
    spatial(out)
    replication(book,out)
