"""Recompute S2 from the source score cache or verify it from aggregate statistics."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, skew, kurtosis

BASE=Path(__file__).resolve().parent
KEY=['method','signature','direction']
CANCER='Cancer Epithelial'
STROMA=['CAFs','PVL','Endothelial']
def digest(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()

def calculate(cache,save):
    save.mkdir(exist_ok=True,parents=True)
    frame=pd.read_csv(cache)
    assert digest(cache)==json.loads((BASE/'source.json').read_text())['sha256'], 'Check the score file digest'
    for row in pd.read_table(BASE/'G2M_comparators.tsv').itertuples():
        y=frame[row.signed_TRADITIOM+'|TRADITIOM_dormancy|combined']
        x=frame[row.G2M_control+'|G2M_control|up']
        np.testing.assert_allclose(x.corr(y),row.pearson_r,rtol=0,atol=1e-12)
    ct=frame.celltype_major
    g=frame['AUCell|G2M_control|up'].to_numpy()
    cut=np.quantile(g,.75)
    cyc=frame.celltype_minor.str.contains('cycling',case=False,na=False).to_numpy()
    keep=(g<=cut)&~cyc
    allcells=np.ones(len(g),dtype=bool)
    assert (len(g),int(keep.sum()),(~cyc).sum())==(100064,74259,92664)
    f4=pd.read_csv(BASE.parent/'Figures/Replot/cells.csv.gz')
    assert (ct==f4.ct).all() and np.array_equal(keep,f4.keep)
    for field,name in [('cycle','AUCell|G2M_control|up'),('signed','AUCell|TRADITIOM_dormancy|combined'),('awake','AUCell|Awakening_AI|up')]:
        np.testing.assert_allclose(frame[name],f4[field],rtol=0,atol=1e-9)
    red=pd.read_csv(BASE.parent/'Recovered/results/wp2b_revision_columns.csv.gz')
    for c in red:
        if '|' in c:
            ix=red[c].notna()
            assert ix.sum()==11878
            np.testing.assert_allclose(frame.loc[ix,c],red.loc[ix,c],atol=1e-12,rtol=0)
    for method in ['AUCell','scanpy']:
        pre=method+'|TRADITIOM_dormancy|'
        np.testing.assert_allclose(frame[pre+'up']-frame[pre+'down'],frame[pre+'combined'],atol=1e-10)
    cols=sorted(c for c in frame if c.endswith(('|up','|down')) and 'G2M' not in c and 'E2F' not in c)
    assert len(cols)==58
    groups=sorted(ct.unique())
    masks={(label,c):mask&(ct==c).to_numpy() for c in groups for label,mask in [('all',allcells),('retained',keep)]}
    moments=[]; means=[]; pairs=[]
    for c in cols+[m+'|TRADITIOM_dormancy|combined' for m in ['AUCell','scanpy']]:
        y=frame[c].to_numpy()
        assert np.isfinite(y).all()
        for label,mask in [('all',allcells),('retained',keep)]:
            a=g[mask]-g[mask].mean()
            b=y[mask]-y[mask].mean()
            moments.append([*c.split('|'),label,len(a),np.sum(a*a),np.sum(b*b),np.sum(a*b)])
            for group in groups:
                v=y[masks[label,group]]
                means.append([*c.split('|'),label,group,len(v),np.sum(v)])
        if c not in cols: continue
        p=y[masks['retained',CANCER]]
        for cmp in STROMA:
            n=y[masks['retained',cmp]]
            wins=rankdata(np.concatenate([p,n]),method='average')[:len(p)].sum()-len(p)*(len(p)+1)/2
            pairs.append([*c.split('|'),cmp,len(p),len(n),wins,skew(p),kurtosis(p,fisher=True)])
    for name,rows,fields in [('moments',moments,['population','n','ss_g2m','ss_score','cross']),('compartments',means,['population','compartment','n','score_sum']),('pairs',pairs,['comparison','n_cancer','n_stroma','wins_plus_half_ties','skew','excess_kurtosis'])]:
        pd.DataFrame(rows,columns=KEY+fields).to_csv(save/(name+'.tsv'),index=False,sep='\t',float_format='%.17g')
    rec=dict(input=cache.name,sha256=digest(cache),numpy=np.__version__,pandas=pd.__version__,python=sys.version.split()[0],
             n_all=len(g),n_retained=int(keep.sum()),n_annotation_only=int((~cyc).sum()),g2m_q75=float(cut),
             cycling_annotations=frame.celltype_minor[cyc].value_counts().to_dict(),excluded_by_annotation_at_or_below_q75=frame.celltype_minor[cyc&(g<=cut)].value_counts().to_dict())
    (save/'source.json').write_text(json.dumps(rec,indent=2)+'\n',encoding='utf8')
    print('Input identity, 100064 plot records and 11878 overlapping scores verified')
    print(rec)

def verify(folder,book=None):
    def read(n):return pd.read_csv(folder/(n+'.tsv'),sep='\t',float_precision='round_trip')
    mm=read('moments')
    mm['r']=mm.cross/np.sqrt(mm.ss_g2m*mm.ss_score)
    comp=pd.read_table(BASE/'G2M_comparators.tsv')
    assert len(comp)==4 and (comp.n==100064).all()
    np.testing.assert_allclose(comp.cross/np.sqrt(comp.ss_score*comp.ss_g2m),comp.pearson_r,atol=1e-12,rtol=0)
    both=mm.query('direction=="combined" and population=="all"').set_index("method")
    for c in comp.query('G2M_control=="AUCell"').itertuples():
        assert abs(c.pearson_r-both.loc[c.signed_TRADITIOM,'r'])<1e-12
    print(comp[['signed_TRADITIOM','G2M_control','n','pearson_r']].to_string(index=False))
    cc=read('compartments')
    cc['mean']=cc.score_sum/cc.n
    pp=read('pairs').set_index(KEY+['comparison'])
    rows=[]
    for _,row in mm[(mm.population=='all')&(mm.direction!='combined')].iterrows():
        k=tuple(row[l] for l in KEY)
        q=cc[(cc.method==k[0])&(cc.signature==k[1])&(cc.direction==k[2])]
        def order(p):return q[q.population==p].set_index('compartment')['mean'].sort_values(ascending=False)
        a=order('all');b=order('retained')
        cmp=b.loc[STROMA].idxmax()
        v=pp.loc[k+(cmp,)]
        n=v.n_cancer
        auc=v.wins_plus_half_ties/(n*v.n_stroma)
        bimod=(v['skew']**2+1)/(v.excess_kurtosis+3*(n-1)**2/((n-2)*(n-3)))
        rows.append([*k,row.r,a.index[0],b.index[0],b.index.get_loc(CANCER)+1,len(b),b[CANCER],cmp,b[cmp],auc,bimod])
    names=KEY+' corr_g2m top_all top_noncycling cancer_rank_noncycling n_compartments cancer_mean_nc best_stromal best_stromal_mean_nc auroc_cancer_vs_stroma_nc bimodality_in_cancer_nc'.split()
    s=pd.DataFrame(rows,columns=names)
    assert len(s)==58
    print(mm[(mm.signature=='TRADITIOM_dormancy')][KEY+['population','n','r']].to_string(index=False))
    if book:
        w=pd.read_excel(book,sheet_name='S2',header=2)
        pd.testing.assert_frame_equal(s,w,check_dtype=False,rtol=1e-10,atol=1e-12)
        print('All S2 cells reproduced from the aggregate files')
    return s
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--book',type=Path)
    args=parser.parse_args()
    if args.scores and not args.out:parser.error('Choose an output directory with --out')
    if args.scores:calculate(args.scores,args.out)
    d=args.out if args.scores else BASE
    s=verify(d,args.book)
    if args.out:
        args.out.mkdir(exist_ok=True,parents=True)
        s.to_csv(args.out/'S2.tsv',sep='\t',index=False,float_format='%.17g')
