"""Label the populations used in Figure 4. Run with workbook and output directory."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import replot as p
def render(name):
    titles={'TRADITIOM and G2M':'TRADITIOM and G2M in all cells',
            'Mean by compartment':'Mean by compartment',
            'Association with G2M':'G2M in all cells',
            'Cancer versus highest-scoring stroma':'Highest-scoring stromal comparator',
            'Awakening AI, upregulated arm':'Awakening AI up arm after filtering'}
    for item in p.fig.texts:
        if item.get_text() in titles:item.set_text(titles[item.get_text()])
    a,b,c,d,e,f=p.fig.axes
    a.text(.96,.84,'n = 100,064',ha='right',transform=a.transAxes,color=p.grey)
    d.legend(ncol=2,loc='lower right',bbox_to_anchor=(1.04,1.012),borderaxespad=0)
    d.set_xlabel('Pearson correlation with G2M')
    e.set_xlabel('Cancer versus stroma after filtering (AUROC)')
    f.set_xlabel('AUCell score')
    s=p.table(2).query("method == 'AUCell'")
    ref=s.pivot(index='signature',columns='direction',values='corr_g2m').sort_values('up')
    assert len(ref)==18
    for col,mark in zip(['up','down'],d.collections):
        vals=np.ma.filled(mark.get_offsets()[:,0],np.nan)
        np.testing.assert_allclose(vals,ref[col].to_numpy(),equal_nan=True)
    rank=s[s.direction=='up'].sort_values('auroc_cancer_vs_stroma_nc')
    np.testing.assert_allclose([r.get_width() for r in e.patches],rank.auroc_cancer_vs_stroma_nc)
    curves=pd.read_csv(p.P/'cells.csv.gz')
    assert len(curves)==100064 and curves.keep.sum()==74259
    assert int(sum(r.get_height() for r in c.patches))==14941
    assert np.isclose(curves.signed.corr(curves.cycle),-0.60658143447)
    print('Figure 4 panels A, C, D and E checked against the cell records and Table S2.')
    import matplotlib as mpl
    p.fig.savefig(p.out/'Figure_4.png',dpi=600)
    with mpl.rc_context({'svg.fonttype':'none'}):
        flags=[(a,a.get_rasterized()) for a in p.fig.axes[0].collections]
        for a,f in flags:a.set_rasterized(False)
        p.fig.savefig(p.out/'Figure_4.svg')
        for a,f in flags:a.set_rasterized(f)
    original(name)
if __name__=='__main__':
    original=p.save
    p.save=render
    p.f4()
