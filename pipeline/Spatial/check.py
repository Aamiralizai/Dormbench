"""Verify section summaries, the S4 regional comparisons and all S5 donor pairs."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon, false_discovery_control

def main():
    book = pd.ExcelFile(sys.argv[1])
    root = Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).resolve().parent/"output"
    d = pd.read_table(root/"sections.tsv")
    labels = pd.read_table(root/"labels.tsv", keep_default_na=False)
    assert d.shape[0]==48 and not d.duplicated(["sample","signature"]).any()
    assert (d.groupby("sample").size()==8).all()
    primary = d[d.signature=="TRADITIOM_up"].set_index("sample")
    assert primary.n_spots.sum()==15601 and primary.n_genes_signature.eq(821).all()
    assert d.loc[d.signature=="TRADITIOM_up_corr","n_genes_signature"].eq(722).all()
    assert primary.n_spots.sort_index().equals(labels.groupby("sample").n_spots.sum().sort_index())
    np.testing.assert_allclose((d.rho_stromal-d.rho_null_mean)/d.rho_null_sd,d.z_rho,atol=1e-9)
    np.testing.assert_allclose(primary.rho_stromal.median(),.4304493832,atol=1e-8)
    np.testing.assert_allclose(primary.rho_stromal_partial_logUMI.median(),.4191190409,atol=1e-8)
    stats = pd.read_table(root/"regional_sign.tsv").set_index("rule")
    for key, rule, eligible in [("broad","broad",2),("pure","strict",1)]:
        for group in ("Cancer","Stroma"):
            counts = labels[labels["group_"+key]==group].groupby("sample").n_spots.sum()
            np.testing.assert_array_equal(d["n_"+group.lower()+"_"+key], d["sample"].map(counts).fillna(0))
        ok = (d["n_cancer_"+key]>=20) & (d["n_stroma_"+key]>=20)
        assert ok.equals(d["auroc_"+key].notna()) and ok.sum()==eligible*8
        delta = d["auroc_"+key]-d["auroc_null_mean_"+key]
        np.testing.assert_allclose(delta/d["auroc_null_sd_"+key],d["z_auroc_"+key],atol=1e-8)
        v = delta[d.signature=="TRADITIOM_up"].dropna()
        assert len(v)==eligible and (v<0).sum()==stats.loc[rule,"below"]==eligible
        if eligible==2:
            assert binomtest(2,2).pvalue==stats.loc[rule,"two_sided_sign_p"]==.5
        else:
            assert pd.isna(stats.loc[rule,"two_sided_sign_p"])
    print("S4 verified 48 summaries, 15,601 spots and 2 broad / 1 strict sections")
    scores = book.parse("S38b",header=2).pivot(index="donor_id",columns="compartment",values="TRADITIOM_dormancy")
    results = book.parse("S38",header=2)
    for comp in ("Endothelial","CAFs","PVL"):
        gap = scores["Cancer Epithelial"]-scores[comp]
        assert len(gap)==15 and (gap<0).all()
        block = results[(results.statistic=="per_cell_score_genes") & (results.compartment==comp)]
        np.testing.assert_allclose(false_discovery_control(block.wilcoxon_p),block.p_adj)
        line = block[block.signature=="TRADITIOM_dormancy|up"].iloc[0]
        np.testing.assert_allclose([gap.mean(),wilcoxon(gap,method="exact").pvalue],
                                   [line.mean_diff,line.wilcoxon_p])
        assert line.p_adj<=.0002
        print("S5",comp,"15/15 lower in cancer, mean difference",gap.mean(),"q",line.p_adj)

if __name__=="__main__":
    main()
