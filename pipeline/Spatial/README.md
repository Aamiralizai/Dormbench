# Visium analysis and donor replication

Use the DormBench_Analysis directory created by run.py with --keep-inputs as the working directory for these commands. The lightweight check needs the packages in requirements.txt. For plots and the raw-input analysis, install the packages in Harmonized/requirements.txt with Python 3.13. The code reads the workbook in the directory above the analysis folder.

```bash
python Spatial/check.py ../DormBench_BIB_Supplementary_Tables.xlsx
python Spatial/plot.py ../DormBench_BIB_Supplementary_Tables.xlsx artwork
```

## Recompute the six sections

Download [filtered counts](https://zenodo.org/records/4739739/files/filtered_count_matrices.tar.gz), [metadata](https://zenodo.org/records/4739739/files/metadata.tar.gz) and [tissue positions](https://zenodo.org/records/4739739/files/spatial.tar.gz) from [Wu and Swarbrick, Zenodo 4739739](https://doi.org/10.5281/zenodo.4739739) into a directory named archives next to DormBench_Analysis. Keep the three tar.gz files intact. The script verifies the SHA-256 values and extracts the files into a temporary directory. The other inputs are the supplied Bulk/signature_panel.csv and the aggregate Wu reference means in Spatial/input. Use a new result directory for each run.

```bash
python Spatial/spatial.py ../archives . ../spatial_results
python Spatial/check.py ../DormBench_BIB_Supplementary_Tables.xlsx ../spatial_results
python Spatial/plot.py ../DormBench_BIB_Supplementary_Tables.xlsx artwork ../spatial_results
```

The script uses the filtered count matrices, matches the pathologist labels by spot barcode, retains tissue spots with positive counts and combines duplicate symbols. Genes must be detected in at least 1% of retained spots and at least ten spots, with nonzero variance. Scores average gene z-scores after log1p normalization to 10,000 counts per spot. At least five mapped genes are required. The filtered up arm retains genes absent from the reference or with maximum absolute mean difference from cancer epithelium across other compartments at most 0.5. This yields 722 of 821 genes before section-specific mapping.

For each signature, markers are ranked by the mean in the target compartment minus the largest other mean. Select 50 available genes per stromal compartment after excluding the signature. Average the CAF, endothelial and perivascular-like marker scores. The continuous analysis uses Spearman correlation across spots within each section. For depth sensitivity, partial rank correlation controls for log10 library size. The regional sensitivity regresses the observed and null scores separately on log10 library size across the section before calculating AUROC.

## Output definitions

- sections.tsv gives the 48 section-by-score results. Cancer is the positive class. A regional comparison requires at least 20 spots per group. Broad labels allow other tissue components such as lymphocytes but exclude joint cancer and stroma. Strict labels require only the specified component. Columns ending in pure refer to strict labels. See labels.tsv for the exact assignments and counts. Blank regional fields indicate insufficient spots.
- Each matched null uses 1,000 draws without replacement within expression deciles per draw, excluding the tested arm and selected marker genes. The section order and random seed are in inputs.json. Standardized differences use the null sample SD. The empirical two-sided P values compare absolute distances from the null mean using a plus-one correction. They are exploratory gene-set comparisons within sections.
- regional_sign.tsv contains the two-sided exact sign test for TRADITIOM-up regional AUROC minus its matched mean across eligible sections. Zero differences are excluded. One eligible strict section cannot support a cross-section comparison. Continuous correlations are reported descriptively.
- boxplots.tsv retains the CID4535 broad-group quartiles and whiskers within 1.5 interquartile ranges. No spot identifiers or raw study matrices are needed to plot the supplied summaries.
- S5 uses S38b for paired mean per-cell scores in 15 ER-positive donors after Wu exclusion. The check uses S38 per_cell_score_genes for exact paired Wilcoxon tests and Benjamini–Hochberg adjustment within each compartment. Pseudobulk ranks are a separate statistic.
