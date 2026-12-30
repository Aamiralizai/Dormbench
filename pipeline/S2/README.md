# Reproducing Table S2 and Figure 4

Run these commands from DormBench_Analysis created with --keep-inputs using the analysis dependencies.

```
python S2/reconcile.py --book ../DormBench_BIB_Supplementary_Tables.xlsx
python S2/check_contrasts.py ../DormBench_BIB_Supplementary_Tables.xlsx
python Figures/Replot/figure4.py ../DormBench_BIB_Supplementary_Tables.xlsx artwork
```

The input for this analysis is the full processed Wu score matrix identified in source.json. The digest and software versions describe the input file and the present calculations from scores. They do not establish the software used to generate the original scores from expression. Full replay also requires the external file Recovered/results/wp2b_revision_columns.csv.gz. This reduced matrix has values for only 11,878 cells in the relevant columns. The full input was checked against those values, the complete plotting vectors and the filter mask. It is not distributed here. To repeat the calculation with a local copy of the same input, compare the SHA256 digest and run

```
python S2/reconcile.py --scores PATH_TO/wp2b_cell_scores.csv.gz --out rebuilt --book ../DormBench_BIB_Supplementary_Tables.xlsx
```

The default calculation uses aggregate statistics. The file moments.tsv contains centered sums of squares and cross products for each arm and the two signed TRADITIOM scores against AUCell G2M. Signed scores equal up minus down. Compartment sums and counts are in compartments.tsv. The file pairs.tsv records pairwise wins with half credit for ties against the highest scoring stromal compartment and the moments used for bimodality. The comparator is selected separately for each method and arm from endothelium, CAFs and PVL. S2.tsv contains the results. The workbook comparison derives all 58 rows from the aggregates independently of S2.tsv.

Correlation and top_all in S2 use all 100,064 cells. Other compartment results and AUROCs use 74,259 cells after removing minor labels containing cycling regardless of case and values strictly above the full AUCell G2M 75th percentile. Ties are retained unless excluded by annotation. Pooled correlations describe cells without donor level inference. Filtering changes both score range and cell composition.

The additional contrast script checks endothelial comparisons in S33, recomputes donor means and adjusted probabilities from reported empirical tests, checks the recorded matched intervals, repeats candidate selection and evaluates the paired mouse contrasts and specificity ratio. It does not regenerate matched random gene sets.


## Wu scoring run and choice of comparator

The 27 July 2026 scoring log identifies the Wu matrix, preprocessing and score output. The subsequent direction analysis records the two sample sizes. The original run log is outside this distribution. The environment for the current calculations is Python 3.13.11 with the versions in requirements.txt. The historical logs do not record exact upstream package versions.

G2M_comparators.tsv provides the pooled signed correlations and centered sums for each combination of methods. G2M refers to G2M_control here. Holding the G2M method fixed at AUCell gives correlations of −0.607 for AUCell TRADITIOM and −0.642 for Scanpy TRADITIOM. Using Scanpy for both scores gives −0.669. The latter changes the comparator as well as the signature method. Table S2 and Figure 4 use AUCell G2M throughout. These are descriptive correlations across cells.
