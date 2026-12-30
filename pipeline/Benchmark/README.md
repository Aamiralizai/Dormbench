# Testing transfer of a score to tissue mixtures

Use Python 3.13 and the analysis supplement. The public scripts use the processed inputs in the supplement. No individual study data are distributed in the public pipeline. Run from an extracted DormBench_Analysis working copy.

```
python Benchmark/check_benchmark.py
python Benchmark/benchmark.py ../benchmark_results
python Benchmark/sensitivity.py ../benchmark_results
python Benchmark/figures.py ../artwork
```

For full rescoring, complete Cutoffs/prepare_replay.py as documented in Cutoffs/README.md. Call `python Benchmark/rescore.py REPLAY_DIRECTORY ../export` and use the four exported TSV.GZ files in Benchmark in a working copy. The input depends on the frozen features and mapping checks. Benchmark/rescore.log lists local input digests. The matched model mixtures use two experimental contrasts, three libraries per group and donor backgrounds from Global Atlas and HTAPP. Use Matplotlib 3.10.6 for artwork. All tests in this folder are exploratory.

## Reading the results

1. Choose the interpretation of the score and fix its direction before examining performance. Table S93 shows the number of mapped genes, calibration markers and minimum pure target minus maximum pure comparator. Named two-arm scores use mean up minus mean down ranks. Inverse G2M and E2F use negative mean ranks. A minimum of 20 genes and 60% coverage per arm applies to the five standard scores. The two short proxies retain the coverage rule only. Unavailable NR2F1 results for matrix mixtures reflect coverage of 6/11. Inspect coverage.tsv.gz for membership.
2. Check changes in the score separately from ordering and cutoff performance. S94 uses the same backgrounds, shares, feature space within model and repeated splits for every score. parameters.tsv.gz supplies the pure scores, slope and marker endpoints. components.tsv.gz gives six raw scores and six estimated fractions per row. Each score excludes its own genes from the marker panel. The slope and both marker endpoints use the same 13 Wu donors. The marker set therefore varies by score. This compares complete procedures and does not isolate gene-list effects. Score units are specific to each list. Median shift is the donor median of the six-library median absolute differences from raw pure scores. Within and pooled are target over comparator probabilities within a donor background and across all backgrounds, with half credit for ties. The three methods are raw, marker adjusted and adjustment using known RNA fractions. Zero and full are rates of high calls using the raw training midpoint for each split. Blank fields indicate no classification for short proxies. Model labels alone cannot establish dormancy.
3. Before transferring a cutoff, specify acceptable rates for both comparator and target samples. S95 counts the four model and collection settings meeting each ceiling and floor by point estimate. The grid changes performance criteria only. It does not optimise the midpoints.
4. S96 gives changes from raw ordering for the equally pooled three nonzero fractions of S91. Each donor pair contributes 81 comparisons from three libraries and three fractions on each side. Resample donor backgrounds 5,000 times using the same multiplicities for both sides and both methods. Intervals are pointwise percentiles with calibration, model inputs and study mix conditional on the empirical sample. Do not count individual pairs as independent or interpret the intervals as simultaneous.
5. S97 crosses each Wu omission with removal of one library per model group at 50% equal background. The four remaining holdout pairs each use one training library per group. Refit both marker endpoints and the slope from the remaining Wu donor statistics. Index libraries as in Cutoffs/libraries.tsv. Zero indices and none denote no omission. Compare the 117 combined perturbations per setting with the single-factor perturbations. They share data and are not independent experiments.
6. S98 gives equal donor weights, equal total weight for each of seven Global studies and omission of each study. Zero and full refer to 50% equal background. Ordering change pools 20%, 50% and 80% equally and uses the same weights for target and comparator backgrounds. HTAPP has one source, precluding a study omission.

S11 displays S95 and S96. S12 uses S94 and S100. Explicitly report proliferation controls and obtain independent cell-fate evidence before interpreting the labels as reversible arrest.

## Sensitivity to mixture design, backgrounds and marker selection

Run sensitivity.py from an extracted study copy. It reads S94 plus parameters, components, coverage and common in Benchmark. All rates in the tables are proportions. Figures give percentages. Use unrounded rates for classification. The marker adjustment uses the slope fitted for each score. Marker endpoints are re-estimated for the shared panel. S100 and S102 use equal shares at 50% background RNA.

- S99 counts settings meeting both criteria per score, method, background fraction and lineage recipe. Observed shares are proportional to the three background lineages' captured UMI totals in the selected specimen.
- S100 includes raw decision counts, donor means, a difference of medians and pointwise 95% paired percentile intervals. Within each of the 20 comparisons, resample donor rows 10,000 times with NumPy generator seed 202701, iterating in sorted model, atlas and score order. A row contains all model libraries and overlapping splits. Calibration and libraries remain fixed. The loo columns count single-background omissions meeting both criteria and changing the original status. The intervals describe each comparison separately. No familywise coverage is intended.
- S101 reports overlap in both directions and concordant arm assignments for mapped TRADITIOM and Latency genes.
- S102 compares the score-specific markers (own) with a shared set (common). Within model, exclude the union of all five eligible scores from the marker list. The common.tsv.gz file contains the refitted endpoints and estimated fractions for the six libraries per background, generated by rescore.py using the same Wu donors. Scoring weights, slopes and training midpoints stay fixed. The two short proxies are outside this classification analysis.

check_benchmark.py regenerates all ten tables and compares S100 and S102 to S94. Source files for full rescoring are specified in the analysis supplement. Offline checks do not download or reprocess raw sequencing data.
