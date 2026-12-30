# Model cutoffs and mixture replay

This directory contains the 18 raw training midpoints reconstructed from the public source profiles using the archived model definitions. These are calculated study thresholds. The synthetic example has separate values.

## Direct verification

From this directory, run the following command using pandas and NumPy.

```
python check_decisions.py
```

The six libraries per model appear in order in libraries.tsv. Positions 1–3 are comparison libraries and positions 4–6 are target libraries. scores.tsv gives six numerical scores per model, donor background, RNA fraction, recipe and method. For each model the nine rows of MCF7_cutoffs.tsv or Matrix_cutoffs.tsv correspond in order to the nine characters in each model_folds.tsv call string. The first three splits hold out the first comparison library against each target library in turn.

For each split remove the two held-out libraries and average the four remaining pure raw scores. Classify each held-out score at or above that midpoint as high. The midpoint stays fixed across methods, fractions and donors. Every binary call is tested directly, including 3,288 rows × 9 splits × 2 targets = 59,184 calls. The same donors and libraries recur. The unit for uncertainty is the donor. Zero-background rows use one shared pure-model calculation with no donor contribution. The donor field on those rows is a storage convention.

S58 reports the marker fraction mean absolute error as mae for the mixture, repeated alongside all methods. It does not measure error in the supplied known fraction. S57 columns ending in _median, _lo and _hi refer to signed changes or the paired gain. The _abs, _abs_lo and _abs_hi columns give the median absolute change and its direct 95% donor percentile interval. Code/intervals.py recomputes the latter from S56 with seed 510 and 5,000 draws. Tables/primary_decisions.tsv separates the two classification criteria from the reduction in the tissue endpoint. Unadjusted scores provide the tissue reference.

## Complete expression replay

The source expression data remain in their original repositories. Use a clean Python environment with pandas, NumPy, SciPy and h5py. The verification run used Python 3.13.11, pandas 2.3.3, NumPy 2.5.1, SciPy 1.18.0 and h5py 3.15.1 on Windows. The files below use the exact local names in Code/Phases/DormBench_Phase06/config/sources.tsv. This registry gives download URLs and the original recorded hashes. Download the two H5ADs, the two model matrices, hgnc_complete_set.txt and hallmark.gmt. Also obtain the [Wu count archive](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE176nnn/GSE176078/suppl/GSE176078_Wu_etal_2021_BRCA_scRNASeq.tar.gz) as GSE176078_Wu_etal_2021_BRCA_scRNASeq.tar.gz. Its checksum is in Code/Phases/DormBench_Phase05/config/provenance.tsv.

```
python prepare_replay.py INPUT_DIRECTORY NEW_RUN_DIRECTORY
```

Use a new output directory. The helper creates a separate copy of the relevant code, validates the public source files, aggregates Wu, HTAPP and Global profiles, computes the scores and runs the comparisons. The previously archived scripts and lock files are unchanged. The full replay needs disk space for several gigabytes of source files, the extracted Wu matrix and derived counts. To repeat just the output comparison use the command below.

```
python check_decisions.py NEW_RUN_DIRECTORY/results
```

## Input identity and limits

The Global and HTAPP H5AD files, Wu archive, hallmark library and experimental model counts were verified against the original file hashes. The HGNC endpoint is updated over time. The retrieved table had SHA-256 fc4222387a3a348f28f535ceb61155ac4924812ce980af51b7a36c9db09a2165. The original frozen signature file was reconstructed from the 821 up and 729 down genes in S61, with the other labels supplied by the bulk panel. S61 is copied to results/development_classes.tsv. The replay uses only TRADITIOM for the model score. This reconstruction does not claim byte identity for the original mapping table, signature file or regenerated platform-specific exports.

The independent replay verifies the original sorted feature hashes and checks the arm counts, marker counts, training slopes and calibration endpoints in fixed.py against frozen_atlases.json. The three feature sets contain 19,816, 17,821 and 13,808 genes. A changed feature set or calibration stops the replay. The archived 03_external.py is retained for provenance. replay_scores.py records the numeric scores, uses an explicit Boolean donor filter for compatibility with newer NumExpr, and checks the numerical lock after reconstructing the inputs. The rerun reconciled S55–S58, including all original numerical columns, and all binary calls. The direct absolute-shift intervals were added after this comparison. See replay.log, fit.log and final_decision.log.

### Mapping snapshot

For expression replay, prepare_replay.py requires the HGNC snapshot with SHA-256 fc4222387a3a348f28f535ceb61155ac4924812ce980af51b7a36c9db09a2165. A changing download may differ. Request the matching snapshot from the authors if needed. An unmatched download stops the replay. Verification of deposited values and figure rendering use the included mapped data and do not require this download.
