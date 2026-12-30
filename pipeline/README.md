# DormBench study pipeline

This directory contains the analysis and plotting scripts for the breast cancer dormancy benchmark. It includes synthetic expression profiles for a self-contained example. The supplementary workbook supplies the processed study inputs.

## Check the installation

From this directory, use Python 3.13 to run the synthetic mixture example. It needs only the standard library.

```bash
python Example/example.py --check
```

## Verify the study tables

Use Python 3.13. Place the original supplementary workbook next to the pipeline directory. From the repository root run

~~~bash
python -m pip install -r pipeline/requirements.txt
python pipeline/run.py DormBench_BIB_Supplementary_Tables.xlsx reports
~~~

Once dependencies are installed, verification runs offline. No additional download of study inputs is required. Use the workbook exactly as supplied. Saving it in Excel may round numeric values. Choose a new output directory for each run. Keep inputs and reports out of Git.

The Contents sheet links all 136 table sheets from S1 through S104, including lettered parts. S43 to S46 reproduce the appendix displays. The Inputs index links 139 visible supporting sheets. The runner validates cell values in these sheets and S47 through S104 against 197 fixed SHA-256 digests before running local scripts. The study register is D114 and the digital table index is under Tables/Index.tsv after export. The input checks protect data fidelity. They do not establish the validity of a statistical model.

The runner uses a temporary directory. Success produces 20 logs, eight result tables and verification.json with the workbook digest and the checks that passed. A failed check stops the run and identifies its log. The checks cover selected estimates from processed data, table consistency and the synthetic example. They do not independently refit every model from the original expression or clinical records.

To keep the processed inputs and scripts for the commands below, add the optional export flag on a fresh run.

~~~bash
python pipeline/run.py DormBench_BIB_Supplementary_Tables.xlsx reports_export --keep-inputs DormBench_Analysis
~~~

Treat the exported directory as study data. Use only as permitted by the source repositories. Paths in the analysis guides are relative to that directory unless specified. The main commands run on Windows, Linux or macOS with the required dependencies.

| Question | Where to look |
|---|---|
| Which comparisons contribute to the correlation? | Code/check_families.py joins S77 to S47, checks that no single-sample pair entered the selected set, reconstructs S48 and checks the Spearman correlation across ten family means. |
| Do gene identifiers, influence estimates and donor subtype tests agree? | Harmonized covers S4–S5, S13–S15 and S26b. |
| Do treatment comparisons, classifiers and clinical estimates agree? | Matched, Edinburgh, Bulk, Cohorts, Survival and Upper_tail check the corresponding workbook sections. |
| How were mixture calls and paired results verified? | Cutoffs reconstructs the decisions. Code checks processed observations, paired differences, sensitivity estimates and digital tables. |
| How sensitive are scores to RNA fractions and the choice of contrast? | [Thresholds](Thresholds/README.md) verifies S84–S90 and the exploratory analyses in S91 and S92. |
| How are the matrix reference lists evaluated? | [Transfer](Transfer/README.md) checks S75 and S82 from reconstructed lists and documents the annotation limits. |

## Reproduce analyses and artwork

Use the working copy created with --keep-inputs. For [Table S2](S2/README.md) the workbook supplies the aggregate checks and plotted values. For expression replay, consult [Cutoffs](Cutoffs/README.md) and obtain the external files and matching annotation snapshot first. Source matrices, private run logs and original illustration assets are outside this distribution. Some scripts for upstream processing require additional source-specific inputs. Study identifiers and input registries are in the workbook.

From DormBench_Analysis run the following to draw the six main figures. Install the plotting dependencies in Harmonized/requirements.txt and make Inkscape and Arial available for the SVG artwork.

```bash
python Figures/Workflow/workflow.py artwork
python Figures/Mixtures/source/charts.py
python Figures/Mixtures/source/assemble.py
python Figures/Mixtures/figure2.py artwork
python Figures/Replot/replot.py ../DormBench_BIB_Supplementary_Tables.xlsx artwork
python Figures/Replot/figure6.py ../DormBench_BIB_Supplementary_Tables.xlsx artwork
python Figures/Replot/figure4.py ../DormBench_BIB_Supplementary_Tables.xlsx artwork
```

Use the assembled output for Figure 3 and the standalone figure2.py output for Figure 2. The figure6.py and figure4.py commands provide the final layouts for those figures. For a 600 dpi copy of Figure 6, export the resulting SVG at 7.12 inches wide (4,272 pixels).

To rebuild all appendix figures from DormBench_Analysis, use the same plotting environment.

```bash
python Upper_tail/plot.py artwork
python Matched/plot.py ../DormBench_BIB_Supplementary_Tables.xlsx artwork
python Spatial/plot.py ../DormBench_BIB_Supplementary_Tables.xlsx artwork
python Survival/appendix_figures.py artwork
```

See [the Visium methods](Spatial/README.md) for the six-section rerun and how Figures S4–S5 are verified. The plotting commands use UTF-8 for SVG files. On Windows, Python also accepts the -X utf8 option for console output.

The numerical checks do not require a graphics installation. Access to original datasets is governed by each source repository.

The Matched plotter writes S2, S3, S6 and S8 as PDF, editable SVG, 600 dpi PNG and a small preview. S3E uses nonmissing MCF7 H4K20me3 measurements, pools dormant days 30 and 60 and checks the ratios against S20. S6C and S6D plot each specificity cap separately. The graphical abstract script reads S56, S58 and S59 and four separately required illustrative PNGs under Figures/Illustrations. Those design assets are external to the workbook and pipeline. The illustrations are AI-generated schematics, not study observations.


## Transfer of score cutoffs and interpretation

See [Benchmark](Benchmark/README.md) for the post hoc comparison of five scores and two short gene lists, the joint performance criteria, paired uncertainty and calibration, library and study sensitivity in S93–S104. With the study inputs in place run the following from the analysis directory. Figures S11 and S12 use Matplotlib 3.10.6.

```
python Benchmark/check_benchmark.py
python Benchmark/figures.py artwork
```

S99 compares mixtures. S100 reports donor intervals and omissions. S101 counts mapped gene overlap. S102 compares score-specific and common calibration markers. S103 omits each fraction pair in turn. S104 pairs changes in displacement and ordering. See Benchmark/README.md for inputs and commands. The base requirements include Matplotlib for rendering S11 and S12. The offline checks use the workbook. Full expression replay requires external source files and a matching HGNC snapshot.
