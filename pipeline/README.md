# DormBench study pipeline

This directory contains the analysis and plotting scripts for the breast cancer dormancy benchmark. It includes synthetic expression profiles for a self-contained example. The supplementary workbook and the analysis archive supply the study inputs separately.

## Check the installation

From this directory, use Python 3.13 to run the synthetic mixture example. It needs only the standard library.

```bash
python Example/example.py --check
```

## Verify the study tables

For the split supplement, extract all numbered analysis ZIPs into the same directory and follow the instructions in DormBench_Instructions.zip to restore the combined workbook. For the combined supplement, extract DormBench_Analysis.zip into a working directory beside DormBench_BIB_Supplementary_Tables.xlsx. Use the directory containing SHA256SUMS as the first argument. In the example below that directory is Supplement/DormBench_Analysis, under the submission folder. Run these commands from the folder containing both pipeline and Supplement.

```bash
python -m pip install -r pipeline/requirements.txt
python pipeline/run.py Supplement/DormBench_Analysis Supplement/DormBench_BIB_Supplementary_Tables.xlsx reports
```

Choose a fresh output path each time. The runner checks the staged data against the analysis manifest, copies data and local pipeline scripts into a temporary directory, then runs 20 checks offline. It stops at the first failed check and identifies the log. A successful run leaves one log per check, eight TSV files and verification.json with the passed checks and input hashes. Keep study inputs and reports outside the public repository. The runner expects the supplement containing digital tables S47–S104.

| Question | Where to look |
|---|---|
| Which comparisons contribute to the correlation? | Code/check_families.py joins S77 to S47, checks that no single-sample pair entered the selected set, reconstructs S48 and checks the Spearman correlation across ten family means. |
| Do gene identifiers, influence estimates and donor subtype tests agree? | Harmonized covers S4–S5, S13–S15 and S26b. |
| Do treatment comparisons, classifiers and clinical estimates agree? | Matched, Edinburgh, Bulk, Cohorts, Survival and Upper_tail check the corresponding workbook sections. |
| How were mixture calls and paired results verified? | Cutoffs reconstructs the decisions. Code checks processed observations, paired differences, sensitivity estimates and digital tables. |
| How sensitive are scores to RNA fractions and the choice of contrast? | [Thresholds](Thresholds/README.md) verifies S84–S90 and the exploratory analyses in S91 and S92. |
| How are the matrix reference lists evaluated? | [Transfer](Transfer/README.md) checks S75 and S82 from reconstructed lists and documents the annotation limits. |

## Reproduce analyses and artwork

The offline checks start from processed observations. Full refits require study-specific inputs and software. The extracted analysis archive contains the matching script layout, input definitions, table-to-script index and instructions for each analysis. Use a separate working copy for commands that create output. The full cutoff replay additionally uses the model source directory in the archive.

The [Table S2 instructions](S2/README.md) describe the populations in Figure 4 and the aggregate checks that can be run separately. All paths to study data, logs and source registries in the analysis notes refer to the extracted supplement.

From the extracted DormBench_Analysis directory, use these commands for the main figures and graphical abstract. Install the plotting dependencies in Harmonized/requirements.txt and make Inkscape and Arial available for the SVG artwork.

```bash
python Figures/Workflow/workflow.py artwork
python Figures/Mixtures/source/charts.py
python Figures/Mixtures/source/assemble.py
python Figures/Mixtures/figure2.py artwork
python Figures/Replot/replot.py ../DormBench_BIB_Supplementary_Tables.xlsx artwork
python Figures/Replot/figure6.py ../DormBench_BIB_Supplementary_Tables.xlsx artwork
python Figures/Replot/figure4.py ../DormBench_BIB_Supplementary_Tables.xlsx artwork
python Figures/graphical_abstract.py artwork
```

Use the assembled output for Figure 3 and the standalone figure2.py output for Figure 2. The figure6.py and figure4.py commands provide the final layouts for those figures. For a 600 dpi copy of Figure 6, export the resulting SVG at 7.12 inches wide (4,272 pixels).

To rebuild all appendix figures from the extracted analysis directory, use the same plotting environment.

```bash
python Upper_tail/plot.py artwork
python Matched/plot.py ../DormBench_BIB_Supplementary_Tables.xlsx artwork
python Spatial/plot.py ../DormBench_BIB_Supplementary_Tables.xlsx artwork
python Survival/appendix_figures.py artwork
```

See [the Visium methods](Spatial/README.md) for the six-section rerun and how Figures S4–S5 are verified. The plotting commands use UTF-8 for SVG files. On Windows, Python also accepts the -X utf8 option for console output.

The numerical checks do not require a graphics installation. Access to original datasets is governed by each source repository.

The Matched plotter writes S2, S3, S6 and S8 as PDF, editable SVG, 600 dpi PNG and a small preview. S3E uses nonmissing MCF7 H4K20me3 measurements, pools dormant days 30 and 60 and checks the ratios against S20. S6C and S6D plot each specificity cap separately. The graphical abstract script reads S56, S58 and S59 and the four illustrative PNGs in the supplement under Figures/Illustrations. Run it from the extracted analysis folder with Inkscape and Arial installed. The illustrations are AI-generated schematics, not study observations.


## Transfer of score cutoffs and interpretation

See [Benchmark](Benchmark/README.md) for the post hoc comparison of five scores and two short gene lists, the joint performance criteria, paired uncertainty and calibration, library and study sensitivity in S93–S104. With the study inputs in place run the following from the analysis directory. Figures S11 and S12 use Matplotlib 3.10.6.

```
python Benchmark/check_benchmark.py
python Benchmark/figures.py artwork
```

S99 compares mixtures. S100 reports donor intervals and omissions. S101 counts mapped gene overlap. S102 compares score-specific and common calibration markers. S103 omits each fraction pair in turn. S104 pairs changes in displacement and ordering. See Benchmark/README.md for inputs and commands. The base requirements include Matplotlib for rendering S11 and S12. The offline checks use deposited data. Full expression replay requires external source files and a matching HGNC snapshot.
