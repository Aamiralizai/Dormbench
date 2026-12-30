# DormBench

DormBench evaluates whether a breast cancer dormancy signature responds to
tissue composition, proliferation or a change in the reference used to derive
the score. A high transcriptional score alone cannot establish that malignant
cells survive arrest and can resume growth.

## Study pipeline

Start with the [study pipeline](pipeline/README.md) for the manuscript analyses, figures and 20 offline checks. The pipeline includes a synthetic example. Use the supplementary workbook for the study results. The package commands below provide additional tools for scoring, donor mixtures and selected table checks.

```bash
python pipeline/Example/example.py --check
```

## Using the Python package

- **Verify the study.** Recompute key results from the supplementary workbook and digital tables.
- **Test a signature.** Mix RNA from matched compartments at a fixed malignant profile.
- **Analyze source cohorts.** Run the individual work packages listed below.

## Install

```bash
conda create -n dormbench python=3.11 -y
conda activate dormbench
git clone https://github.com/Aamiralizai/Dormbench.git
cd Dormbench
pip install -e ".[scoring,dev]"
```

`[scoring]` adds `decoupler` for the AUCell and ssGSEA scoring steps; `[dev]`
adds pytest. An editable install means changes to `src/` take effect without
reinstalling.

Python 3.10+ is supported; 3.11 is what CI runs.

## Verify the supplementary analyses

Place DormBench_BIB_Supplementary_Tables.xlsx next to the pipeline folder. Use the original workbook without resaving. Run the 20 offline checks from the repository root with Python 3.13.

~~~bash
python -m pip install -r pipeline/requirements.txt
python pipeline/run.py DormBench_BIB_Supplementary_Tables.xlsx reports
~~~

For the optional package checks below, install the package as described above. Use the export option to keep the processed inputs locally. Choose new output directories.

~~~bash
python pipeline/run.py DormBench_BIB_Supplementary_Tables.xlsx reports_export --keep-inputs DormBench_Analysis
dormbench verify --workbook DormBench_BIB_Supplementary_Tables.xlsx --tables DormBench_Analysis/Tables --out results/verification
~~~

The additional command verifies the 58 entries in the S47 to S104 index and recomputes selected results. Its output includes TSV files and verification.json. See [the pipeline guide](pipeline/README.md) for the scope of each check and external data requirements. Do not commit the workbook or exported inputs.

| Inputs | Calculations |
|---|---|
| S1, S24, S25, S27 | Panel counts and G2M symbol overlap, paired residual contrasts and HC3 interaction models for 32 arms |
| S39–S42c, S79 | Paired donor summaries, directions and exact microdissection sign-flip tests |
| S38b, S40b, S56–S58, model_folds.tsv | Donor overlap, Bassez exclusion, median shifts and classification rates with donor bootstrap intervals |
| S59–S60 | Paired FELINE score changes, patient overlap, sign tests and multiplicity adjustment |
| S48, S61, S64–S67, S70 | Signed-arm arithmetic, candidate selection, mouse contrasts and comparison with human controls |

S24 divides a between-arm residual contrast by the unadjusted treated mean.
S27 compares fitted arms at the mean stromal change. Its separate treated-arm
ratio divides the fitted treated mean at that reference by the raw treated
mean. Its bootstrap interval applies only to that ratio. Preserve patient
and signature order to reproduce the seeded resampling.

These checks begin with processed observations. They do not reproduce every
step from raw reads. In particular, the archived paired observations for
S39–S42c support checks of the reported summaries. Their upstream generators
are outside this repository.

## Test a signature in donor-matched mixtures

```bash
dormbench mix --calibration calibration.tsv --evaluation evaluation.tsv --panel panel.tsv --out results/mixtures
```

Provide tab-separated count files with columns `donor`, `compartment`, then
one column per gene. Sum counts within one eligible specimen per donor and
compartment. Each donor needs exactly four rows labeled `Tumor`, `CAF`,
`Endo` and `Immune`. For the primary design require at least 30 cells in
each compartment before aggregating. Calibration and evaluation must use
disjoint donor identifiers. Use harmonized gene symbols across both files.

The panel file has columns `gene` and `arm`, where arm is `up`, `down`
or `marker`. Each score arm requires at least 20 mapped genes and 60% coverage.
Markers overlapping the score are excluded. The command normalizes each
compartment to unit RNA mass, gives equal weight to three nonmalignant
compartments and evaluates background shares of 0%, 20%, 50% and 80%.
The signed score subtracts the mean normalized rank of down genes from
that of up genes with average ranks for ties.

`mixtures.tsv` gives changes from the same donor's pure malignant profile.
`raw` is unadjusted, `adjusted` uses marker estimates, and `known` uses the
simulated fraction. `calibration.json` records the slope, marker endpoints,
feature counts and number of donors. The known fraction serves as a simulation
control. The classification checks in `verify` use separate model mixtures.

## Configure the source-cohort analyses

Data lives **outside** the repository. Copy the example and point it at your
copy of the public datasets:

```bash
cp config/config.example.yaml config/config.yaml
```

```yaml
paths:
  data_root: "/path/to/your/data"
  atlas_dir: "GSE176078"          # relative to data_root
  metabric_dir: "METABRIC"
  scanb_dir: "GSE96058"
  tcga_dir: "TCGA-BRCA"
```

`config/config.yaml` is gitignored. Nothing else should need editing: every step
resolves its inputs from `data_root` plus these subdirectories.

```bash
dormbench doctor            # verifies each path exists and reports what is missing
```

## Use

| Command | What it does |
|---|---|
| `dormbench list` | catalogue of registered steps |
| `dormbench doctor` | validate configuration and inputs |
| `dormbench <step>` | run one step |
| `dormbench all` | run every step in pipeline order |
| `dormbench report` | assemble the per-step summaries into one report |
| `dormbench compare` | alias for `verify` with the same inputs |

Each step accepts its own options. `dormbench <step> --help` documents them.

## Steps

The core analysis screens the signature panel and attributes individual
arms to compartments. Run `mix` and `verify` separately from `all`.
For POETIC use `dormbench wp6-poetic`.

### Comparing cell filters

Run `wp2b` first to write cell identifiers and scores. Run `wp2d` for the
arm-specific highest-scoring stromal group (S2). Run `wp2e` for matched
random sets (S3) and `wp2n` for Hallmark modules (S34). The latter two
use the largest retained stromal group. By default only S34 omits the
upper-quartile G2M exclusion. The CSV and JSON outputs record cell counts,
group identity, filter and a digest of the two sets of cell IDs.

For a matched-cell comparison run `dormbench wp2n --match-wp2e` after
`wp2e`. It checks the cell digest and writes `wp2n_matched_*` files,
preserving the default outputs. This records the actual comparator for
new runs. A group name cannot be recovered from an archived AUROC alone.

### Work packages

| Step | Analysis |
|---|---|
| `wp0` | histone-modification reference analysis |
| `wp1` | reference construction and panel QC |
| `wp2a`–`wp2i` | signature assembly, per-cell scoring, deconfounding, direction resolution, matched nulls, drivers, in-vitro and CCLE comparison |
| `wp2m` | cell-cycle filtering multiverse |
| `wp2n` | coherent Hallmark-module comparator |
| `wp2r` | rare malignant-cell upper-tail analysis |
| `wp3`, `wp3r`, `wp3u` | bulk association, independent-atlas replication, treatment response |
| `wp4`, `wp4s` | bulk prognosis and late-recurrence landmark against CTS5 |
| `wp5` | purity and composition controls |
| `wp6`, `wp6-poetic` | treatment-response analyses including the POETIC randomised control |
| `wp7`, `wp7n` | compartment-invariance analysis and its fully nested redesign |
| `wp8`, `wp8p` | donor-level primary inference and donor x compartment pseudobulk |
| `wp9`, `wp9b`, `wp10` | sensitivity, calibration and response modelling |
| `tcgaer`, `tcgamap` | TCGA ER status retrieval and gene mapping |

## Outputs

```
results/     machine-readable summaries (JSON) and tables (CSV)
figures/     figures (SVG)
logs/        timestamped per-step logs
```

All three are gitignored: they are products of a run, not part of the package.

## Verdicts

The analysis steps use the following labels to summarize their results.

| Verdict | Meaning |
|---|---|
| `REPLICATED` | reproduced in independent data |
| `ATTENUATED_*` | present but weakened by a specific control |
| `ADDS_NOTHING` | no incremental information over the baseline |
| `STATISTIC_DEPENDENT` | direction depends on the scoring statistic |
| `NOT_*` / `INDISTINGUISHABLE_*` | the expected signal was not found |
| `INSPECTED` / `BLOCKED` | stopped deliberately, with the reason logged |

Steps that cannot proceed log why and return a `BLOCKED` verdict rather than
guessing — for example `wp3r` refuses to auto-detect cell-type columns in an
unfamiliar atlas.

## Tests

```bash
python -m pytest -q
```

Tests use small synthetic `AnnData` objects where the answer is known by
construction, so they run without any of the real datasets.

CI (`.github/workflows/ci.yml`) runs on Linux and Windows: unit tests, a CLI
smoke test, and `scripts/check_repo_hygiene.py`, which fails the build on
absolute paths, tracked data files or credential-looking strings.

## Data

No data are redistributed. The resources used depend on the step.

| Resource | Access |
|---|---|
| Wu et al. single-cell atlas | GEO `GSE176078` |
| METABRIC | cBioPortal |
| SCAN-B | GEO `GSE96058` |
| TCGA-BRCA | NCI GDC, plus `ER_STATUS_BY_IHC` from the cBioPortal API |
| POETIC sampling control | GEO `GSE105777` |
| Visium spatial sections | Zenodo `4739739` |
| Replication atlas | CELLxGENE dataset `de5416ef-bbfa-41f3-99d4-01a3554173f5` |

## Citation

See `CITATION.cff`. Cite the accompanying manuscript and this repository.

## License

MIT — see `LICENSE`.
