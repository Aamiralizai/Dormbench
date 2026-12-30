# Matrix reference sensitivity in Tables S75 and S82

From the DormBench_Analysis folder created by run.py with --keep-inputs run the following with Python 3.13 and the root requirements.

```
python Transfer/check.py
```

This offline check uses reconstructed data. It verifies the measured arm sizes, MCF7 contrasts and leave-out ranges in Table S75 and intersections and Jaccard indices in S82. No individual patient data are required. The check reads ranked_lists.tsv and omissions.tsv. The first contains ranks within each arm, the mean fractional rank change from the reference to stiff matrix, and mean dormant minus activated fractional rank changes in MCF7. A blank MCF7 value denotes an unmeasured gene. The second stores the nine contrasts per list size and reference after omitting one culture from each derivation group. These ranges are sensitivity checks. They do not quantify population uncertainty.

For each reference, gene ranking followed the matrix comparison implemented in Transfer/rebuild.py. The two references are Matrigel and soft matrix in GSE182606. The target is stiff matrix. Genes in the proliferation, estrogen response and marker panels were removed before selection. The top 50, 100 and 200 changes in each direction were scored in GSE164428 using the difference between mean changes for measured up and down genes. The source code uses a stable sort for ties. The original analyses reused these studies for development.

## Rebuild from external inputs

The source matrices and annotation resources are external. Input names and SHA256 digests for the reconstruction appear in inputs.json. See Code/Phases/DormBench_Phase06/config/sources.tsv for the original input registry. The two count files and hallmark.gmt matched their original hashes. The recovered gene panel and HGNC snapshot differ in file digest from the historical signatures_v1_frozen.tsv and hgnc_complete_set.txt. The original ranked lists were unavailable. The files here are reconstructions that reproduce both submitted table summaries at reported precision. Exact identity to every original selected gene cannot be determined from those summaries.

If the five matching local files are available, place them in an input directory and run

```
python Transfer/rebuild.py PATH_TO_INPUTS ../transfer_rebuild
python Transfer/check.py ../transfer_rebuild
```

The script checks the reconstruction digests, uses the archived common.py and runs only the matrix transfer analysis. Expression processing uses the same library order as the original scoring script. The check uses the submitted S75 and S82 tables as comparisons. Reconstruction used Python 3.13.11, pandas 2.3.3, NumPy 2.5.1 and SciPy 1.18.0. Upstream gene library terms still apply.
