"""Provenance of cell filters and retained comparison groups."""
from hashlib import sha256

import numpy as np


def noncycling(scores, annotated, obs_names=None):
    """Exclude annotated cycling cells and cells above the AUCell G2M quartile."""
    if len(scores) != len(annotated):
        raise ValueError("Score and atlas row counts differ. Rerun wp2b on this atlas.")
    if obs_names is not None:
        if "cell_id" not in scores or not np.array_equal(
                scores.cell_id.astype(str).to_numpy(), np.asarray(obs_names, dtype=str)):
            raise ValueError("Verify cell order by rerunning wp2b on this atlas.")
    column = next((c for c in scores if c.startswith("AUCell|") and "G2M" in c), None)
    if column is None:
        raise ValueError("The G2M filter requires AUCell G2M scores from wp2b.")
    values = scores[column].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite G2M values cannot define a filter.")
    threshold = float(np.quantile(values, .75))
    return ~(np.asarray(annotated, bool) | (values > threshold)), column, threshold


def comparison_record(names, pos, neg, comparator, column=None, threshold=None):
    """Record a stable digest of the actual cancer and stromal cell IDs used."""
    if not pos.any() or not neg.any():
        raise ValueError("Both cancer and stromal groups must contain retained cells")
    ids = np.asarray(names, dtype=str)
    if len(set(ids)) != len(ids):
        raise ValueError("Cell identifiers must be unique")
    checksum = sha256()
    for group, mask in (("cancer", pos), (comparator, neg)):
        for cell in sorted(ids[mask]):
            checksum.update(f"{group}\t{cell}\n".encode("utf-8"))
    return dict(stromal_group=comparator, n_stromal=int(neg.sum()), n_cancer=int(pos.sum()),
                comparator_rule="largest_retained", statistic="mean_log_expression",
                cell_filter="annotation_plus_g2m" if column else "annotation",
                g2m_column=column, g2m_q75=threshold, cells_sha256=checksum.hexdigest())
