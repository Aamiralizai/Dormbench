"""Donor-matched RNA mixtures with a separate calibration cohort."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

SHARES = np.array([0., .2, .5, .8])
COMPARTMENTS = ("Tumor", "CAF", "Endo", "Immune")


def profiles(counts):
    """Normalize each donor-compartment sum before averaging the three backgrounds."""
    if counts.empty or counts.index.has_duplicates or counts.columns.has_duplicates:
        raise ValueError("Expected unique donor-compartment rows and gene columns")
    if counts.index.to_frame(index=False).isna().any().any():
        raise ValueError("Missing donor or compartment")
    donors = counts.index.get_level_values(0).unique()
    index = pd.MultiIndex.from_product([donors, COMPARTMENTS])
    if len(index) != len(counts) or not index.isin(counts.index).all():
        raise ValueError("Each donor must have one Tumor, CAF, Endo and Immune profile")
    x = counts.reindex(index).to_numpy(dtype=float).reshape(len(donors), 4, -1)
    totals = x.sum(axis=2, keepdims=True)
    if not np.isfinite(x).all() or (x < 0).any() or (totals <= 0).any():
        raise ValueError("Counts must be nonnegative and finite with positive library totals")
    x /= totals
    return donors, x[:, 0], x[:, 1:].mean(axis=1)


def benchmark(calibration, evaluation, panel):
    """Score mixtures and calibrate a through-origin correction on disjoint donors."""
    genes = calibration.columns.intersection(evaluation.columns).sort_values()
    if not len(genes):
        raise ValueError("No common genes")
    if panel.gene.isna().any() or set(panel.arm) != {"up", "down", "marker"}:
        raise ValueError("The panel requires up, down and marker genes")
    sets = {key: set(group.gene) for key, group in panel.groupby("arm")}
    if sets["up"] & sets["down"]:
        raise ValueError("The two signature arms overlap")
    weights = np.zeros(len(genes))
    coverage = {}
    for arm, sign in (("up", 1), ("down", -1)):
        present = genes.isin(sets[arm])
        coverage[arm] = int(present.sum())
        if present.sum() < max(20, .6 * len(sets[arm])):
            raise ValueError(f"Insufficient coverage of the {arm} arm")
        weights[present] = sign / present.sum()
    marker = genes.isin(sets["marker"] - sets["up"] - sets["down"])
    if not marker.any():
        raise ValueError("No disjoint markers in the shared feature space")
    train, start, bg = profiles(calibration.loc[:, genes])
    donors, tumor, other = profiles(evaluation.loc[:, genes])
    if len(train.intersection(donors)):
        raise ValueError("Calibration and evaluation donors overlap")

    def score(data):
        return rankdata(data, axis=1, method="average") @ weights / len(genes)

    lo = start[:, marker].sum(1).mean()
    hi = bg[:, marker].sum(1).mean()
    if hi <= lo:
        raise ValueError("Markers must be enriched in the calibration background")
    baseline = score(start)
    shifts = [(score((1-b)*start + b*bg) - baseline).mean() for b in SHARES]
    beta = float(SHARES @ shifts / (SHARES @ SHARES))

    def estimate(data):
        return np.clip((data[:, marker].sum(1) - lo) / (hi - lo), 0, 1)

    reference, pure_est = score(tumor), estimate(tumor)
    rows = []
    for share in SHARES:
        mix = (1 - share) * tumor + share * other
        delta = score(mix) - reference
        est = estimate(mix)
        rows.append(pd.DataFrame(dict(donor=donors, share=share, raw=delta,
                                      adjusted=delta - (est-pure_est)*beta,
                                      known=delta-share*beta, est=est, pure_est=pure_est)))
    metadata = dict(coverage, genes=len(genes), markers=int(marker.sum()), calibration=len(train),
                    evaluation=len(donors), beta=beta, lo=float(lo), hi=float(hi))
    return pd.concat(rows, ignore_index=True), metadata


def run(calibration, evaluation, panel, out):
    def load(path):
        data = pd.read_table(path, dtype={"donor": str})
        return data.set_index(["donor", "compartment"])
    result, fit = benchmark(load(calibration), load(evaluation), pd.read_table(panel))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / "mixtures.tsv", sep="\t", index=False)
    (out / "calibration.json").write_text(json.dumps(fit, indent=2) + "\n", encoding="utf-8")
