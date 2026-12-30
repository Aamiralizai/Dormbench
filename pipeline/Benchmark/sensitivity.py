"""Generate S99 to S102 from the deposited benchmark inputs and S94."""

from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
import sys
from fractions import Fraction

P = Path(__file__).resolve().parent


def read(name):
    return pd.read_table(P / (name + ".tsv.gz"), float_precision="round_trip")


def save(rows, name):
    df = pd.DataFrame(rows)
    df.to_csv(dest / (name + ".tsv"), sep="\t", float_format="%.15g", index=False)
    print(name, len(df))


def passes(counts, total, ceiling=5, floor=80):
    """Apply inclusive percentage bounds to unweighted integer decisions."""
    counts = np.asarray(counts)
    if not np.issubdtype(counts.dtype, np.integer) or counts.shape[-1] != 2:
        raise ValueError("Expected two integer counts per comparison")
    if total <= 0 or np.any(counts < 0) or np.any(counts > total):
        raise ValueError("Invalid number of decisions")
    return (100 * counts[..., 0] <= ceiling * total) & (
        100 * counts[..., 1] >= floor * total
    )


def omissions(counts):
    """Subtract counts before division. Each background supplies nine splits."""
    return passes(counts.sum(axis=0) - counts, 9 * (len(counts) - 1))


def weighted(counts, source):
    """Equal study weights, equal donor weights within each study."""
    groups = [counts[source == s] for s in np.unique(source)]
    z, f = [
        sum(Fraction(int(v[:, j].sum()), 9 * len(v)) for v in groups) / len(groups)
        for j in range(2)
    ]
    return dict(
        studies=len(groups),
        study_zero=float(z),
        study_full=float(f),
        study_passes=int(z <= Fraction(1, 20) and f >= Fraction(4, 5)),
    )


def count_calls(raw, y):
    # Nine overlapping holdout pairs. Keep each background intact.
    calls = []
    for i, j in product(range(3), range(3, 6)):
        threshold = (
            np.delete(raw[:3], i).mean() + np.delete(raw[3:], j - 3).mean()
        ) / 2
        calls.append(y[:, [i, j]] >= threshold)
    return np.sum(calls, axis=0, dtype=np.int64)


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.mkdir(exist_ok=True, parents=True)
    t = pd.read_table(next((P.parent / "Tables").glob("S94_*")))
    valid = t.dropna(subset=["passes"])
    assert len(valid) == 360
    s = valid.pivot_table(
        index=["share", "recipe", "method"],
        columns="score",
        values="passes",
        aggfunc="sum",
    ).astype(int)
    s["total"] = s.sum(axis=1)
    s["comparisons"] = 20
    save(s.reset_index(), "S99_composition")
    d = read("components")
    p = read("parameters").set_index(["model", "score"])
    c = read("coverage")
    m = read("common").set_index(["model", "atlas", "donor"], verify_integrity=True)
    d = d[(d.recipe == "Equal") & (d.share == 0.5) & d.score.isin(valid.score.unique())]
    rng = np.random.default_rng(202701)
    intervals = []
    panels = []
    overlap = []
    for (model, atlas, score), g in d.groupby(["model", "atlas", "score"]):
        g = g.sort_values("donor")
        n = len(g)
        assert n == g.donor.nunique() == (75 if atlas == "Global" else 16)
        params = p.loc[model, score]
        pure = params.values[-6:]
        raw = g.filter(regex="^raw[1-6]$").to_numpy()
        own = g.filter(regex="^est[1-6]$").to_numpy()
        shared = m.loc[[(model, atlas, k) for k in g.donor]]
        assert shared.markers.nunique() == 1
        common = shared.filter(regex="^est[1-6]$").to_numpy()
        before = np.median(abs(raw - pure), axis=1)
        keys = dict(model=model, atlas=atlas, score=score)
        for panel, frac, num in [
            ("own", own, params.markers),
            ("common", common, shared.markers.iloc[0]),
        ]:
            y = raw - params.beta * frac
            counts = count_calls(pure, y)
            totals = counts.sum(axis=0)
            r = counts / 9
            zero, full = totals / (9 * n)
            status = int(passes(totals, 9 * n))
            after = np.median(abs(y - pure), axis=1)
            diff = np.median(before) - np.median(after)
            row = dict(
                **keys, zero=zero, full=full, passes=status, shift_reduction=diff
            )
            panels.append(
                dict(
                    **row,
                    panel=panel,
                    markers=int(num),
                    **weighted(counts, g.source.to_numpy())
                )
            )
            if panel == "common":
                continue
            draw = rng.integers(0, n, size=(10000, n))
            boot = np.median(before[draw], axis=1) - np.median(after[draw], axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            (zl, fl), (zh, fh) = np.percentile(
                r[draw].mean(axis=1), [2.5, 97.5], axis=0
            )
            drop = omissions(counts)
            intervals.append(
                dict(
                    **row,
                    n=n,
                    comparator_calls=totals[0],
                    target_calls=totals[1],
                    decisions_per_group=n * 9,
                    zero_lo=zl,
                    zero_hi=zh,
                    full_lo=fl,
                    full_hi=fh,
                    shift_lo=lo,
                    shift_hi=hi,
                    loo_passes=sum(drop),
                    loo_changed=sum(drop != status)
                )
            )
    for model in ["MCF7", "Matrix"]:
        u = c[(c.model == model) & (c.mapped == 1)]
        a, b = [
            u[u.score == q].set_index("gene", verify_integrity=True).arm
            for q in ["TRADITIOM", "Latency"]
        ]
        both = a.index.intersection(b.index)
        overlap.append(
            dict(
                model=model,
                TRADITIOM=len(a),
                Latency=len(b),
                shared=len(both),
                same_arm=sum(a[both] == b[both]),
                fraction_TRADITIOM=len(both) / len(a),
                fraction_Latency=len(both) / len(b),
            )
        )
    save(intervals, "S100_donor_uncertainty")
    save(overlap, "S101_gene_overlap")
    save(panels, "S102_marker_panels")
