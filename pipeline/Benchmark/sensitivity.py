"""Generate S99 to S102 from the deposited benchmark inputs and S94."""

from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
import sys

P = Path(__file__).resolve().parent
dest = Path(sys.argv[1])
dest.mkdir(exist_ok=True, parents=True)


def read(name):
    return pd.read_table(P / (name + ".tsv.gz"), float_precision="round_trip")


def save(rows, name):
    df = pd.DataFrame(rows)
    df.to_csv(dest / (name + ".tsv"), sep="\t", float_format="%.15g", index=False)
    print(name, len(df))


def passes(r):
    return (r[..., 0] <= 0.05) & (r[..., 1] >= 0.8)


def rates(raw, y):
    # Nine overlapping holdout pairs. Keep each background intact.
    calls = []
    for i, j in product(range(3), range(3, 6)):
        threshold = (
            np.delete(raw[:3], i).mean() + np.delete(raw[3:], j - 3).mean()
        ) / 2
        calls.append(y[:, [i, j]] >= threshold)
    return np.mean(calls, axis=0)


t = pd.read_table(next((P.parent / "Tables").glob("S94_*")))
valid = t.dropna(subset=["passes"])
assert len(valid) == 360
s = valid.pivot_table(
    index=["share", "recipe", "method"], columns="score", values="passes", aggfunc="sum"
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
        r = rates(pure, y)
        zero, full = r.mean(axis=0)
        status = int(passes(r.mean(axis=0)))
        after = np.median(abs(y - pure), axis=1)
        diff = np.median(before) - np.median(after)
        row = dict(**keys, zero=zero, full=full, passes=status, shift_reduction=diff)
        panels.append(dict(**row, panel=panel, markers=int(num)))
        if panel == "common":
            continue
        draw = rng.integers(0, n, size=(10000, n))
        boot = np.median(before[draw], axis=1) - np.median(after[draw], axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        (zl, fl), (zh, fh) = np.percentile(r[draw].mean(axis=1), [2.5, 97.5], axis=0)
        drop = passes((r.sum(axis=0) - r) / (n - 1))
        intervals.append(
            dict(
                **row,
                n=n,
                comparator_calls=round(zero * n * 9),
                target_calls=round(full * n * 9),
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
