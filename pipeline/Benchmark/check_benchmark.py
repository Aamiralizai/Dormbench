"""Compare all digital sensitivity outputs, with independent primary checks."""

from pathlib import Path
import numpy as np
import pandas as pd
import sys, subprocess, tempfile

P = Path(__file__).resolve().parent
T = P.parent / "Tables"


def t(n):
    return pd.read_table(next(T.glob("S%d_*" % n)))


with tempfile.TemporaryDirectory() as tmp:
    subprocess.run([sys.executable, "-B", str(P / "benchmark.py"), tmp], check=True)
    subprocess.run([sys.executable, "-B", str(P / "sensitivity.py"), tmp], check=True)
    for n in range(93, 103):
        (f,) = Path(tmp).glob("S%d_*" % n)
        pd.testing.assert_frame_equal(
            t(n), pd.read_table(f), check_dtype=False, atol=1e-9, rtol=1e-9
        )
        print("PASS", f.name)
g = t(94)
assert (
    g[g.score.isin(["NR2F1", "Quiescence"])][["passes", "full", "zero"]]
    .isna()
    .all()
    .all()
)
assert not len(g[(g.score == "NR2F1") & (g.model == "Matrix")])
a = t(84)
for r in t(95).itertuples():
    b = a[(a.recipe == r.recipe) & (a.share == r.share) & (a.method == r.method)]
    assert len(b) == r.total and r.passed == sum(
        (b.zero <= r.ceiling) & (b.full >= r.floor)
    )
j = t(97)
for x in j[(j.omitted_Wu == "none") & (j.splits == 9)].itertuples():
    ref = a[
        (a.recipe == "Equal")
        & (a.share == 0.5)
        & (a.model == x.model)
        & (a.atlas == x.atlas)
        & (a.method == x.method)
    ].iloc[0]
    np.testing.assert_allclose([ref.zero, ref.full], [x.zero, x.full], atol=1e-9)
for x in t(98).query("weighting=='study_mean'").itertuples():
    assert x.studies == 7
    if x.model == "Matrix" and x.method == "adjusted":
        np.testing.assert_allclose([x.zero, x.full], [0.09127, 0.7321], atol=0.00006)
print(
    "PASS independent S84 grid totals, original split rates, proxy exclusions and study-weighted example."
)

keys = ["model", "atlas", "score"]
base = (
    t(94)
    .query("method=='adjusted' and recipe=='Equal' and share==0.5")
    .dropna(subset=["passes"])
    .set_index(keys)
    .sort_index()
)
for df in [t(100), t(102).query("panel=='own'")]:
    v = df.set_index(keys).sort_index()
    assert v.index.equals(base.index)
    np.testing.assert_allclose(
        v[["zero", "full", "passes"]], base[["zero", "full", "passes"]], atol=1e-10
    )
a = t(100)
assert (a.n * 9 == a.decisions_per_group).all()
assert (a.loo_changed > 0).sum() == 4 and not a.query("passes==1").loo_changed.any()
assert (a.shift_reduction > 0).sum() == 19
assert (t(101).shared == t(101).same_arm).all()
v = t(102).pivot(index=keys, columns="panel", values="passes")
assert (v.own == v.common).all() and v.common.sum() == 4
assert list(t(99).query("method=='adjusted'").total) == [17, 16, 4, 5, 0, 0]
print(
    "PASS donor counts, split rates, overlap, marker sensitivity and mixture comparisons"
)

# Recompute inclusive decisions independently of the table-generating implementation.
from sensitivity import passes, omissions
from fractions import Fraction

for value, expected in [(107, False), (108, True), (109, True)]:
    assert bool(passes([0, value], 135)) == expected
for value, expected in [(8, True), (9, True), (10, False)]:
    assert bool(passes([value, 144], 180)) == expected
assert not passes([9, 143], 180)
d = pd.read_table(P / "components.tsv.gz", float_precision="round_trip")
params = pd.read_table(P / "parameters.tsv.gz", float_precision="round_trip").set_index(
    ["model", "score"]
)
for row in t(100).itertuples():
    g = d[
        (d.model == row.model)
        & (d.atlas == row.atlas)
        & (d.score == row.score)
        & (d.share == 0.5)
        & (d.recipe == "Equal")
    ]
    q = params.loc[row.model, row.score]
    pure = q.iloc[-6:].to_numpy()
    y = g.iloc[:, 7:13].to_numpy() - q.beta * g.iloc[:, 13:].to_numpy()
    counts = np.zeros((row.n, 2), dtype=np.int64)
    for i in range(3):
        for j in range(3, 6):
            counts += y[:, [i, j]] >= np.delete(pure, [i, j]).mean()
    expected = []
    for i in range(row.n):
        keep = np.delete(counts, i, axis=0)
        z, f = keep.sum(axis=0)
        expected.append(
            Fraction(int(z), 9 * len(keep)) <= Fraction(1, 20)
            and Fraction(int(f), 9 * len(keep)) >= Fraction(4, 5)
        )
    np.testing.assert_array_equal(omissions(counts), expected)
    np.testing.assert_array_equal(omissions(counts[::-1]), expected[::-1])
    assert sum(expected) == row.loo_passes
    assert sum(ok != row.passes for ok in expected) == row.loo_changed
    if (row.model, row.atlas, row.score) == ("MCF7", "HTAPP", "Latency"):
        assert row.loo_passes == row.loo_changed == 6 and row.target_calls == 115
        assert sum((counts[:, 1].sum() - counts[:, 1]) == 108) == 3
s96 = t(96)
np.testing.assert_allclose(
    (s96.matched_change + 2 * s96.different_change) / 3, s96.change, atol=1e-10
)
for row in s96.itertuples():
    a = t(91)
    l = a[
        (a.model == row.model) & (a.atlas == row.atlas) & (a.recipe == row.recipe)
    ].set_index("method")
    u = l.select_dtypes(include="number")
    delta = u.loc[row.method] - u.loc["raw"]
    np.testing.assert_allclose(
        row.matched_change, delta.matched_fraction_mean, atol=1e-9
    )
    np.testing.assert_allclose(
        row.different_change,
        np.mean(
            [
                delta[f"target{i}_comparator{j}"]
                for i in [20, 50, 80]
                for j in [20, 50, 80]
                if i != j
            ]
        ),
        atol=1e-9,
    )
pan = t(102)
assert (pan.passes != pan.study_passes).sum() == 1
assert (
    len(
        pan.query(
            "panel=='common' and model=='MCF7' and atlas=='Global' and score=='InvE2F' and study_passes==0 and passes==1"
        )
    )
    == 1
)
print(
    "PASS inclusive count boundaries, all donor omissions and order invariance, fraction pairs and study weighting"
)
