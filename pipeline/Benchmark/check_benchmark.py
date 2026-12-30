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
    for n in range(93, 99):
        (f,) = Path(tmp).glob("S%d_*" % n)
        pd.testing.assert_frame_equal(
            t(n), pd.read_table(f), check_dtype=False, atol=1e-9, rtol=1e-9
        )
        print("PASS", f.name)
g = t(94)
assert g[g.score.isin(["NR2F1", "Quiescence"])][["passes", "full", "zero"]].isna().all().all()
assert not len(g[(g.score == "NR2F1") & (g.model == "Matrix")])
a = t(84)
for r in t(95).itertuples():
    b = a[(a.recipe == r.recipe) & (a.share == r.share) & (a.method == r.method)]
    assert len(b) == r.total and r.passed == sum((b.zero <= r.ceiling) & (b.full >= r.floor))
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
