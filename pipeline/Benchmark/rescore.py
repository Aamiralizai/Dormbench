"""Export matched model scores from a completed Cutoffs/prepare_replay.py run.
Usage: python Benchmark/rescore.py REPLAY_DIRECTORY OUTPUT_DIRECTORY
"""

from pathlib import Path
import sys, json
import numpy as np
import pandas as pd

run = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
out.mkdir(exist_ok=True, parents=True)
sys.path.insert(0, str(run / "src"))
from fixed import (
    read,
    sets,
    arms,
    unit,
    anchors,
    check,
    train,
    profiles,
    wu,
    markers,
    B,
    bg,
    I,
    filehash,
)

types = ["Tumor", "CAF", "Endo", "Immune"]


def matrix(name):
    t = read(name + "_counts.tsv.gz", index_col=0)
    m = read(name + "_groups.tsv", index_col=0)
    assert (t.sum() == m.mapped_umi).all() and t.index.is_unique
    assert not m.source.str.contains("wu_natgen").any()
    return t, m


def select(m):
    a = (
        m.pivot(index="specimen", columns="group", values="cells")
        .reindex(columns=types)
        .fillna(0)
        .astype(int)
    )
    v = m.groupby("specimen")[["donor", "source", "site", "receptor"]].first().join(a)
    v["minimum"] = a.min(axis=1)
    v["total"] = a.sum(axis=1)
    v = v.reset_index().sort_values(
        ["minimum", "total", "specimen"], ascending=[False, False, True]
    )
    v["preferred"] = ~v.donor.duplicated()
    return v


from scipy.stats import rankdata

panels = {lab: matrix(lab) for lab in ("Global", "HTAPP")}
available = panels["Global"][0].index.intersection(panels["HTAPP"][0].index)
locks = json.loads((run / "config/frozen_atlases.json").read_text())["panels"]
# Fixed orientations. Short lists are reported separately, without classification.
sets["NR2F1"] = (arms["NR2F1_axis", "up"], set())
sets["Quiescence"] = tuple(arms["Quiescence_core", i] for i in ("up", "down"))
labels = [
    "TRADITIOM",
    "PreAdapted",
    "Latency",
    "InvG2M",
    "InvE2F",
    "NR2F1",
    "Quiescence",
]
stats = []
scores = []
membership = []
shared = []
for model in ("MCF7", "Matrix"):
    ix, predict = check(model, available, locks[model])
    pure = unit(anchors(model).loc[ix].values.T)
    wu_profiles = np.asarray([profiles(wu.loc[ix], d) for d in train])
    tum = wu_profiles[:, 0]
    bg_train = wu_profiles[:, 1:].mean(axis=1)
    weights_all = []
    marker_sets = []
    eligible_scores = []
    for name in labels:
        pos, neg = sets[name]
        w = np.zeros(len(ix))
        passed = True
        for arm, genes, sign in [("plus", pos, 1), ("minus", neg, -1)]:
            if not genes:
                continue
            hit = ix.isin(genes)
            n = int(hit.sum())
            passed &= n >= 0.6 * len(genes) and (
                n >= 20 or name in ["NR2F1", "Quiescence"]
            )
            w[hit] += sign / n
            for gene in sorted(genes):
                membership.append([model, name, arm, gene, int(gene in ix)])
        if not passed:
            print("Coverage exclusion", model, name)
            continue
        eligible_scores.append(name)
        weights_all.append(w)
        marker_sets.append(ix.isin(markers - pos - neg))
    A = np.stack(weights_all, axis=1)
    L = np.stack(marker_sets, axis=1).astype(float)

    # Hold the background marker set constant across the five classification scores.
    common = L[:, :5].all(axis=1)
    assert eligible_scores[:5] == labels[:5] and common.any()
    low = tum[:, common].sum(axis=1).mean()
    high = bg_train[:, common].sum(axis=1).mean()
    assert high > low

    def calculate(x):
        return (rankdata(x, axis=-1, method="average") / len(ix)) @ A

    unmix = calculate(pure)
    delta = np.stack(
        [calculate((1 - b) * tum + b * bg_train) - calculate(tum) for b in B]
    )
    slope = np.einsum("i,ijk->k", np.asarray(B), delta) / (np.dot(B, B) * len(train))
    lo = (tum @ L).mean(axis=0)
    hi = (bg_train @ L).mean(axis=0)
    assert np.all(hi > lo)
    for j, name in enumerate(eligible_scores):
        stats.append(
            [
                model,
                name,
                len(ix),
                int(L[:, j].sum()),
                lo[j],
                hi[j],
                slope[j],
                *unmix[:, j],
            ]
        )
    for lab, (t, meta) in panels.items():
        eligible = select(meta).query("preferred and minimum>=30", engine="python")
        assert len(eligible) == {"Global": 75, "HTAPP": 16}[lab]
        for row in eligible.itertuples():
            ids = [row.specimen + "__" + c for c in types]
            arr = unit(t.loc[ix, ids].values.T[1:])
            for recipe, frac in [
                ("Equal", bg["Equal"]),
                ("Observed", unit(meta.loc[ids[1:], "full_umi"].values)),
            ]:
                background = frac @ arr
                for b in [0.2, 0.5, 0.8]:
                    x = (1 - b) * pure + b * background
                    if recipe == "Equal" and b == 0.5:
                        estimates = np.clip(
                            (x[:, common].sum(axis=1) - low) / (high - low), 0, 1
                        )
                        shared.append(
                            [
                                model,
                                lab,
                                row.donor,
                                int(common.sum()),
                                low,
                                high,
                                *estimates,
                            ]
                        )
                    raw = calculate(x)
                    est = np.clip((x @ L - lo) / (hi - lo), 0, 1)
                    for j, name in enumerate(eligible_scores):
                        scores.append(
                            [
                                model,
                                lab,
                                row.source,
                                row.donor,
                                recipe,
                                b,
                                name,
                                *raw[:, j],
                                *est[:, j],
                            ]
                        )
    print(model, len(ix), "features", flush=True)
for fn, data, cols in [
    (
        "common",
        shared,
        ["model", "atlas", "donor", "markers", "lo", "hi"]
        + ["est" + str(i) for i in range(1, 7)],
    ),
    (
        "parameters",
        stats,
        ["model", "score", "universe", "markers", "lo", "hi", "beta"]
        + ["pure" + str(i) for i in range(1, 7)],
    ),
    (
        "components",
        scores,
        ["model", "atlas", "source", "donor", "recipe", "share", "score"]
        + [k + str(i) for k in ["raw", "est"] for i in range(1, 7)],
    ),
    ("coverage", membership, ["model", "score", "arm", "gene", "mapped"]),
]:
    df = pd.DataFrame(data, columns=cols)
    df.to_csv(
        out / (fn + ".tsv.gz"),
        sep="\t",
        index=False,
        float_format="%.17g",
        compression={"method": "gzip", "mtime": 0},
    )
    print(fn, len(df))
for fn in sorted(I.iterdir()):
    if fn.is_file() and fn.name.endswith(
        (
            "counts.tsv.gz",
            "groups.tsv",
            "frozen.tsv",
            "txt",
            "counts.txt.gz",
            "ncbi.tsv.gz",
        )
    ):
        print(fn.name, filehash(fn))
