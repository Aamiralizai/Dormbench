"""Post hoc transfer and perturbation analyses, Tables S93 to S98.
Usage: python Benchmark/benchmark.py NEW_OUTPUT_DIRECTORY
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, itertools
from pathlib import Path
import pandas as pd
import numpy as np
from sensitivity import passes

P = Path(__file__).resolve().parent
V = P.parent


def read(f):
    return pd.read_table(f, float_precision="round_trip", keep_default_na=False)


def source(n):
    return read(next((V / "Tables").glob(f"S{n}_*.tsv")))


def write(d, name):
    df = pd.DataFrame(d)
    df.to_csv(out / (name + ".tsv"), sep="\t", index=False, float_format="%.12g")
    print(name, len(df), flush=True)
    return df


def prob(t, c):
    c = np.sort(c.ravel())
    t = t.ravel()
    return (
        np.searchsorted(c, t, "left").mean() + np.searchsorted(c, t, "right").mean()
    ) / (2 * len(c))


def kernel(x):
    # Rows and columns are donor backgrounds. Each cell crosses all fractions and libraries.
    t = x[:, :, 3:].transpose(1, 0, 2).reshape(x.shape[1], -1)
    c = x[:, :, :3].transpose(1, 0, 2).reshape(x.shape[1], -1)
    d = t[:, None, :, None] - c[None, :, None, :]
    return ((d > 0) + 0.5 * (d == 0)).mean(axis=(2, 3))


def crosscheck():
    raw = read(P / "components.tsv.gz")
    par = read(P / "parameters.tsv.gz").set_index(["model", "score"])
    cv = read(P / "coverage.tsv.gz")
    reference = read(V / "Cutoffs/scores.tsv")
    orig = source(84)
    summary = []
    rows = []
    for (model, score), g in cv.groupby(["model", "score"]):
        ok = (model, score) in par.index
        small = score in ("Quiescence", "NR2F1")
        if ok:
            r = par.loc[model, score]
            pure = r.iloc[-6:].to_numpy(float)
            margin = min(pure[3:]) - max(pure[:3])
        else:
            margin = np.nan
        for arm, a in g.groupby("arm"):
            summary.append(
                dict(
                    model=model,
                    score=score,
                    arm=arm,
                    defined=len(a),
                    mapped=a.mapped.sum(),
                    fraction=a.mapped.mean(),
                    status=(
                        "excluded" if not ok else "short proxy" if small else "standard"
                    ),
                    pure_min_gap=margin,
                    markers=r.markers if ok else np.nan,
                    beta=r.beta if ok else np.nan,
                )
            )
        if not ok:
            continue
        assert small or margin > 0
        cuts = np.array([np.delete(pure, f).mean() for f in folds])
        x = raw[(raw.model == model) & (raw.score == score)]
        for (atlas, recipe, b), a in x.groupby(["atlas", "recipe", "share"]):
            a = a.sort_values("donor")
            y = a.iloc[:, 7:13].to_numpy(float)
            e = a.iloc[:, 13:].to_numpy(float)
            key = dict(model=model, score=score, atlas=atlas, recipe=recipe, share=b)
            for method, v in [
                ("raw", y),
                ("adjusted", y - e * r.beta),
                ("known", y - b * r.beta),
            ]:
                within = np.mean([prob(z[3:], z[:3]) for z in v])
                pooled = prob(v[:, 3:], v[:, :3])
                if small:
                    z = f = np.nan
                    hits = ["", ""]
                else:
                    hits = (v[:, folds] >= cuts[None, :, None]).sum(axis=(0, 1))
                    z, f = hits / (len(a) * len(folds))
                disp = np.median(np.median(abs(v - pure), axis=1))
                if score == "TRADITIOM":
                    cond = (
                        lambda d: (d.model == model)
                        & (d.atlas == atlas)
                        & (d.recipe == recipe)
                        & (d.share == b)
                        & (d.method == method)
                    )
                    old = reference[cond(reference)].sort_values("donor")
                    assert list(a.donor) == list(old.donor)
                    np.testing.assert_allclose(
                        v, old.iloc[:, -6:].to_numpy(), atol=1e-11, rtol=0
                    )
                    q = orig[cond(orig)].iloc[0]
                    np.testing.assert_allclose(
                        [disp, pooled, z, f],
                        [q.median_shift, q.pooled, q.zero, q.full],
                        atol=1e-9,
                        rtol=0,
                    )
                rows.append(
                    dict(
                        **key,
                        method=method,
                        n=len(a),
                        median_shift=disp,
                        within=within,
                        pooled=pooled,
                        zero=z,
                        full=f,
                        passes="" if small else int(passes(hits, len(a) * len(folds))),
                        comparator_calls=hits[0],
                        target_calls=hits[1],
                    )
                )
    write(summary, "S93_coverage")
    t = write(rows, "S94_transfer")
    grid = []
    for (recipe, share, method), a in t[t.score == "TRADITIOM"].groupby(
        ["recipe", "share", "method"]
    ):
        assert len(a) == 4
        for c, f in itertools.product([0.05, 0.10, 0.15], [0.7, 0.8, 0.9]):
            passed = a[
                [
                    bool(
                        passes(
                            [int(r.comparator_calls), int(r.target_calls)],
                            r.n * len(folds),
                            round(100 * c),
                            round(100 * f),
                        )
                    )
                    for r in a.itertuples()
                ]
            ]
            grid.append(
                dict(
                    recipe=recipe,
                    share=share,
                    method=method,
                    ceiling=c,
                    floor=f,
                    passed=len(passed),
                    total=len(a),
                    settings=" | ".join(passed.atlas + " " + passed.model),
                )
            )
    write(grid, "S95_criteria")


def uncertainty():
    s = read(V / "Cutoffs/scores.tsv")
    marker = read(V / "Thresholds/markers.tsv")
    wu = read(V / "Thresholds/calibration.tsv")
    s91 = source(91)
    rng = np.random.default_rng(36011)
    ci = []
    joint = []
    studies = []
    for (atlas, model, recipe), q in s[s.share > 0].groupby(
        ["atlas", "model", "recipe"]
    ):
        key = dict(atlas=atlas, model=model, recipe=recipe)
        matrices = {}
        for method, a in q.groupby("method"):
            a = a.sort_values(["share", "donor"])
            assert a.groupby("share").donor.apply(tuple).nunique() == 1
            assert list(a.share.unique()) == [0.2, 0.5, 0.8]
            n = a.donor.nunique()
            matrices[method] = a.iloc[:, -6:].to_numpy().reshape(3, n, 6)
            src = a.source.to_numpy()[:n]
            donors = a.donor.to_numpy()[:n]
        # Paired donor resampling carries all fractions and both sets of libraries together.
        w = rng.multinomial(n, np.full(n, 1 / n), size=5000) / n
        K = {m: kernel(v) for m, v in matrices.items()}
        for m in ["adjusted", "known"]:
            diff = K[m] - K["raw"]
            ref = s91[
                (s91.recipe == recipe)
                & (s91.atlas == atlas)
                & (s91.model == model)
                & (s91.method == m)
            ].iloc[0]
            assert abs(diff.mean() - ref.mixed_minus_raw) < 1e-9
            samples = ((w @ diff) * w).sum(axis=1)
            lo, hi = np.quantile(samples, [0.025, 0.975])
            # The pooled kernel averages three same-fraction and six different-fraction pairs.
            matched = np.mean(
                [
                    kernel(matrices[m][i : i + 1]) - kernel(matrices["raw"][i : i + 1])
                    for i in range(3)
                ],
                axis=0,
            )
            different = (3 * diff - matched) / 2
            extra = {}
            for label, contrast in [("matched", matched), ("different", different)]:
                draws = ((w @ contrast) * w).sum(axis=1)
                extra[label + "_change"] = contrast.mean()
                extra[label + "_lo"], extra[label + "_hi"] = np.quantile(
                    draws, [0.025, 0.975]
                )
            ci.append(
                dict(
                    **key,
                    method=m,
                    n=n,
                    raw=K["raw"].mean(),
                    ordering=K[m].mean(),
                    **extra,
                    change=diff.mean(),
                    lo=lo,
                    hi=hi,
                )
            )
        if recipe != "Equal":
            continue
        base = (
            s[(s.share == 0) & (s.model == model) & (s.method == "raw")]
            .iloc[0, -6:]
            .to_numpy(float)
        )
        thresholds = np.array([np.delete(base, ids).mean() for ids in folds])
        for m, v in matrices.items():
            rates = (v[1][:, folds] >= thresholds[None, :, None]).mean(axis=1)
            for mode in ["donor_mean"] + (
                ["study_mean"] + ["omit_" + j for j in sorted(set(src))]
                if len(set(src)) > 1
                else []
            ):
                keep = np.ones(n, dtype=bool)
                if mode.startswith("omit_"):
                    keep = src != mode[5:]
                weight = keep.astype(float)
                if mode == "study_mean":
                    weight = np.array([1 / sum(src == k) for k in src])
                weight = weight / weight.sum()
                z, f = weight @ rates
                studies.append(
                    dict(
                        **key,
                        method=m,
                        weighting=mode,
                        n=int(keep.sum()),
                        studies=len(set(src[keep])),
                        zero=z,
                        full=f,
                        ordering_change=weight @ (K[m] - K["raw"]) @ weight,
                    )
                )
        # Cross deletion of a training donor and a pair of libraries. Rebuild all valid splits.
        wt = wu[wu.space == model]
        g = marker[(marker.space == model) & (marker.atlas == atlas)].sort_values(
            ["donor", "library"]
        )
        assert len(wt) == 13 and np.array_equal(
            g.donor.to_numpy(), np.repeat(donors, 6)
        )
        mass = (0.5 * g.pure + 0.5 * g.background).to_numpy().reshape(n, 6)
        for omit in ["none", *wt.omission_id]:
            lo, hi, beta = wt[wt.omission_id != omit][["lo", "hi", "beta"]].mean()
            assert hi > lo
            est = np.clip((mass - lo) / (hi - lo), 0, 1)
            for m, x in [
                ("adjusted", matrices["raw"][1] - beta * est),
                ("known", matrices["raw"][1] - 0.5 * beta),
            ]:
                if omit == "none":
                    np.testing.assert_allclose(x, matrices[m][1], atol=1e-10, rtol=0)
                for remove in [(), *map(tuple, folds)]:
                    ids = [i for i in range(6) if i not in remove]
                    pairs = np.array(
                        [pair for pair in folds if not set(pair) & set(remove)]
                    )
                    cut = np.array(
                        [
                            base[[k for k in ids if k not in pair]].mean()
                            for pair in pairs
                        ]
                    )
                    hits = (x[:, pairs] >= cut[None, :, None]).sum(axis=(0, 1))
                    z, f = hits / (n * len(pairs))
                    joint.append(
                        dict(
                            **key,
                            method=m,
                            omitted_Wu=omit,
                            omitted_comparator=(remove[0] + 1 if remove else 0),
                            omitted_target=(remove[1] + 1 if remove else 0),
                            splits=len(pairs),
                            n=n,
                            zero=z,
                            full=f,
                            passes=int(passes(hits, n * len(pairs))),
                        )
                    )
    write(ci, "S96_paired_ordering")
    write(joint, "S97_joint_omission")
    write(studies, "S98_study_weights")


folds = np.array(list(itertools.product(range(3), range(3, 6))))
if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True, parents=True)
    crosscheck()
    uncertainty()
