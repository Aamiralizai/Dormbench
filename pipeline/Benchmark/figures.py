"""Render supplementary Figures S11 and S12 from digital tables."""

from pathlib import Path
import sys, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np, pandas as pd

T = Path(__file__).resolve().parents[1] / "Tables"
O = Path(sys.argv[1])
O.mkdir(parents=True, exist_ok=True)


def t(k):
    return pd.read_table(next(T.glob("S%d_*" % k)))


navy = "#182F44"
grey = "#40576B"
teal = "#00746D"
gold = "#AD460B"
line = "#D7E1E7"
blue = "#2D579C"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "DormBench",
        "text.color": navy,
        "axes.labelcolor": navy,
        "xtick.color": grey,
        "ytick.color": grey,
    }
)


def txt(x, y, s, size=8, c=navy, b=False, ha="left"):
    f.text(
        x,
        y,
        s,
        fontsize=size,
        color=c,
        weight="bold" if b else "normal",
        ha=ha,
        va="center",
    )


def output(name):
    for ext in ["svg", "png", "pdf"]:
        f.savefig(
            O / (name + "." + ext),
            dpi=600,
            metadata=(
                {"Date": None}
                if ext == "svg"
                else {"CreationDate": None, "ModDate": None} if ext == "pdf" else {}
            ),
        )
    f.savefig(O / (name + "_proof.png"), dpi=135)
    plt.close(f)


def title(x, y, letter, label):
    txt(x, y, letter, 12, navy, True)
    txt(x + 0.039, y, label, 9.35, navy, True)


def rule(y):
    f.add_artist(
        plt.Line2D([0.016, 0.985], [y, y], transform=f.transFigure, color=line, lw=0.8)
    )


def key(x, y, col, mark, label):
    f.add_artist(
        plt.Line2D([x], [y], marker=mark, ms=4.6, color=col, transform=f.transFigure)
    )
    txt(x + 0.017, y, label, 8.25, col, True)


def axis(x, y, w, h, bounds, ticks, n):
    ax = f.add_axes([x, y, w, h])
    ax.set(xlim=bounds, xticks=ticks, ylim=(-0.5, n - 0.5), yticks=[])
    ax.tick_params(length=2, pad=3, labelsize=8)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color(line)
    for j in range(n - 1):
        ax.axhline(j + 0.5, color=line, lw=0.55, zorder=0)
    return ax


groups = [
    ("Global", "MCF7"),
    ("Global", "Matrix"),
    ("HTAPP", "MCF7"),
    ("HTAPP", "Matrix"),
]
f = plt.figure(figsize=(6.4, 7.38))
grid = t(95)
h = t(96).query("method=='adjusted'").set_index(["atlas", "model", "recipe"])
title(0.016, 0.97, "A", "TRADITIOM classifications at 50% background RNA")
for x, lab, c, m in zip(
    [0.20, 0.455, 0.73],
    ["Unadjusted", "Marker estimate", "Known fraction"],
    [grey, gold, teal],
    ["o", "D", "s"],
):
    key(x, 0.92, c, m, lab)
txt(0.064, 0.875, "Comparator", 8.0, navy, True, "center")
txt(0.064, 0.852, "ceiling", 8.0, navy, True, "center")
for i, recipe in enumerate(["Equal", "Observed"]):
    x = 0.158 + 0.434 * i
    txt(x + 0.18, 0.863, recipe + " lineage shares", 8.65, navy, True, "center")
    ax = axis(x, 0.64, 0.36, 0.194, (-0.24, 4.24), range(5), 3)
    for j, cap in enumerate([0.05, 0.10, 0.15]):
        if not i:
            txt(
                0.064,
                0.64 + 0.194 * (2.5 - j) / 3,
                f"{cap:.0%}",
                8.8,
                navy,
                j == 0,
                "center",
            )
        for k, (method, col, symbol) in enumerate(
            zip(["raw", "adjusted", "known"], [grey, gold, teal], ["o", "D", "s"])
        ):
            sub = grid[
                (grid.recipe == recipe)
                & (grid.share == 0.5)
                & (grid.method == method)
                & (grid.ceiling == cap)
                & (grid.floor == 0.8)
            ]
            assert len(sub) == 1
            ax.plot(
                sub.passed.iloc[0],
                2 - j + (0.26 - k * 0.26),
                marker=symbol,
                ms=4.4,
                c=col,
            )
    for v in range(5):
        ax.axvline(v, color=line, lw=0.45, ls=":", zorder=0)
txt(
    0.548,
    0.575,
    "Settings meeting both criteria at an 80% target floor",
    8.6,
    navy,
    False,
    "center",
)
rule(0.541)
title(0.016, 0.505, "B", "Change in TRADITIOM ordering across background fractions")
key(0.265, 0.458, grey, "o", "Equal lineage shares")
key(0.596, 0.458, blue, "D", "Observed lineage shares")
for j, (atlas, model) in enumerate(groups):
    y = 0.111 + 0.285 * (3.5 - j) / 4
    txt(0.016, y + 0.01, atlas, 8.4, navy, True)
    txt(0.016, y - 0.01, model, 8.2, grey)
for col, (prefix, lab) in enumerate(
    [
        ("", "All pairs"),
        ("matched_", "Same fraction"),
        ("different_", "Different fractions"),
    ]
):
    x = 0.16 + 0.285 * col
    txt(x + 0.116, 0.418, lab, 8.5, navy, True, "center")
    ax = axis(x, 0.111, 0.232, 0.285, (-23, 24), [-20, 0, 20], 4)
    ax.axvline(0, color=grey, ls="--", lw=0.8)
    for j, (at, model) in enumerate(groups):
        for recipe, color, symbol, of in [
            ("Equal", grey, "o", 0.145),
            ("Observed", blue, "D", -0.145),
        ]:
            row = h.loc[at, model, recipe]
            lo, point, hi = [row[prefix + n] * 100 for n in ["lo", "change", "hi"]]
            assert -23 < lo <= point <= hi < 24
            yy = 3 - j + of
            ax.plot([lo, hi], [yy] * 2, color=color, lw=1.35)
            ax.plot(point, yy, symbol, ms=4.2, c=color)
txt(
    0.56,
    0.053,
    "Marker adjusted minus raw ordering (percentage points)",
    8.6,
    navy,
    False,
    "center",
)
txt(
    0.56,
    0.017,
    "Points show estimates and lines show 95% donor intervals.",
    8.3,
    grey,
    False,
    "center",
)
output("S11")

f = plt.figure(figsize=(6.4, 7.48))
rates = t(100).set_index(["atlas", "model", "score"])
g = (
    t(94)
    .query('share==0.5 and recipe=="Equal"')
    .set_index(["atlas", "model", "score", "method"])
)
scores = ["TRADITIOM", "PreAdapted", "Latency", "InvG2M", "InvE2F"]
names = ["TRADITIOM", "PreAdapted", "Latency", "Inverse G2M", "Inverse E2F"]
title(0.014, 0.971, "A", "Score displacement and ordering")
title(0.585, 0.971, "B", "High calls at fixed cutoffs")
key(0.15, 0.921, grey, "o", "Unadjusted")
key(0.397, 0.921, gold, "D", "Marker estimate")
f.add_artist(
    plt.Rectangle(
        (0.70, 0.91),
        0.026,
        0.021,
        facecolor="#E0F2E9",
        edgecolor="#A3CABA",
        transform=f.transFigure,
    )
)
txt(0.738, 0.921, "Target ranges", 8.2, teal, True)
spec = [
    ("Absolute shift", (-0.005, 0.105), [0, 0.05, 0.1]),
    ("Ordered (%)", (75, 102), [80, 90, 100]),
    ("Comparator (%)", (-6, 106), [0, 50, 100]),
    ("Target (%)", (-6, 106), [0, 50, 100]),
]
xx = [0.201, 0.394, 0.601, 0.814]
for i, (head, _, _) in enumerate(spec):
    txt(xx[i] + 0.076, 0.868, head, 8.3, navy, True, "center")
for j, (atlas, model) in enumerate(groups):
    base = 0.676 - 0.194 * j
    if j:
        rule(base + 0.164)
    txt(0.013, base + 0.14, atlas + "   " + model, 8.55, navy, True)
    for k, name in enumerate(names):
        txt(0.013, base + 0.12 * (4.5 - k) / 5, name, 8.05, grey)
    for col, (head, lim, ticks) in enumerate(spec):
        ax = axis(xx[col], base, 0.152, 0.12, lim, ticks, 5)
        if col == 0:
            ax.set_xticklabels(["0", "0.05", "0.10"])
        if col == 1:
            ax.set_xticklabels(["80", "90", "100"])
        if j < 3:
            ax.tick_params(bottom=False, labelbottom=False)
        if col >= 2:
            ax.axvspan(*([0, 5] if col == 2 else [80, 100]), color="#E0F2E9", zorder=-3)
            ax.axvline(5 if col == 2 else 80, ls="--", lw=0.78, c=navy, zorder=1)
        for k, score in enumerate(scores):
            row = rates.loc[atlas, model, score]
            y = 4 - k
            if col < 2:
                vals = [
                    g.loc[atlas, model, score, method][
                        "median_shift" if col == 0 else "pooled"
                    ]
                    * (100 if col else 1)
                    for method in ["raw", "adjusted"]
                ]
                assert lim[0] < min(vals) and max(vals) < lim[1], (head, score, vals)
                ax.plot(vals, [y + 0.125, y - 0.125], c="#A2B5C2", lw=1.15)
                ax.plot(vals[0], y + 0.125, "o", ms=3.55, c=grey)
                ax.plot(vals[1], y - 0.125, "D", ms=3.15, c=gold)
            else:
                keyname = "zero" if col == 2 else "full"
                lo, v, hi = [100 * row[keyname + x] for x in ["_lo", "", "_hi"]]
                ax.plot([lo, hi], [y, y], lw=1.15, color=gold)
                ax.plot(v, y, "D", ms=3.45, c=gold)
                if col == 3 and j == 2 and k == 2:
                    ax.text(
                        53,
                        y,
                        f"{v:.2f}%",
                        va="center",
                        ha="right",
                        fontsize=8,
                        color=gold,
                    )
                if col == 3 and row.passes:
                    txt(
                        0.982,
                        base + 0.12 * (4.5 - k) / 5,
                        "*",
                        10,
                        teal,
                        True,
                        "center",
                    )
txt(
    0.50,
    0.038,
    "Shading marks ≤5% comparator and ≥80% target calls. Lines in B show 95% donor intervals.",
    8.0,
    grey,
    False,
    "center",
)
txt(
    0.50,
    0.011,
    "* Both criteria met by point estimate. See S100 for rates and decision counts.",
    8.0,
    teal,
    False,
    "center",
)
output("S12")
