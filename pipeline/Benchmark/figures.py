"""Render supplementary Figures S11 and S12 from digital tables."""

from pathlib import Path
import sys, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mp
import numpy as np, pandas as pd

T = Path(__file__).resolve().parents[1] / "Tables"
O = Path(sys.argv[1])
O.mkdir(parents=True, exist_ok=True)


def t(k):
    return pd.read_table(next(T.glob("S%d_*" % k)))


navy = "#16324A"
grey = "#455D70"
teal = "#006E65"
gold = "#AE490E"
line = "#CFDDE4"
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
    f.text(x, y, s, fontsize=size, color=c, weight="bold" if b else "normal", ha=ha, va="center")


def box(x, y, w, h, color):
    f.add_artist(
        mp.Rectangle(
            (x, y), w, h, transform=f.transFigure, facecolor=color, edgecolor="none", zorder=-2
        )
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


f = plt.figure(figsize=(7.12, 6.45))
g = t(95)
h = t(96)
txt(0.018, 0.964, "A   Settings meeting both call criteria at 50% background RNA", 10, navy, True)
txt(
    0.018,
    0.919,
    "Columns give the maximum high-call rate without target. Rows give the minimum with full target.",
    7.6,
    grey,
)
palette = ["#F0F4F6", "#C6E8E1", "#80CABC", "#248C83", "#005C59"]
for i, (method, label) in enumerate(
    zip(["raw", "adjusted", "known"], ["Unadjusted", "Marker estimate", "Known fraction"])
):
    x = 0.23 + i * 0.251
    txt(x + 0.104, 0.866, label, 8.5, navy, True, "center")
    for j in range(3):
        txt(x + 0.034 + 0.069 * j, 0.826, ["5%", "10%", "15%"][j], 8, grey, False, "center")
    for r, recipe in enumerate(["Equal", "Observed"]):
        y = 0.782 - 0.187 * r
        if not i:
            txt(0.018, y - 0.035, recipe, 8, navy, True)
            txt(0.018, y - 0.075, "shares", 8, grey)
        for k, floor in enumerate([0.9, 0.8, 0.7]):
            yy = y - 0.05 * k
            if not i:
                txt(0.209, yy, "%d%%" % round(floor * 100), 8, grey, False, "right")
            for j, cap in enumerate([0.05, 0.1, 0.15]):
                a = g[
                    (g.method == method)
                    & (g.share == 0.5)
                    & (g.recipe == recipe)
                    & (g.floor == floor)
                    & (g.ceiling == cap)
                ]
                assert len(a) == 1
                v = int(a.iloc[0].passed)
                xx = x + j * 0.069
                box(xx, yy - 0.023, 0.066, 0.046, palette[v])
                txt(xx + 0.033, yy, f"{v}/4", 8, "white" if v > 2 else navy, True, "center")
                if k == 1 and j == 0:
                    f.add_artist(
                        mp.Rectangle(
                            (xx, yy - 0.023),
                            0.066,
                            0.046,
                            transform=f.transFigure,
                            fill=False,
                            edgecolor=gold,
                            lw=1.4,
                        )
                    )
txt(
    0.018,
    0.435,
    "Orange outlines mark the original 5% and 80% criteria. The score cutoffs stay fixed.",
    7.7,
    gold,
)
box(0.018, 0.404, 0.964, 0.002, line)
txt(0.018, 0.368, "B   Change in ordering across 20%, 50% and 80% background RNA", 10, navy, True)
for i, recipe in enumerate(["Equal", "Observed"]):
    x = 0.187 + i * 0.418
    ax = f.add_axes([x, 0.104, 0.355, 0.184])
    txt(x + 0.177, 0.321, recipe + " shares", 8.4, navy, True, "center")
    ax.set_xlim(-6, 15)
    ax.set_ylim(-0.5, 3.5)
    ax.set_xticks([-5, 0, 5, 10, 15])
    ax.axvline(0, c=grey, lw=0.85, ls="--")
    ax.set_yticks([3, 2, 1, 0])
    ax.set_yticklabels(
        ["Global MCF7", "Global matrix", "HTAPP MCF7", "HTAPP matrix"] if not i else []
    )
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, pad=3, labelsize=7.6)
    ax.grid(axis="x", c=line, lw=0.55)
    ax.set_axisbelow(True)
    for j, (at, model) in enumerate(
        [("Global", "MCF7"), ("Global", "Matrix"), ("HTAPP", "MCF7"), ("HTAPP", "Matrix")]
    ):
        a = h[
            (h.method == "adjusted") & (h.recipe == recipe) & (h.atlas == at) & (h.model == model)
        ].iloc[0]
        ax.plot([100 * a.lo, 100 * a.hi], [3 - j] * 2, color=teal, lw=1.6)
        ax.plot(a.change * 100, 3 - j, "o", ms=5, c=teal)
txt(
    0.55,
    0.027,
    "Marker adjustment minus raw ordering (percentage points, 95% donor intervals)",
    7.7,
    grey,
    False,
    "center",
)
output("S11")
f = plt.figure(figsize=(7.12, 6.6))
a = t(94)
a = a[(a.recipe == "Equal") & (a.share == 0.5)]
names = {
    "TRADITIOM": "TRADITIOM",
    "PreAdapted": "PreAdapted",
    "Latency": "Latency",
    "InvG2M": "Inverse G2M",
    "InvE2F": "Inverse E2F",
    "NR2F1": "NR2F1 axis",
    "Quiescence": "Quiescence",
}
txt(0.012, 0.961, "Model mixtures with equal lineage shares at 50% background RNA", 10, navy, True)
txt(
    0.012,
    0.915,
    "Marker adjustment uses a separate calibration for each score. Columns show four model and collection pairs.",
    7.1,
    grey,
)
sets = [("Global", "MCF7"), ("Global", "Matrix"), ("HTAPP", "MCF7"), ("HTAPP", "Matrix")]
for k, (lab, desc) in enumerate(
    [
        ("A   Reduction in median absolute shift", "Raw minus adjusted"),
        ("B   Ordering across backgrounds", "Adjusted (%)"),
        ("C   Fixed cutoffs", "Criteria met"),
    ]
):
    x = [0.188, 0.468, 0.748][k]
    step = 0.061
    txt(x + 0.122, 0.848, lab.split("   ")[0], 10, teal, True, "center")
    txt(x + 0.122, 0.804, lab.split("   ")[1], 7, navy, True, "center")
    txt(x + 0.122, 0.765, desc, 7.5, grey, False, "center")
    for j, at in enumerate(["Global", "HTAPP"]):
        txt(x + 0.061 + 0.122 * j, 0.704, at, 7.6, navy, True, "center")
        box(x + 0.122 * j, 0.68, 0.118, 0.002, line)
    for j, (at, model) in enumerate(sets):
        xx = x + j * step
        txt(xx + 0.029, 0.654, model, 6.8, grey, False, "center")
        for i, (score, label) in enumerate(names.items()):
            yy = 0.599 - i * 0.056 - (0.038 if i >= 5 else 0)
            if k == j == 0:
                txt(0.009, yy, label, 7.7, navy, i == 0)
            q = a[(a.model == model) & (a.atlas == at) & (a.score == score)].set_index("method")
            if q.empty:
                val = "NA"
                color = "#EFF1F3"
            elif k == 0:
                d = q.loc["raw", "median_shift"] - q.loc["adjusted", "median_shift"]
                val = f"{d:.3f}".replace("-", "−")
                color = "#D2EEE9" if d > 0 else "#FBE0CB"
            elif k == 1:
                d = q.loc["adjusted", "pooled"]
                val = f"{100*d:.1f}"
                color = "#DFEAF9" if d >= 0.9 else "#F0F4F7"
            elif i >= 5:
                val = "—"
                color = "#EFF1F3"
            else:
                val = "Yes" if q.loc["adjusted", "passes"] == 1 else "No"
                color = "#D2EEE9" if val == "Yes" else "#F9E8DC"
            box(xx, yy - 0.026, 0.058, 0.052, color)
            txt(xx + 0.029, yy, val, 6.75, navy, False, "center")
txt(0.009, 0.309, "Short gene lists", 7.3, grey, True)
box(0.187, 0.31, 0.799, 0.002, line)
txt(
    0.01,
    0.131,
    "A   Positive values indicate smaller shifts. Absolute changes depend on the scale of each score.",
    7.55,
    grey,
)
txt(
    0.01,
    0.089,
    "B   Each target is compared with every comparator. Blue marks at least 90% correct ordering before rounding.",
    7.15,
    grey,
)
txt(
    0.01,
    0.047,
    "C   Yes requires ≤5% high calls without target and ≥80% with full target. NA indicates low coverage. A dash means untested.",
    6.85,
    grey,
)
output("S12")
