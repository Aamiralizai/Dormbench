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


def box(x, y, w, h, color):
    f.add_artist(
        mp.Rectangle(
            (x, y),
            w,
            h,
            transform=f.transFigure,
            facecolor=color,
            edgecolor="none",
            zorder=-2,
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


f = plt.figure(figsize=(6.4, 7.38))
g = t(95)
h = t(96)
txt(0.018, 0.964, "A   TRADITIOM classifications at 50% background RNA", 10, navy, True)
txt(
    0.018,
    0.919,
    "Columns set the comparator ceiling. Rows set the target floor.",
    8.6,
    grey,
)
palette = ["#F0F4F6", "#C6E8E1", "#80CABC", "#248C83", "#005C59"]
for i, (method, label) in enumerate(
    zip(
        ["raw", "adjusted", "known"],
        ["Unadjusted", "Marker estimate", "Known fraction"],
    )
):
    x = 0.23 + i * 0.251
    txt(x + 0.104, 0.866, label, 8.5, navy, True, "center")
    for j in range(3):
        txt(
            x + 0.034 + 0.069 * j,
            0.826,
            ["5%", "10%", "15%"][j],
            8,
            grey,
            False,
            "center",
        )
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
                txt(
                    xx + 0.033,
                    yy,
                    f"{v}/4",
                    8,
                    "white" if v > 2 else navy,
                    True,
                    "center",
                )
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
    "Outlines mark the 5% ceiling and 80% floor. Each split keeps its cutoff.",
    8.6,
    gold,
)
box(0.018, 0.404, 0.964, 0.002, line)
txt(
    0.018,
    0.368,
    "B   TRADITIOM ordering across equally weighted RNA fractions",
    10,
    navy,
    True,
)
for i, recipe in enumerate(["Equal", "Observed"]):
    x = 0.195 + i * 0.418
    ax = f.add_axes([x, 0.116, 0.355, 0.174])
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
    ax.tick_params(length=0, pad=3, labelsize=8.6)
    ax.grid(axis="x", c=line, lw=0.55)
    ax.set_axisbelow(True)
    for j, (at, model) in enumerate(
        [
            ("Global", "MCF7"),
            ("Global", "Matrix"),
            ("HTAPP", "MCF7"),
            ("HTAPP", "Matrix"),
        ]
    ):
        a = h[
            (h.method == "adjusted")
            & (h.recipe == recipe)
            & (h.atlas == at)
            & (h.model == model)
        ].iloc[0]
        ax.plot([100 * a.lo, 100 * a.hi], [3 - j] * 2, color=teal, lw=1.6)
        ax.plot(a.change * 100, 3 - j, "o", ms=5, c=teal)

txt(
    0.57,
    0.047,
    "Marker adjusted minus raw ordering (percentage points)",
    8.8,
    navy,
    True,
    "center",
)
txt(
    0.57,
    0.018,
    "20%, 50% and 80% background RNA with pointwise 95% donor intervals",
    8.2,
    grey,
    False,
    "center",
)
output("S11")
f = plt.figure(figsize=(6.4, 7.48))
g = t(94).query("recipe=='Equal' and share==0.5")
h = t(100).set_index(["atlas", "model", "score"])
sets = [
    ("Global", "MCF7"),
    ("Global", "Matrix"),
    ("HTAPP", "MCF7"),
    ("HTAPP", "Matrix"),
]
scores = [
    "TRADITIOM",
    "PreAdapted",
    "Latency",
    "InvG2M",
    "InvE2F",
    "NR2F1",
    "Quiescence",
]
names = [
    "TRADITIOM",
    "PreAdapted",
    "Latency",
    "Inverse G2M",
    "Inverse E2F",
    "NR2F1 axis",
    "Quiescence",
]
txt(0.012, 0.973, "Equal lineage shares at 50% background RNA", 11, navy, True)
txt(0.012, 0.932, "Panel A", 9.8, navy, True)
txt(0.012, 0.902, "Panel B", 9.8, navy, True)
txt(0.155, 0.932, "Raw minus adjusted median absolute shift in score units", 8.7, grey)
txt(0.155, 0.902, "Darker blue indicates greater ordering across backgrounds", 8.7, grey)
for i, x in enumerate([0.192, 0.607]):
    txt(
        x + 0.19,
        0.852,
        ["A    Shift reduction", "B    Ordering (%)"][i],
        9.6,
        teal,
        True,
        "center",
    )
    for j in range(4):
        cx = x + 0.047 + j * 0.095
        if not j % 2:
            txt(cx + 0.0475, 0.815, sets[j][0], 8.9, navy, True, "center")
        txt(cx, 0.783, sets[j][1], 8.2, grey, False, "center")
        for k, score in enumerate(scores):
            yy = 0.746 - 0.044 * k - (0.017 if k > 4 else 0)
            if i == j == 0:
                txt(0.011, yy, names[k], 8.55, navy, k < 5)
            a, m = sets[j]
            rows = g[(g.score == score) & (g.atlas == a) & (g.model == m)].set_index(
                "method"
            )
            label = "NA"
            bg = "#E8EAEC"
            fg = grey
            if len(rows):
                if i == 0:
                    val = (
                        rows.loc["raw", "median_shift"]
                        - rows.loc["adjusted", "median_shift"]
                    )
                    label = f"{val:.3f}".replace("-", "−")
                    bg = "#DCF0EA" if val > 0 else "#FAE4D7"
                    fg = teal if val > 0 else gold
                else:
                    val = rows.loc["adjusted", "pooled"]
                    label = f"{100*val:.1f}"
                    bg = plt.cm.Blues(0.055 + 0.29 * np.clip((val - 0.7) / 0.3, 0, 1))
                    fg = navy
            box(cx - 0.046, yy - 0.0205, 0.092, 0.041, bg)
            txt(cx, yy, label, 8.45, fg, False, "center")
box(0.01, 0.539, 0.98, 0.0018, line)
txt(
    0.012,
    0.416,
    "Positive values in A indicate smaller shifts. NA indicates low coverage.",
    8.55,
    grey,
)
box(0.01, 0.391, 0.98, 0.002, line)
txt(0.012, 0.357, "C   High calls at each split’s training midpoint", 10, navy, True)
txt(
    0.012,
    0.324,
    "Each pair gives comparator and target rates (%) after marker adjustment.",
    8.55,
    grey,
)
for j, (atlas, model) in enumerate(sets):
    cx = 0.29 + 0.2 * j
    if not j % 2:
        txt(
            cx + 0.1,
            0.282,
            atlas + ("   (75 donors)" if not j else "   (16 donors)"),
            9,
            navy,
            True,
            "center",
        )
    txt(cx, 0.251, model, 8.65, grey, False, "center")
    for k, score in enumerate(scores[:5]):
        a = h.loc[atlas, model, score]
        yy = 0.213 - k * 0.039
        if not j:
            txt(0.011, yy, names[k], 8.55, navy, True)
        box(cx - 0.098, yy - 0.018, 0.196, 0.036, teal if a.passes else "#EEF3F6")
        txt(
            cx,
            yy,
            f"{100*a.zero:.2f} / {100*a.full:.2f}",
            8.8,
            "white" if a.passes else navy,
            bool(a.passes),
            "center",
        )
txt(
    0.011,
    0.016,
    "Teal marks comparator ≤5% and target ≥80% before rounding. See S100 for intervals.",
    8.15,
    teal,
)
output("S12")
