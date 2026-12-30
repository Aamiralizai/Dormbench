"""Render Figures S11 and S12 from the DormBench digital tables."""

import numpy as np, pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Circle, Polygon
from pathlib import Path

root = Path(__file__).resolve().parent
import argparse
from matplotlib import font_manager

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "output", type=Path, help="Destination for PDF, SVG and 600 dpi PNG figures"
)
parser.add_argument(
    "--tables",
    type=Path,
    default=root.parent / "Tables",
    help="Directory containing S91, S94, S95, S96, S100, S103 and S104",
)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)


def t(n):
    files = list(args.tables.glob(f"S{n}_*.tsv"))
    if len(files) != 1:
        raise ValueError(
            f"Expected one S{n} table in {args.tables}, found {len(files)}"
        )
    return pd.read_table(files[0], float_precision="round_trip")


influence = t(103)
joint = t(104).set_index(["atlas", "model", "score"], verify_integrity=True)
grid = (
    t(95)
    .query("share==0.5 and floor==0.8", engine="python")
    .set_index(["method", "recipe", "ceiling"])
)
h = t(96).query('method=="adjusted"').set_index(["atlas", "model", "recipe"])
e = t(91).set_index(["atlas", "model", "recipe", "method"])
z = t(100).set_index(["atlas", "model", "score"])
g = (
    t(94)
    .query('share==0.5 and recipe=="Equal"')
    .set_index(["atlas", "model", "score", "method"])
)
groups = [
    ("Global", "MCF7"),
    ("Global", "Matrix"),
    ("HTAPP", "MCF7"),
    ("HTAPP", "Matrix"),
]
scores = ["TRADITIOM", "PreAdapted", "Latency", "InvG2M", "InvE2F"]
names = ["TRADITIOM", "PreAdapted", "Latency", "Inverse G2M", "Inverse E2F"]
recipes = ["Equal", "Observed"]
caps = [0.05, 0.10, 0.15]
fractions = [20, 50, 80]


def pairs(group, r):
    d = e.loc[group + (r, "adjusted")]
    u = e.loc[group + (r, "raw")]
    return np.array(
        [
            [
                100 * (d[k] - u[k])
                for b in fractions
                for k in [f"target{a}_comparator{b}"]
            ]
            for a in fractions
        ]
    )


def counts(r):
    return [int(grid.loc["adjusted", r, c].passed) for c in caps]


def rate(k, s):
    return z.loc[groups[k] + (scores[s],)]


def order(k, s):
    return g.loc[groups[k] + (scores[s], "adjusted")].pooled * 100


# Check the nine S91 cells against the paired S96 contrasts before drawing.
for group in groups:
    for r in recipes:
        m = pairs(group, r)
        row = h.loc[group + (r,)]
        np.testing.assert_allclose(
            [m.mean(), np.trace(m) / 3, m[~np.eye(3, dtype=bool)].mean()],
            [row.change * 100, row.matched_change * 100, row.different_change * 100],
            atol=1e-7,
        )
for r in recipes:
    assert all(
        grid.loc["raw", r, c].passed == 0 and grid.loc["known", r, c].passed == 4
        for c in caps
    )
# Check classifications against integer counts before rounding.
assert len(z) == 20 and (z.shift_reduction > 0).sum() == 19 and z.passes.sum() == 4
for k in range(4):
    for j in range(5):
        a = rate(k, j)
        np.testing.assert_allclose(
            [a.zero, a.full],
            [
                a.comparator_calls / a.decisions_per_group,
                a.target_calls / a.decisions_per_group,
            ],
            atol=1e-10,
        )
        assert a.passes == (
            (20 * a.comparator_calls <= a.decisions_per_group)
            and (5 * a.target_calls >= 4 * a.decisions_per_group)
        )
        assert (
            abs(
                g.loc[groups[k] + (scores[j], "raw")].median_shift
                - g.loc[groups[k] + (scores[j], "adjusted")].median_shift
                - a.shift_reduction
            )
            < 1e-9
        )
W, H = 520, 576
available = {f.name for f in font_manager.fontManager.ttflist}
font = next(n for n in ("Arial", "Liberation Sans", "DejaVu Sans") if n in available)
ink = "#172D3D"
grey = "#465C6B"
light = "#CCD8DF"
pale = "#F1F5F7"
muted = "#80929D"
white = "#FFFFFF"
sea = "#007766"
mpl.rcParams.update(
    {
        "font.family": font,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "Bench-ink",
        "text.color": ink,
        "axes.unicode_minus": True,
    }
)


def page():
    global f, ax
    f = plt.figure(figsize=(W / 72, H / 72), facecolor="white")
    ax = f.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(H, 0))
    ax.axis("off")


def text(x, y, msg, fs=9.6, color=ink, b=False, align="left", family=font, **kw):
    ax.text(
        x,
        y,
        str(msg),
        color=color,
        fontsize=fs * (0.88 if font == "DejaVu Sans" else 1),
        fontweight="bold" if b else "normal",
        ha=align,
        va="center",
        family=family,
        clip_on=False,
        **kw,
    )


def center(x, y, msg, *args, **kw):
    text(x, y, msg, *args, align="center", **kw)


def right(x, y, msg, *args, **kw):
    text(x, y, msg, *args, align="right", **kw)


def line(x, y, x2, y2, c=light, lw=0.6, style="-", zorder=1):
    ax.add_line(
        Line2D(
            [x, x2],
            [y, y2],
            color=c,
            lw=lw,
            ls=style,
            solid_capstyle="round",
            zorder=zorder,
        )
    )


def box(x, y, w, h, col, edge="none", lw=0.5, zorder=0):
    ax.add_patch(
        Rectangle((x, y), w, h, edgecolor=edge, facecolor=col, lw=lw, zorder=zorder)
    )


def dot(x, y, r, col, edge="none", lw=0.7, zorder=3):
    ax.add_patch(Circle((x, y), r, facecolor=col, edgecolor=edge, lw=lw, zorder=zorder))


def diamond(x, y, r, c):
    ax.add_patch(
        Polygon(
            [[x - r, y], [x, y - r], [x + r, y], [x, y + r]],
            facecolor=c,
            edgecolor="none",
            zorder=3,
        )
    )


def head(x, y, letter, title, c=sea, size=12.3):
    text(x, y, letter, 14.3, c, True)
    text(x + 20, y, title, size, ink, True)


def signed(x, dec=1):
    if abs(x) < 0.5 * 10 ** (-dec):
        return "0" if not x else "≈0"
    return ("+" if x > 0 else "−") + f"{abs(x):.{dec}f}"


def tint(col, w, bg="#FFFFFF"):
    return mpl.colors.to_hex(
        np.add(
            np.multiply(mpl.colors.to_rgb(col), w),
            np.multiply(mpl.colors.to_rgb(bg), 1 - w),
        )
    )


def save(name):
    f.canvas.draw()
    re = f.canvas.get_renderer()
    for label in ax.texts:
        bounds = label.get_window_extent(re).transformed(ax.transData.inverted())
        if (
            bounds.x0 < 0
            or bounds.x1 > W
            or min(bounds.y0, bounds.y1) < 0
            or max(bounds.y0, bounds.y1) > H
        ):
            raise ValueError(f"Text outside {name}: {label.get_text()}")
    for ext, meta in [
        ("pdf", {"CreationDate": None, "ModDate": None}),
        ("svg", {"Date": None}),
        ("png", {}),
    ]:
        f.savefig(
            args.output / (name + "." + ext),
            dpi=600 if ext == "png" else 120,
            metadata=meta,
        )
    plt.close(f)


indigo = "#2B4789"
orange = "#AB411E"
green = "#007559"
slate = "#455E76"


def label_color(bg):
    # Choose the text with greater contrast using linear-light luminance.
    def luminance(color):
        a = np.array(mpl.colors.to_rgb(color))
        return np.dot(
            np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4),
            [0.2126, 0.7152, 0.0722],
        )

    level = luminance(bg)
    if 1.05 / (level + 0.05) >= 4.5:
        return white
    return ink if (level + 0.05) / (luminance(ink) + 0.05) >= 4.5 else "#000000"


def point_label(group, score, label, row):
    if group == ("HTAPP", "MCF7") and score == "Latency":
        count, total = int(row.target_calls), int(row.decisions_per_group)
        return f"{label}  {count}/{total} ({100*count/total:.2f}%)"
    return label


def render():
    page()
    head(8, 15, "A", "TRADITIOM classification at 50% background RNA", indigo)
    text(
        28,
        34,
        "Settings meeting both criteria after marker adjustment, with an 80% target floor",
        9.8,
        grey,
    )
    for j, v in enumerate(caps):
        xx = 204 + 119 * j
        center(xx, 59, f"{v:.0%} ceiling", 10.1, ink, True)
        for i, r in enumerate(recipes):
            y = 81 + 23 * i
            if j == 0:
                text(16, y, r + " lineage shares", 10.25, ink, True)
            n = counts(r)[j]
            for a in range(4):
                dot(xx - 37 + a * 14, y, 5.4, indigo if a < n else "#E2E9F3")
            text(xx + 20, y, f"{n} / 4", 10, ink, True)
    text(
        16,
        127,
        "At every comparator ceiling, raw scores met both criteria in 0/4 settings and known fractions in 4/4.",
        9.45,
        grey,
    )
    line(8, 143, 512, 143)
    head(8, 162, "B", "Change in ordering by background RNA fraction", indigo)
    text(
        28,
        181,
        "Adjusted minus raw probability of correct ordering in percentage points",
        9.8,
        grey,
    )
    text(11, 207, "Target (%)", 9.5, ink, True)
    center(287, 207, "Comparator background RNA (%)", 10, ink, True)
    xs = [119 + 112 * k for k in range(4)]
    for k, group in enumerate(groups):
        xx = xs[k]
        center(xx, 228, "  ·  ".join(group), 10, ink, True)

    def cmap(v):
        return (
            tint(orange, min(1, -v / 20), "#F6F7FA")
            if v < 0
            else tint(indigo, min(1, v / 90), "#F6F7FA")
        )

    for j, r in enumerate(recipes):
        yy = 264 + j * 139
        text(11, yy - 17, r, 9.8, indigo, True)
        for i, v in enumerate(fractions):
            right(58, yy + 4 + 26 * i, v, 9.5, grey)
        for k, group in enumerate(groups):
            m = pairs(group, r)
            for a in range(3):
                for b in range(3):
                    xx = xs[k] + (b - 1) * 35
                    if a == 0:
                        center(xx, yy - 17, fractions[b], 9.25, grey)
                    y = yy + 4 + a * 26
                    v = m[a, b]
                    box(xx - 16.9, y - 12.4, 33.8, 24.8, cmap(v))
                    center(
                        xx,
                        y,
                        signed(v),
                        9.4,
                        label_color(cmap(v)),
                        v >= 50,
                    )
            row = h.loc[group + (r,)]
            center(xs[k], yy + 79, signed(row.change * 100, 2), 10.2, ink, True)
            center(
                xs[k],
                yy + 93,
                f"[{signed(row.lo*100)}, {signed(row.hi*100)}]",
                9.15,
                grey,
            )
        right(58, yy + 79, "Pooled", 9.4, ink, True)
        right(58, yy + 93, "95% CI", 9.1, grey)
        if j == 0:
            line(10, 370, 509, 370)
    for x in range(220):
        v = (x - 40) * 0.5
        box(145 + x, 525, 1.05, 6, cmap(v))
    for v in [-20, 0, 30, 60, 90]:
        center(185 + v * 2, 542, signed(v, 0), 8.9, grey)
    right(134, 528, "Lower ordering", 9.5, orange, True)
    text(378, 528, "Higher ordering", 9.5, indigo, True)
    center(
        260,
        562,
        "Colour limits are −20 and +90 points. The symbol ≈0 indicates a nonzero value rounded to zero.",
        9.35,
        grey,
    )
    # S103 reports all omissions. Count settings with a positive retained mean.
    subset = influence.query("omitted_target_pct==20 and omitted_comparator_pct==80")
    assert len(subset) == 8
    before = int((subset.pooled_change_pp > 0).sum())
    after = int((subset.retained_change_pp > 0).sum())
    center(
        260,
        514,
        f"Ordering improved in {before}/8 settings overall and {after}/8 without the 20% target and 80% comparator pair.",
        9.35,
        ink,
        True,
    )
    save("S11")
    page()
    head(8, 15, "A", "High calls at 50% background RNA", indigo)
    text(
        28,
        34,
        "Each point represents one score after marker adjustment with equal lineage shares.",
        9.9,
        grey,
    )
    diamond(33, 54, 4.3, green)
    text(44, 54, "Both met by estimate", 9.7, green, True)
    dot(158, 54, 3.4, white, slate, 1.45)
    text(168, 54, "One or both missed", 9.7, slate, True)
    text(292, 54, "Comparator ≤5% and target ≥80%", 9.55, ink, True)
    # Label coordinates relative to the top left of each plot
    lab = [
        [(99, 54), (86, 73), (41, 99), (134, 18), (56, 5)],
        [(69, 76), (108, 51), (55, 109), (31, 3), (43, 20)],
        [(108, 49), (64, 13), (12, 69), (183, 29), (100, 7)],
        [(77, 53), (133, 24), (18, 83), (76, 3), (28, 15)],
    ]
    for k, group in enumerate(groups):
        x0 = 46 + (k % 2) * 252
        y0 = 99 + (k // 2) * 173
        X = lambda v: x0 + 193 * np.sqrt(v / 65)
        Y = lambda v: y0 + (100 - v) * 1.99
        text(x0 - 5, y0 - 21, "  ·  ".join(group), 11.7, indigo, True)
        box(x0, Y(100), X(5) - x0, Y(80) - y0, "#D7F1E6")
        for v in [0, 5, 15, 30, 60]:
            x = X(v)
            line(
                x,
                y0,
                x,
                Y(40),
                green if v == 5 else light,
                0.85 if v == 5 else 0.5,
                "--" if v == 5 else "-",
            )
            center(x, Y(40) + 10, v, 8.9, grey if v != 5 else green, v == 5)
        for v in [40, 60, 80, 100]:
            y = Y(v)
            line(
                x0,
                y,
                X(65),
                y,
                green if v == 80 else light,
                0.85 if v == 80 else 0.5,
                "--" if v == 80 else "-",
            )
            right(x0 - 8, y, v, 8.9, grey if v != 80 else green, v == 80)
        center(x0 - 34, y0 + 60, "Target (%)", 9.7, ink, True, rotation=90)
        for s in range(5):
            a = rate(k, s)
            x = X(a.zero * 100)
            y = Y(a.full * 100)
            tx, ty = lab[k][s]
            xx = x0 + tx
            yy = y0 + ty
            c = green if a.passes else slate
            label = point_label(group, scores[s], names[s], a)
            side = "right" if xx < x else "left"
            line(x, y, xx + (2 if side == "right" else -2), yy, c, 0.7, zorder=2)
            if a.passes:
                diamond(x, y, 4.35, green)
            else:
                dot(x, y, 3.2, white, slate, 1.35)
            text(
                xx,
                yy,
                label,
                9.15,
                c,
                True,
                side,
                bbox=dict(fc=white, ec="none", pad=0.6, alpha=0.93),
            )
    center(
        260, 424, "Comparator high calls (%) on a square root scale", 10.1, ink, True
    )
    line(7, 441, 513, 441)
    head(8, 457, "B", "Ordering and displacement across four settings", indigo)
    text(10, 475, "Ranges across settings", 9.3, grey)
    for j, lab in enumerate(
        [
            "Raw ordering (%)",
            "Adjusted ordering (%)",
            "Shift reduction",
            "Both outcomes*",
        ]
    ):
        text(10, 495 + 17 * j, lab, 9.45, indigo if j == 1 else ink, j == 1)
    line(9, 484, 510, 484)
    for i, lab0 in enumerate(names):
        x = 151 + i * 81
        center(x, 475, lab0, 9.75, ink, True)
        a = joint.xs(scores[i], level="score")
        assert len(a) == 4
        for group in groups:
            row = a.loc[group]
            np.testing.assert_allclose(
                [row.raw_order_pct, row.adjusted_order_pct, row.shift_reduction],
                [
                    100 * g.loc[group + (scores[i], "raw")].pooled,
                    100 * g.loc[group + (scores[i], "adjusted")].pooled,
                    z.loc[group + (scores[i],)].shift_reduction,
                ],
                atol=1e-9,
            )
        for j, v in enumerate([a.raw_order_pct, a.adjusted_order_pct]):
            msg = (
                f"{v.min():.2f}–{v.max():.2f}"
                if v.min() != v.max()
                else f"{v.min():.2f}"
            )
            center(x, 495 + 17 * j, msg, 9.5, indigo if j else ink, j == 1)
        b = a.shift_reduction
        center(x, 529, signed(b.min(), 3) + " to " + signed(b.max(), 3), 9.2, ink)
        center(
            x,
            546,
            f"{int(a.smaller_shift_and_lower_ordering.sum())}/4",
            9.7,
            indigo,
            True,
        )
    center(
        260,
        564,
        f"* Smaller median absolute shift and lower ordering in the same setting ({int(joint.smaller_shift_and_lower_ordering.sum())}/20 overall).",
        9.45,
        grey,
    )
    save("S12")


if __name__ == "__main__":
    render()
