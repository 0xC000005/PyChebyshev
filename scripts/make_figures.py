"""Draw the figures in the documentation of both libraries, in a light and a dark version.

Every number in them is computed here. Needs matplotlib and Inter-Regular.otf from https://rsms.me/inter:
    python scripts/make_figures.py path/to/Inter-Regular.otf docs/images
"""

import itertools
import math
import sys
from functools import cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import fontManager
from matplotlib.patches import Arc, Rectangle

from pychebyshev import ChebyshevApproximation, ChebyshevSpline, ChebyshevTT

THEMES = {
    "light": {"ink": "#22262b", "soft": "#6a717b", "line": "#d5d9de", "accent": "#9b2335", "wash": "#f5e3e6", "back": "white"},
    "dark": {"ink": "#e4e6ea", "soft": "#a0a7b1", "line": "#454b55", "accent": "#f2899a", "wash": "#4b2a32", "back": "#1e2129"},
}
plt.rcParams.update({
    "font.family": "Inter", "font.size": 12.5, "mathtext.fontset": "stix", "svg.hashsalt": "figures",
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.9, "axes.titlesize": 12.5,
    "axes.titlepad": 10, "lines.linewidth": 2, "lines.solid_capstyle": "round", "savefig.transparent": True, "axes.facecolor": "none",
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 6, "ytick.major.pad": 6,
})
X = np.linspace(-1, 1, 401)


def fit(f, n, domain=(-1, 1)):
    return ChebyshevApproximation(lambda p: f(p[0]), [domain], [n]).build()


def nodes(n, lo=-1, hi=1):
    return ChebyshevApproximation.nodes([[lo, hi]], [n])["nodes_per_dim"][0]


def dots(ax, x, y, c, hollow=False, **kw):
    """Round markers with a thin gap around them, so that they stay readable on top of a line."""
    ax.plot(x, y, "o", ms=kw.pop("ms", 7), mfc=c["back"] if hollow else kw.get("color", c["ink"]),
            mec=kw.get("color", c["ink"]) if hollow else c["back"], mew=1.6 if hollow else 1.2, zorder=5, clip_on=False)


def bare(ax):
    ax.set_axis_off()
    ax.set_aspect("equal")


def chebyshev_nodes(c):
    fig, ax = plt.subplots(figsize=(6, 3.4))
    bare(ax)
    angle = (2 * np.arange(6) + 1) * np.pi / 12
    x, y = np.cos(angle), np.sin(angle)
    t = np.linspace(0, np.pi, 200)
    ax.plot(np.cos(t), np.sin(t), color=c["ink"], lw=1.4)
    ax.plot([-1.08, 1.08], [0, 0], color=c["ink"], lw=1.1)
    for a, b in zip(x, y):
        ax.plot([0, a], [0, b], color=c["line"], lw=1)
        ax.plot([a, a], [0, b], color=c["soft"], lw=1, ls=(0, (3, 3)))
    for i, j in ((5, 4), (3, 2)):
        ax.add_patch(Arc((0, 0), 0.62, 0.62, theta1=np.degrees(angle[j]), theta2=np.degrees(angle[i]), color=c["accent"], lw=1.6))
        m = (angle[i] + angle[j]) / 2
        ax.text(0.43 * np.cos(m), 0.43 * np.sin(m), "30°", color=c["accent"], ha="center", va="center")
        ax.annotate("", (x[i], -0.13), (x[j], -0.13), arrowprops={"arrowstyle": "|-|,widthA=.25,widthB=.25", "color": c["accent"], "lw": 1.3, "shrinkA": 0, "shrinkB": 0})
        ax.text((x[i] + x[j]) / 2, -0.19, f"{x[j] - x[i]:.2f}", color=c["accent"], ha="center", va="top")
    dots(ax, x, y, c, hollow=True)
    dots(ax, x, 0 * x, c)
    for v in (-1, 1):
        ax.text(1.16 * v, 0, f"{v}".replace("-", "−"), ha="center", va="center", color=c["soft"])
    ax.set(xlim=(-1.25, 1.25), ylim=(-0.34, 1.06))
    return fig


def convergence(c):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ns = np.arange(4, 61, 2)
    for f, name, colour, at in (
        (np.abs, "|x|", c["accent"], (60, 5e-3)),
        (lambda x: 1 / (1 + 25 * x * x), "1 / (1 + 25x²)", c["ink"], (60, 1.5e-6)),
        (np.exp, "exp(x)", c["soft"], (20, 1e-14)),
    ):
        x = np.linspace(-1, 1, 4001)
        ax.semilogy(ns, [np.abs(fit(f, n).eval_batch(x[:, None]) - f(x)).max() for n in ns], color=colour)
        ax.text(*at, name, color=colour, ha="right" if at[0] == 60 else "left", va="top" if at[0] == 60 else "bottom")
    ax.set(xlabel="nodes", xlim=(3, 61), ylim=(2e-16, 8), yticks=[1, 1e-5, 1e-10, 1e-15])
    ax.set_title("largest error", loc="left", color=c["ink"])
    ax.minorticks_off()
    ax.grid(axis="y", color=c["line"], lw=0.8)
    return fig


def aliasing(c):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    f = lambda x: 4 * x**3 - 3 * x
    n3 = nodes(3)
    ax.fill_between(X, f(X), fit(f, 3).eval_batch(X[:, None]), color=c["wash"], lw=0)
    ax.plot(X, f(X), color=c["ink"])
    ax.plot(X, fit(f, 3).eval_batch(X[:, None]), color=c["accent"])
    dots(ax, n3, f(n3), c, color=c["accent"], ms=8)
    ax.text(-0.72, 1.06, "the function", color=c["ink"], va="bottom", ha="center")
    ax.text(0.42, 0.07, "the model", color=c["accent"], va="bottom", ha="center")
    ax.set(xlim=(-1.02, 1.02), ylim=(-1.1, 1.25), xticks=[-1, 0, 1], yticks=[-1, 0, 1])
    return fig


def derivative_error(c):
    f = lambda x: 1 / (1 + 25 * x * x)
    d1 = lambda x: -50 * x / (1 + 25 * x * x) ** 2
    d2 = lambda x: (3750 * x * x - 50) / (1 + 25 * x * x) ** 3
    m = fit(f, 40)
    fig, axes = plt.subplots(3, 1, figsize=(6, 3.9), sharex=True, gridspec_kw={"hspace": 0.35})
    for k, (ax, g, name) in enumerate(zip(axes, (f, d1, d2), ("Value", "First derivative", "Second derivative"))):
        e = m.eval_batch(X[:, None], [k]) - g(X)
        top = np.abs(e).max()
        ax.axhline(0, color=c["line"], lw=0.9)
        ax.plot(X, e / top, color=c["accent"] if k == 2 else c["ink"], lw=1.4)
        ax.set_axis_off()
        ax.text(-1.06, 0, name, ha="right", va="center", color=c["ink"])
        ax.text(1.06, 0, f"{top:.1g}" if top < 10 else f"{top:.0f}", ha="left", va="center", color=c["accent"] if k == 2 else c["ink"], fontsize=14)
        ax.set(ylim=(-1.12, 1.12), xlim=(-1, 1))
    axes[0].text(1.06, 1.7, "largest error", ha="left", va="center", color=c["soft"], fontsize=11.5)
    fig.subplots_adjust(left=0.27, right=0.82)
    return fig


def kink(c):
    fig, axes = plt.subplots(1, 2, figsize=(6, 3.1), sharey=True)
    one = fit(np.abs, 6)
    two = ChebyshevSpline(lambda p: abs(p[0]), [[-1, 1]], [3], knots=[[0.0]]).build()
    for ax, model, x, title in zip(axes, (one, two), (nodes(6), np.r_[nodes(3, -1, 0), nodes(3, 0, 1)]), ("One polynomial", "Split at the kink")):
        ax.plot([-1, 0, 1], [1, 0, 1], color=c["soft"], lw=1.3, ls=(0, (3, 3)))
        y = model.eval_batch(X[:, None])
        ax.plot(X, y, color=c["accent"] if model is one else c["ink"])
        dots(ax, x, np.abs(x), c, color=c["accent"] if model is one else c["ink"])
        ax.set_title(title, color=c["ink"])
        ax.set(xlim=(-1.05, 1.05), ylim=(-0.03, 1.08), xticks=[-1, 0, 1], yticks=[0, 1])
    e = one.eval([0.0])
    axes[0].annotate(f"off by {e:.2f}", (0, e), (0, e + 0.58), ha="center", color=c["accent"], arrowprops={"arrowstyle": "-", "color": c["accent"], "lw": 1})
    fig.subplots_adjust(wspace=0.16)
    return fig


def moving_kink(c):
    fig, axes = plt.subplots(1, 2, figsize=(6, 3.2), sharey=True)
    k = np.linspace(80, 120, 200)
    axes[0].fill_betweenx(k, 80, k, color=c["wash"], lw=0)
    axes[0].plot([80, 120], [80, 120], color=c["accent"], lw=2.4)
    axes[0].axvline(100, color=c["soft"], ls=(0, (3, 3)), lw=1.3)
    axes[0].text(101.5, 82.5, "a knot here\nmisses it", color=c["soft"], fontsize=11.5, va="bottom")
    axes[1].fill_betweenx(k, 0.8, 1, color=c["wash"], lw=0)
    axes[1].axvline(1, color=c["accent"], lw=2.4)
    axes[1].text(1.015, 82.5, "one knot\nis enough", color=c["accent"], fontsize=11.5, va="bottom")
    for ax, t, lim, lab in zip(axes, ("Inputs S and K", "Inputs S / K and K"), ((80, 120), (0.8, 1.2)), ("spot S", "S / K")):
        ax.set_title(t, color=c["ink"])
        ax.set(xlim=lim, ylim=(80, 120), xticks=[lim[0], sum(lim) / 2, lim[1]], yticks=[80, 100, 120], xlabel=lab)
    axes[1].set_xticklabels(["0.8", "1", "1.2"])
    axes[0].set_ylabel("strike K")
    fig.subplots_adjust(wspace=0.3)
    return fig


def slider_gap(c):
    fig, ax = plt.subplots(figsize=(6, 3.4))
    bare(ax)
    g = nodes(7)
    ax.add_patch(Rectangle((-1, -1), 2, 2, fill=False, ec=c["line"], lw=1))
    ax.add_patch(Rectangle((0, 0), 0.75, 0.5, fc=c["wash"], ec=c["accent"], lw=1.2, ls=(0, (3, 3))))
    for a, b in ((g, 0 * g), (0 * g, g)):
        ax.plot([-1, 1] if a is g else [0, 0], [0, 0] if a is g else [-1, 1], color=c["ink"], lw=1.3)
        dots(ax, a, b, c)
    dots(ax, [0], [0], c, hollow=True, ms=9)
    dots(ax, [0.75], [0.5], c, color=c["accent"], ms=9)
    ax.text(0.375, 0.25, "$xy$", color=c["accent"], ha="center", va="center", fontsize=17)
    ax.text(1.07, 0, "$x$", va="center", fontsize=16, color=c["ink"])
    ax.text(0, 1.07, "$y$", ha="center", fontsize=16, color=c["ink"])
    rows = [("pivot", 1, "ink"), ("move x", 0.75, "ink"), ("move y", 0.5, "ink"), ("slider", 2.25, "ink"), ("missing", 0.375, "accent"), ("exact", 2.625, "ink")]
    for i, (name, v, col) in enumerate(rows):
        y = 0.86 - 0.3 * i - 0.1 * (i > 2) - 0.1 * (i > 4)
        sign = "+ " if name in ("move x", "move y", "missing") else ""
        ax.text(1.55, y, name, color=c[col], va="center")
        ax.text(3.0, y, f"{sign}{v:.3f}", color=c[col], va="center", ha="right")
        if name in ("slider", "exact"):
            ax.plot([1.55, 3.0], [y + 0.2] * 2, color=c["line"], lw=1)
    ax.set(xlim=(-1.08, 3.05), ylim=(-1.08, 1.2))
    return fig


def tt_order(c):
    fig, ax = plt.subplots(figsize=(6, 3.1))
    bare(ax)
    for row, (order, name) in enumerate((("xyzw", "partners next to each other"), ("xzyw", "partners apart"))):
        at = {v: i for i, v in enumerate(order)}
        model = ChebyshevTT(lambda p, at=at: (1 + p[at["x"]] * p[at["y"]]) * (1 + p[at["z"]] * p[at["w"]]), [[-1, 1]] * 4, [8] * 4, max_rank=8, tolerance=1e-12).build()
        r = model.tt_ranks
        y = -2.1 * row
        col = c["accent"] if row else c["ink"]
        for i in range(3):
            for s in np.linspace(-0.07 * (r[i + 1] - 1), 0.07 * (r[i + 1] - 1), r[i + 1]):
                ax.plot([1.7 * i + 0.42, 1.7 * i + 1.28], [y + s] * 2, color=col if i == 1 else c["soft"], lw=1.5)
            ax.text(1.7 * i + 0.85, y + 0.36, f"{r[i + 1]}", ha="center", color=col if i == 1 else c["soft"])
        for i, v in enumerate(order):
            ax.add_patch(Rectangle((1.7 * i - 0.42, y - 0.42), 0.84, 0.84, fc=c["wash"] if v in "xy" else "none", ec=c["ink"], lw=1.2))
            ax.text(1.7 * i, y - 0.02, f"${v}$", ha="center", va="center", fontsize=18, color=c["ink"])
        ax.text(-0.42, y + 0.72, name, color=c["ink"])
        ax.text(5.52, y + 0.72, f"{sum(a * 8 * b for a, b in itertools.pairwise(r))} numbers", color=col, ha="right")
    ax.set(xlim=(-0.5, 5.6), ylim=(-2.6, 1.1))
    return fig


def sobol(c):
    s = ChebyshevApproximation(lambda p: p[0] * p[1] + 0.5 * p[2], [[-1, 1]] * 3, [4] * 3).build().sobol_indices()
    fig, ax = plt.subplots(figsize=(6, 2.7))
    for i, v in enumerate("xyz"):
        a, b = s["first_order"][i], s["total_order"][i]
        ax.barh(-i, b - a, left=a, height=0.42, color=c["accent"])
        ax.barh(-i, a, height=0.42, color=c["ink"])
        ax.text(-0.03, -i, f"${v}$", ha="right", va="center", fontsize=17, color=c["ink"])
        ax.text(b + 0.015, -i, f"{b:.2f}", va="center", color=c["ink"])
    ax.text(0, 0.72, "on its own", color=c["ink"], va="center")
    ax.text(0.25, 0.72, "together with another input", color=c["accent"], va="center")
    ax.set_axis_off()
    ax.set(xlim=(-0.08, 0.82), ylim=(-2.35, 1))
    return fig


def integrate_out(c):
    m = ChebyshevApproximation(lambda p: p[0] ** 2 + p[1], [[0, 2], [0, 2]], [4, 4]).build()
    area = m.integrate(dims=[1])
    fig, axes = plt.subplots(1, 2, figsize=(6, 3.1))
    y = np.linspace(0, 2, 50)
    for x, col in ((0.5, "ink"), (1.5, "accent")):
        v = m.eval_batch(np.c_[np.full(50, x), y])
        axes[0].plot(y, v, color=c[col])
        if x == 1.5:
            axes[0].fill_between(y, v, color=c["wash"], lw=0)
        axes[0].text(1.95, v[-1] + 0.15, f"x = {x}", color=c[col], ha="right", va="bottom")
        axes[1].plot([x, x], [0, area.eval([x])], color=c[col], lw=1.2, ls=(0, (3, 3)))
        dots(axes[1], [x], [area.eval([x])], c, color=c[col], ms=8)
        axes[1].text(x - 0.07, area.eval([x]) + 0.25, f"{area.eval([x]):.1f}", color=c[col], ha="right")
    axes[0].text(0.62, 1.75, "area 6.5", color=c["accent"], ha="center")
    axes[1].plot(y, area.eval_batch(y[:, None]), color=c["ink"], zorder=1)
    axes[0].set_title("Model of x and y", color=c["ink"])
    axes[1].set_title("Area, a model of x", color=c["ink"])
    axes[0].set(xlim=(0, 2), ylim=(0, 5), xticks=[0, 1, 2], yticks=[0, 2, 4], xlabel="y")
    axes[1].set(xlim=(0, 2), ylim=(0, 10.5), xticks=[0, 1, 2], yticks=[0, 5, 10], xlabel="x")
    fig.subplots_adjust(wspace=0.25)
    return fig


def grid_order(c):
    fig, ax = plt.subplots(figsize=(6, 2.5))
    xs, ys = np.arange(3), np.array([0, -1])
    pts = [(x, y) for y in ys for x in xs]
    ax.plot(*zip(*pts), color=c["accent"], lw=1.4, zorder=1)
    for i, (x, y) in enumerate(pts):
        ax.plot(x, y, "o", ms=27, mfc=c["back"], mec=c["ink"], mew=1.2)
        ax.text(x, y - 0.01, i, ha="center", va="center", color=c["ink"], fontsize=14)
    for x in xs:
        ax.text(x, 0.5, f"$y_{x}$", ha="center", fontsize=16, color=c["ink"])
    for i, y in enumerate(ys):
        ax.text(-0.55, y, f"$x_{i}$", ha="center", va="center", fontsize=16, color=c["ink"])
    ax.set_axis_off()
    ax.set(xlim=(-1.4, 3), ylim=(-1.4, 0.8))
    return fig


def bernstein(c):
    fig, ax = plt.subplots(figsize=(6, 2.5))
    bare(ax)
    rho = 0.2 + math.sqrt(1.04)
    t = np.linspace(0, 2 * np.pi, 300)
    a, b = (rho + 1 / rho) / 2, (rho - 1 / rho) / 2
    ax.fill(a * np.cos(t), b * np.sin(t), color=c["wash"], lw=0)
    ax.plot(a * np.cos(t), b * np.sin(t), color=c["accent"], lw=1.4)
    ax.plot([-1.2, 1.2], [0, 0], color=c["line"], lw=1)
    ax.plot([0, 0], [-0.42, 0.42], color=c["line"], lw=1)
    ax.plot([-1, 1], [0, 0], color=c["ink"], lw=2.6)
    for s in (1, -1):
        ax.plot(0, 0.2 * s, "x", ms=9, mew=2.2, color=c["accent"])
        ax.text(0.06, 0.29 * s, ("" if s > 0 else "−") + "0.2i", color=c["accent"], va="center")
        ax.text(s * 1.1, -0.09, f"{s}".replace("-", "−"), ha="center", va="center", color=c["ink"])
    ax.set(xlim=(-1.25, 1.25), ylim=(-0.45, 0.45))
    return fig


def grid_cost(c):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    d = np.arange(1, 13)
    ax.semilogy(d, 11.0**d, color=c["accent"])
    ax.semilogy(d[1::2], 121 * d[1::2] / 2 + 1, color=c["soft"])
    ax.semilogy(d, [11 if k == 1 else 2 * 11 * 5 + (k - 2) * 11 * 25 for k in d], color=c["ink"])
    ax.text(6.1, 11.0**7, "full grid", color=c["accent"], ha="right")
    ax.text(12, 6e3, "tensor train of rank 5", color=c["ink"], ha="right", va="bottom")
    ax.text(12, 2.6e2, "slider, inputs in pairs", color=c["soft"], ha="right", va="top")
    ax.set_title("numbers stored", loc="left", color=c["ink"])
    ax.set(xlabel="inputs, 11 nodes each", xlim=(1, 12.1), ylim=(8, 3e12), xticks=[1, 3, 6, 9, 12])
    ax.set_yticks([1e1, 1e3, 1e6, 1e9, 1e12], ["10", "thousand", "million", "billion", "trillion"])
    ax.minorticks_off()
    ax.grid(axis="y", color=c["line"], lw=0.8)
    return fig


@cache
def put_today():
    """Value of waiting and exercise boundary at the first date of the put in the case study, in log spot."""
    strike, rate, vol, dates = 100.0, 0.05, 0.2, 73
    dt = 1 / dates
    z, w = np.polynomial.legendre.leggauss(32)
    lo, hi, df = math.log(40), math.log(250), math.exp(-rate * dt)
    x = nodes(161, lo, hi)
    value, cut = None, math.log(strike)
    sd, drift = vol * math.sqrt(dt), (rate - vol**2 / 2) * dt
    for step in range(dates):
        def expect(s, cut=cut, value=value):
            mid = np.clip((cut - s - drift) / sd, -8, 8)
            total = np.zeros_like(s)
            for a, b in ((-8 * np.ones_like(s), mid), (mid, 8 * np.ones_like(s))):
                zz = ((a + b)[:, None] + (b - a)[:, None] * z) / 2
                nxt = np.clip(s[:, None] + drift + sd * zz, lo, hi)
                pay = strike - np.exp(nxt)
                val = np.maximum(pay, 0) if value is None else np.where(nxt < cut, pay, value.eval_batch(nxt.ravel()[:, None]).reshape(nxt.shape))
                total += (val * np.exp(-zz**2 / 2) * w).sum(1) * (b - a) / 2
            return df * total / math.sqrt(2 * math.pi)
        new = ChebyshevApproximation.from_values(expect(x), [[lo, hi]])
        gap = lambda s, new=new: new.eval([s]) - (strike - math.exp(s))
        a, b = math.log(70), math.log(100)
        for _ in range(60):
            a, b = (a, (a + b) / 2) if gap((a + b) / 2) > 0 else ((a + b) / 2, b)
        value, cut = new, a
    return value, math.exp(cut)


def american_boundary(c):
    value, cut = put_today()
    s = np.linspace(70, 110, 400)
    wait, pay = value.eval_batch(np.log(s)[:, None]), np.maximum(100 - s, 0)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.axvspan(70, cut, color=c["wash"], lw=0)
    ax.plot(s, pay, color=c["accent"])
    ax.plot(s, wait, color=c["ink"])
    dots(ax, [cut], [100 - cut], c, color=c["accent"], ms=9)
    ax.annotate(f"boundary {cut:.2f}", (cut, 100 - cut), (cut + 3, 100 - cut + 4), color=c["ink"], arrowprops={"arrowstyle": "-", "color": c["soft"], "lw": 1})
    ax.text(76, 4, "exercise", color=c["accent"], ha="center")
    ax.text(95, 11.5, "value of waiting", color=c["ink"])
    ax.text(91.2, 4, "payoff", color=c["accent"], ha="right")
    ax.set(xlim=(70, 110), ylim=(0, 31), xticks=[70, 80, 90, 100, 110], yticks=[0, 10, 20, 30], xlabel="spot")
    return fig


FIGURES = [chebyshev_nodes, convergence, aliasing, derivative_error, kink, moving_kink, slider_gap, tt_order, sobol,
           integrate_out, grid_order, bernstein, grid_cost, american_boundary]

if __name__ == "__main__":
    fontManager.addfont(sys.argv[1])
    out, only = Path(sys.argv[2]), sys.argv[3:]
    for theme, c in THEMES.items():
        plt.rcParams.update({k: c["ink"] for k in ("text.color", "axes.labelcolor", "xtick.color", "ytick.color")})
        plt.rcParams["axes.edgecolor"] = c["soft"]
        for draw in FIGURES:
            if only and draw.__name__ not in only:
                continue
            fig = draw(c)
            name = draw.__name__.replace("_", "-")
            fig.savefig(out / f"{name}-{theme}.svg", bbox_inches="tight", pad_inches=0.06, metadata={"Date": None})
            plt.close(fig)
