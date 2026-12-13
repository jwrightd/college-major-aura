"""Figures for the write-up.

    python -m aura.plots                  # writes figures/*.png
    python -m aura.plots --preview DIR    # also writes small copies to DIR

Every figure has a table twin in results/ (the CSV or JSON it is drawn from).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter

from aura import FIGURES, RESULTS
from aura.bt import online_elo
from aura.data import load_majors
from aura.ingest import load_matches

# Palette: validated categorical slots, light surface.
SURFACE = "#ffffff"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
MUTED = "#c4c4c4"  # de-emphasised marks
BLUE = "#257de0"
BLUE_LIGHT = "#9dc8f7"
ORANGE = "#f47230"
AQUA = "#00b894"
YELLOW = "#f2a600"
RED = "#ec4647"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 9.5,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.facecolor": SURFACE,
        "figure.facecolor": SURFACE,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "savefig.dpi": 200,
    }
)


def header(fig, title: str, subtitle: str = "", lines: int = 1) -> None:
    """Left-aligned title and subtitle in a band reserved above the axes."""
    h = fig.get_figheight()
    band = (0.50 + 0.21 * lines) if subtitle else 0.42
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - band / h))
    fig.text(0.012, 1 - 0.10 / h, title, ha="left", va="top", fontsize=13.5, fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.012, 1 - 0.40 / h, subtitle, ha="left", va="top", fontsize=9.5, color=INK2, linespacing=1.35)


def place_labels(ax, xs, ys, labels, fontsize: float = 8.5, pad: float = 6.0, avoid=(), avoid_xy=None) -> None:
    """Greedy direct labels. Each label tries eight positions close to its point,
    then eight further out (drawn with a thin leader), and keeps the clearest.

    avoid: text artists already on the axes that labels must not cover.
    avoid_xy: extra data points to keep clear, such as samples along a line.
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axbox = ax.get_window_extent(renderer)
    pts = ax.transData.transform(np.column_stack([xs, ys]))
    extra = ax.transData.transform(np.asarray(avoid_xy)) if avoid_xy is not None else np.empty((0, 2))
    placed = [a.get_window_extent(renderer).expanded(1.05, 1.3) for a in avoid]
    compass = [(1, 0, "left", "center"), (-1, 0, "right", "center"), (0, 1, "center", "bottom"), (0, -1, "center", "top"),
               (1, 1, "left", "bottom"), (-1, 1, "right", "bottom"), (1, -1, "left", "top"), (-1, -1, "right", "top")]  # fmt: skip
    candidates = [(sx * pad * m, sy * pad * m, ha, va, m > 1) for m in (1, 3.2) for sx, sy, ha, va in compass]

    def draw(x, y, label, dx, dy, ha, va, leader):
        arrow = dict(arrowstyle="-", color=AXIS, lw=0.7, shrinkA=1, shrinkB=4) if leader else None
        t = ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=fontsize, color=INK, zorder=6, arrowprops=arrow)
        t.set_in_layout(False)
        return t

    # Most crowded points first, while there is still room around them.
    crowd = [(np.hypot(*(pts - p).T) < 70).sum() for p in pts]
    for i in np.argsort(crowd)[::-1]:
        x, y, label = xs[i], ys[i], labels[i]
        best = None
        for dx, dy, ha, va, leader in candidates:
            t = draw(x, y, label, dx, dy, ha, va, False)
            bb = t.get_window_extent(renderer)
            t.remove()
            cost = 3 * sum(bb.overlaps(q) for q in placed)
            cost += sum(bb.contains(px, py) for j, (px, py) in enumerate(pts) if j != i)
            cost += sum(bb.contains(px, py) for px, py in extra)
            inside = axbox.x0 <= bb.x0 and bb.x1 <= axbox.x1 and axbox.y0 <= bb.y0 and bb.y1 <= axbox.y1
            cost += (0 if inside else 6) + (0.5 if leader else 0)
            if best is None or cost < best[0]:
                best = (cost, dx, dy, ha, va, leader)
            if cost == 0:
                break
        t = draw(x, y, label, *best[1:])
        placed.append(t.get_window_extent(renderer))


def dots(ax, x, y, color, size=44, ring=1.2, z=3, **kw):
    return ax.scatter(x, y, s=size, color=color, edgecolor=SURFACE, linewidth=ring, zorder=z, **kw)


def reference_line(ax, xs, ys, label, where="end", dx=0, dy=6, ha="right", va="bottom"):
    ax.plot(xs, ys, color=INK2, lw=1.5, dashes=(6, 4), zorder=2)
    i = -1 if where == "end" else 0
    t = ax.annotate(label, (xs[i], ys[i]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=8.5, color=INK2)
    t.set_in_layout(False)
    return t


def diagonal(ax, lo, hi, label):
    """Dashed y = x line, named just above its upper end."""
    return reference_line(ax, np.array([lo, hi]), np.array([lo, hi]), label, dx=-24, dy=-5, va="top")


# ---------------------------------------------------------------- figures


def fig_top_bottom(r: pd.DataFrame, k: int = 20):
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 10.4), sharex=True, layout="constrained")
    for ax, d, name in ((axes[0], r.head(k), f"Top {k}"), (axes[1], r.tail(k), f"Bottom {k}")):
        y = np.arange(len(d))[::-1]
        ax.hlines(y, d["elo_lo"], d["elo_hi"], color=BLUE_LIGHT, lw=2.2, capstyle="round", zorder=2)
        dots(ax, d["elo"], y, BLUE, size=50)
        ax.set_yticks(y, [f"{rk}.  {m}" for rk, m in zip(d["rank"], d["major"])])
        ax.set_ylim(-0.7, len(d) - 0.3)
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
        ax.set_title(name, loc="left", fontsize=10.5, color=INK2, pad=6)
    axes[1].set_xlabel("Aura rating (Elo scale). Dot is the estimate, bar is the 95% interval.")
    header(
        fig,
        "Astronomy has the most aura. Education majors have the least.",
        "Bradley-Terry ratings from 12,384 pairwise judgments by three Claude models, all 173 majors rated.",
    )
    return fig


def fig_all(r: pd.DataFrame):
    n = len(r)
    fig, ax = plt.subplots(figsize=(8.6, 0.178 * n + 1.9), layout="constrained")
    y = n - r["rank"].to_numpy()
    ax.hlines(y, r["elo_lo"], r["elo_hi"], color=BLUE_LIGHT, lw=1.6, capstyle="round", zorder=2)
    dots(ax, r["elo"], y, BLUE, size=22, ring=0.8)
    ax.set_yticks(y, [f"{rk}.  {m}" for rk, m in zip(r["rank"], r["major"])], fontsize=7.4)
    ax.set_ylim(-1, n)
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(labeltop=True)
    ax.set_xlabel("Aura rating (Elo scale), with 95% interval")
    # Tier bands: a hairline between tiers and the tier letter in the right margin.
    tiers = r["tier"].to_numpy()
    start = 0
    for i in range(1, n + 1):
        if i == n or tiers[i] != tiers[start]:
            mid = n - (start + 1 + i) / 2
            ax.text(1.015, mid, tiers[start], transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=12, fontweight="bold", color=INK)
            if i < n:
                ax.axhline(n - i - 0.5, color=AXIS, lw=0.8, zorder=1)
            start = i
    ax.text(1.015, n + 0.6, "Tier", transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=8.5, color=INK2)
    header(
        fig,
        "Every major, ranked by aura",
        "Tiers are natural breaks in the ratings. Neighbouring ranks overlap: the typical 95% interval spans about 16 places.",
    )
    return fig


def fig_earnings(av: pd.DataFrame, drivers: dict):
    fig, ax = plt.subplots(figsize=(9.2, 6.8), layout="constrained")
    ax.set_xscale("log")
    notable = ["Petroleum Engineering", "Computer Science", "Finance", "Nursing", "Psychology", "Accounting", "Physics", "Library Science"]
    pick = pd.concat([av.nlargest(5, "aura_surplus"), av.nsmallest(5, "aura_surplus"), av[av["major"].isin(notable)]]).drop_duplicates("code")
    rest = av[~av["code"].isin(pick["code"])]
    dots(ax, rest["median_earnings"], rest["elo"], MUTED, size=34, ring=0.9, z=2)
    dots(ax, pick["median_earnings"], pick["elo"], BLUE, size=52, z=4)

    slope, intercept = np.polyfit(np.log(av["median_earnings"]), av["elo"], 1)
    xs = np.array([av["median_earnings"].min(), av["median_earnings"].max()])
    ref = reference_line(ax, xs, intercept + slope * np.log(xs), "What earnings alone would predict", dy=5)

    ticks = [22000, 30000, 40000, 50000, 65000, 80000, 110000]
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v / 1000:.0f}K"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", which="minor", bottom=False)
    ax.grid(True)
    ax.set_xlabel("Median earnings of recent graduates (log scale)")
    ax.set_ylabel("Aura rating (Elo scale)")
    ax.set_xlim(20500, 123000)
    ax.set_ylim(250, 2950)
    corners = []
    for xy, text, ha, va in (
        ((0.015, 0.985), "Broke with aura", "left", "top"),
        ((0.985, 0.985), "Paid with aura", "right", "top"),
        ((0.015, 0.015), "Broke, no aura", "left", "bottom"),
        ((0.985, 0.015), "Paid, no aura", "right", "bottom"),
    ):
        corners.append(ax.text(*xy, text, transform=ax.transAxes, ha=ha, va=va, fontsize=10, color=INK2, fontweight="bold"))
    line_x = np.geomspace(xs[0], xs[1], 80)
    place_labels(
        ax, pick["median_earnings"].to_numpy(), pick["elo"].to_numpy(), pick["major"].tolist(),
        avoid=corners + [ref], avoid_xy=np.column_stack([line_x, intercept + slope * np.log(line_x)]),
    )  # fmt: skip
    header(
        fig,
        "Money barely buys aura",
        f"Each dot is a major. Earnings explain about {drivers['earnings_only']['r2']:.0%} of the variation in aura. Labelled majors are the biggest\nover- and under-performers for their pay, plus a few familiar ones.",
        lines=2,
    )
    return fig


def fig_two_auras(fs: pd.DataFrame, k: int = 8):
    """Dumbbells: each major's rating under the two framings that disagree most."""
    fig, axes = plt.subplots(2, 1, figsize=(8.8, 7.6), sharex=True, layout="constrained")
    groups = (
        (axes[0], fs.nlargest(k, "shift"), "More aura at a party than by reputation"),
        (axes[1], fs.nsmallest(k, "shift"), "More aura by reputation than at a party"),
    )
    for ax, d, name in groups:
        y = np.arange(len(d))[::-1]
        ax.hlines(y, d["elo_consensus"], d["elo_party"], color=AXIS, lw=2, zorder=2)
        dots(ax, d["elo_consensus"], y, BLUE, size=58, z=4)
        dots(ax, d["elo_party"], y, ORANGE, size=58, z=4)
        for yi, (_, row) in zip(y, d.iterrows()):
            right = max(row["elo_party"], row["elo_consensus"])
            ax.annotate(f"{row['shift']:+,.0f}", (right, yi), xytext=(9, 0), textcoords="offset points", va="center", fontsize=8.8, color=INK)
        ax.set_yticks(y, d["major"])
        ax.set_ylim(-0.7, len(d) - 0.3)
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
        ax.set_title(name, loc="left", fontsize=10.5, color=INK2, pad=6)
    axes[1].set_xlabel("Aura rating (Elo scale). The number is the gap between the two framings.")
    axes[1].set_xlim(right=axes[1].get_xlim()[1] + 130)
    handles = [
        Line2D([], [], marker="o", ls="", color=ORANGE, mec=SURFACE, ms=8.5, label='Asked "who has more presence at a party?"'),
        Line2D([], [], marker="o", ls="", color=BLUE, mec=SURFACE, ms=8.5, label='Asked "what would most students say?"'),
    ]
    fig.legend(handles=handles, loc="outside lower left", ncols=2, borderaxespad=0.3, handletextpad=0.3, columnspacing=1.6)
    header(
        fig,
        "There are two kinds of aura",
        "Same judges, same matchups, different wording. Arts majors gain when the question is about presence and\nmystique. Engineering, computing and accounting gain when it is about what most students find impressive.",
        lines=2,
    )
    return fig


def swarm_offsets(values: np.ndarray, width: float, bins: int = 60) -> np.ndarray:
    """Vertical offsets that spread points sharing a bin, beeswarm style."""
    lo, hi = values.min(), values.max()
    b = np.floor((values - lo) / max(hi - lo, 1e-9) * bins).astype(int)
    off = np.zeros(len(values))
    for key in np.unique(b):
        idx = np.flatnonzero(b == key)
        k = np.arange(len(idx))
        off[idx] = ((k + 1) // 2) * np.where(k % 2 == 0, 1, -1)
    peak = np.abs(off).max()
    return off / peak * width if peak else off


def fig_shap(sv: pd.DataFrame, drivers: dict):
    order = list(drivers["shap_mean_abs_elo"])
    labels = drivers["feature_labels"]
    cmap = LinearSegmentedColormap.from_list("blue_gray_red", [BLUE, "#c9c9c9", RED])
    fig, ax = plt.subplots(figsize=(8.8, 5.6), layout="constrained")
    for i, f in enumerate(order):
        d = sv[sv["feature"] == f]
        pct = d["value"].rank(pct=True).to_numpy()
        row = len(order) - 1 - i
        sc = ax.scatter(d["shap"], row + swarm_offsets(d["shap"].to_numpy(), 0.36), c=pct, cmap=cmap, vmin=0, vmax=1, s=17, linewidths=0, zorder=3)
    ax.axvline(0, color=AXIS, lw=1, zorder=1)
    ax.set_yticks(range(len(order)), [labels[f] for f in order][::-1])
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Effect on a major's aura rating (Elo points, SHAP value)")
    cbar = fig.colorbar(sc, ax=ax, pad=0.02, aspect=28, shrink=0.62)
    cbar.set_ticks([0, 0.5, 1], labels=["Low", "Middle", "High"])
    cbar.set_label("Feature value for that major", color=INK2)
    cbar.outline.set_visible(False)
    r2 = drivers["job_market_model"]["gradient_boosting"]["cv_r2"]
    header(
        fig,
        "What predicts aura: part-time work, pay and gender mix, but only partly",
        f"Each dot is one major. Features are sorted by average effect. Together they explain {r2:.0%} of aura out of\nsample, so most of it comes from somewhere the job-market numbers do not reach.",
        lines=2,
    )
    return fig


def fig_judges(diag: dict, r: pd.DataFrame):
    judges = ["haiku", "sonnet", "opus"]
    names = ["Haiku", "Sonnet", "Opus"]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.6), layout="constrained", gridspec_kw={"width_ratios": [1.08, 1.08, 1]})
    x = np.arange(3)
    w = 0.3
    for ax, key, title, ref_label in (
        (axes[0], "first_option_rate", "Picks the first-listed option", "No position bias"),
        (axes[1], "order_consistency", "Same pick when the order is flipped", "Coin flip"),
    ):
        for k, (phase, color, lab) in enumerate((("1", BLUE, "Random pairs"), ("2", ORANGE, "Close pairs"))):
            vals = [diag["by_phase"][phase][key][j] for j in judges]
            xpos = x + (k - 0.5) * (w + 0.04)
            ax.bar(xpos, vals, width=w, color=color, label=lab, zorder=3)
            for xi, v in zip(xpos, vals):
                ax.text(xi, v + 0.012, f"{v:.0%}", ha="center", va="bottom", fontsize=8.5, color=INK)
        ax.set_xticks(x, names)
        ax.set_ylim(0, 1.0)
        ax.set_xlim(-0.6, 3.45)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.grid(axis="y")
        ax.set_title(title, loc="left", fontsize=10.5, color=INK2, pad=8)
        ax.plot([-0.6, 3.45], [0.5, 0.5], color=INK2, lw=1.5, dashes=(6, 4), zorder=4)
        ax.text(3.42, 0.512, ref_label, ha="right", va="bottom", fontsize=8.5, color=INK2)
    axes[0].legend(loc="upper right", ncols=1, borderaxespad=0.2)

    ax = axes[2]
    dots(ax, r["elo_haiku"], r["elo_opus"], BLUE, size=26, ring=0.8, alpha=0.85)
    lo, hi = 150, 3200
    diagonal(ax, lo, hi, "Perfect agreement")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.grid(True)
    ax.set_xlabel("Rating from Haiku alone (Elo)")
    ax.set_ylabel("Rating from Opus alone (Elo)")
    rho = diag["judge_agreement"]["pairs"]["haiku-opus"]["rating_spearman"]
    ax.set_title("The judges still agree on the ranking", loc="left", fontsize=10.5, color=INK2, pad=8)
    ax.text(0.97, 0.04, f"Rank correlation {rho:.2f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5, color=INK)
    header(
        fig,
        "The smallest judge leans on whichever major is listed first",
        "Haiku picks the first option 71% of the time when a matchup is close. Showing every pair in both orders cancels this out.",
    )
    return fig


def fig_calibration(calib: pd.DataFrame, diag: dict):
    fig, ax = plt.subplots(figsize=(6.4, 6.2), layout="constrained")
    diagonal(ax, 0, 1, "Perfect calibration")
    ax.plot(calib["predicted"], calib["observed"], color=BLUE, lw=2, zorder=3, solid_capstyle="round")
    dots(ax, calib["predicted"], calib["observed"], BLUE, size=60, z=4)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True)
    fmt = FuncFormatter(lambda v, _: f"{v:.0%}")
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    ax.set_xlabel("Predicted chance the first-listed major wins")
    ax.set_ylabel("How often it actually won (held-out pairs)")
    cv = diag["cross_validation"]
    header(
        fig,
        "The ratings predict matchups they never saw",
        f"Five-fold cross-validation over pairs: {cv['accuracy']:.1%} accuracy against a ceiling of {cv['accuracy_ceiling']:.1%}\nset by the judges' own disagreements. A coin flip gets 50%.",
        lines=2,
    )
    return fig


def fig_categories(r: pd.DataFrame):
    order = r.groupby("category")["elo"].mean().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(9.6, 6.6), layout="constrained")
    rng = np.random.default_rng(0)
    for i, cat in enumerate(order):
        d = r[r["category"] == cat]
        jitter = rng.uniform(-0.16, 0.16, len(d)) if len(d) > 1 else np.zeros(1)
        dots(ax, d["elo"], i + jitter, BLUE, size=30, ring=0.8, alpha=0.8)
        ax.plot([d["elo"].mean()] * 2, [i - 0.33, i + 0.33], color=INK, lw=2, zorder=5, solid_capstyle="round")
        best = d.loc[d["elo"].idxmax(), "major"]
        ax.text(1.012, i, best, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.3, color=INK2)
    ax.text(1.012, len(order) - 0.35, "Highest-rated major", transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=8.5, color=INK, fontweight="bold")
    ax.set_yticks(range(len(order)), [f"{c}  ({(r['category'] == c).sum()})" for c in order])
    ax.set_ylim(-0.7, len(order) - 0.1)
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Aura rating (Elo scale)")
    handles = [
        Line2D([], [], marker="o", ls="", color=BLUE, mec=SURFACE, ms=6.5, label="One major"),
        Line2D([], [], marker="|", ls="", color=INK, ms=11, mew=2, label="Category average"),
    ]
    ax.legend(handles=handles, loc="upper left", borderaxespad=0.4)
    header(
        fig,
        "Arts and physical sciences lead. Education trails by a wide margin.",
        "Majors grouped by field, with the number of majors in brackets. The field alone explains about half of aura.",
    )
    return fig


def fig_elo_race(matches: pd.DataFrame, r: pd.DataFrame):
    majors = load_majors()
    codes = majors["code"].to_numpy()
    hist = online_elo(matches, codes, k=16.0, seed=0)
    step = 12
    t = np.arange(hist.shape[0])[::step]
    h = hist[::step]
    fig, ax = plt.subplots(figsize=(9.4, 5.8), layout="constrained")
    ax.plot(t, h, color=MUTED, lw=0.5, alpha=0.55, zorder=1)
    picks = ["Astronomy and Astrophysics", "Computer Science", "Psychology", "General Education"]
    idx = {m: i for i, m in enumerate(majors["major"])}
    for name, color in zip(picks, (BLUE, ORANGE, AQUA, YELLOW)):
        y = h[:, idx[name]]
        ax.plot(t, y, color=color, lw=2, zorder=3, solid_capstyle="round")
        dots(ax, [t[-1]], [y[-1]], color, size=50, z=4)
        rank = int(r.loc[r["major"] == name, "rank"].iloc[0])
        ax.annotate(f"{name} (final rank {rank})", (t[-1], y[-1]), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.8, color=INK)
    ax.set_xlim(0, t[-1] * 1.36)
    ax.set_xticks([0, 3000, 6000, 9000, 12000])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(True)
    ax.set_xlabel("Judgments processed, in shuffled order")
    ax.set_ylabel("Running Elo rating (K = 16)")
    header(
        fig,
        "Watching the ratings separate",
        "Classic one-game-at-a-time Elo over all 12,384 judgments. Grey lines are the other 169 majors. The reported\nratings use the Bradley-Terry fit instead, which does not depend on the order of games.",
        lines=2,
    )
    return fig


def label_picks(d: pd.DataFrame, x: str, name: str, k_y: int = 2, k_x: int = 2) -> pd.DataFrame:
    """Rows to label in a panel: highest and lowest aura, and the extremes of x."""
    return pd.concat([d.nlargest(k_y, "elo"), d.nsmallest(k_y, "elo"), d.nlargest(k_x, x), d.nsmallest(1, x)]).drop_duplicates(name)


def panel_scatter(ax, d: pd.DataFrame, x: str, name: str, rho: dict, title: str, k_x: int = 2) -> None:
    pick = label_picks(d, x, name, k_x=k_x)
    rest = d[~d[name].isin(pick[name])]
    dots(ax, rest[x], rest["elo"], MUTED, size=30, ring=0.8, z=2)
    dots(ax, pick[x], pick["elo"], BLUE, size=46, z=4)
    ax.grid(True)
    ax.set_title(title, loc="left", fontsize=10.5, color=INK2, pad=8)
    pad = 0.06 * (d[x].max() - d[x].min())
    ax.set_xlim(d[x].min() - pad, d[x].max() + pad)
    span = d["elo"].max() - d["elo"].min()
    ax.set_ylim(d["elo"].min() - 0.07 * span, d["elo"].max() + 0.24 * span)  # headroom for the note
    note = ax.text(
        0.03, 0.97, f"Rank correlation {rho['rho']:+.2f}\n95% interval {rho['ci95'][0]:+.2f} to {rho['ci95'][1]:+.2f}",
        transform=ax.transAxes, ha="left", va="top", fontsize=9, color=INK, linespacing=1.4,
    )  # fmt: skip
    place_labels(ax, pick[x].to_numpy(float), pick["elo"].to_numpy(), pick[name].tolist(), fontsize=8.2, avoid=[note])


def fig_humans(yv: pd.DataFrame, poll: dict):
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 5.2), sharey=True, layout="constrained")
    g = poll["by_gender_exploratory"]
    panels = (
        ("interest_very", poll["correlation_with_aura"]["interest_very"], "All adults"),
        ("interest_top_men", g["men"], "Men"),
        ("interest_top_women", g["women"], "Women"),
    )
    for ax, (col, rho, title) in zip(axes, panels):
        panel_scatter(ax, yv, col, "yougov_major", rho, title, k_x=3)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    axes[0].set_ylabel("Aura rating from the models (Elo scale)")
    axes[1].set_xlabel('Share who would find the major "very interesting" to study (YouGov, December 2022)')
    header(
        fig,
        "The models' aura ranking does not match what people find interesting",
        "39 majors rated by 2,000 US adults. Across all adults there is no relationship. Split by gender, the models lean\ntowards what men find interesting and away from what women do. The poll did not ask about aura itself.",
        lines=2,
    )
    return fig


def fig_jobs_2024(nv: pd.DataFrame, fed: dict):
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 5.2), sharey=True, layout="constrained")
    c = fed["correlation_with_aura_2024"]
    nv = nv.assign(wage_early_k=nv["median_wage_early"] / 1000, wage_mid_k=nv["median_wage_mid"] / 1000)
    panels = (
        ("wage_early_k", c["log_wage_early"], "Starting pay (median wage, ages 22-27)", "${:.0f}K"),
        ("wage_mid_k", c["log_wage_mid"], "Mid-career pay (median wage, ages 35-45)", "${:.0f}K"),
        ("unemployment_rate", c["unemployment_rate"], "Unemployment rate, recent graduates", "{:.0f}%"),
    )
    for ax, (col, rho, title, fmt) in zip(axes, panels):
        panel_scatter(ax, nv, col, "nyfed_major", rho, title)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _, fmt=fmt: fmt.format(v)))
    axes[0].set_ylabel("Aura rating (Elo scale)")
    axes[1].set_xlabel("72 majors, New York Fed outcomes by major, figures for 2024")
    header(
        fig,
        "With 2024 data: starting pay still barely matters, and riskier majors have more aura",
        "Aura tracks what a major pays at 35 to 45 more than what it pays at graduation. Majors with the lowest\nunemployment, such as most teaching degrees, tend to rank low.",
        lines=2,
    )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--preview", type=Path, default=None, help="also write low-resolution copies here")
    parser.add_argument("--only", default="", help="comma-separated figure names to draw")
    args = parser.parse_args()

    r = pd.read_csv(RESULTS / "ratings.csv")
    diag = json.loads((RESULTS / "diagnostics.json").read_text())
    drivers = json.loads((RESULTS / "drivers.json").read_text())
    figures = {
        "01_top_and_bottom": lambda: fig_top_bottom(r),
        "02_all_majors": lambda: fig_all(r),
        "03_aura_vs_earnings": lambda: fig_earnings(pd.read_csv(RESULTS / "aura_vs_earnings.csv"), drivers),
        "04_two_kinds_of_aura": lambda: fig_two_auras(pd.read_csv(RESULTS / "framing_shift.csv")),
        "05_what_predicts_aura": lambda: fig_shap(pd.read_csv(RESULTS / "shap_values.csv"), drivers),
        "06_fields": lambda: fig_categories(r),
        "07_judges": lambda: fig_judges(diag, r),
        "08_calibration": lambda: fig_calibration(pd.read_csv(RESULTS / "calibration.csv"), diag),
        "09_elo_race": lambda: fig_elo_race(load_matches(), r),
        "10_people_vs_models": lambda: fig_humans(pd.read_csv(RESULTS / "yougov_vs_aura.csv"), json.loads((RESULTS / "yougov.json").read_text())),
        "11_jobs_2024": lambda: fig_jobs_2024(pd.read_csv(RESULTS / "nyfed_vs_aura.csv"), json.loads((RESULTS / "nyfed.json").read_text())),
    }
    only = {s for s in args.only.split(",") if s}
    FIGURES.mkdir(exist_ok=True)
    for name, make in figures.items():
        if only and not any(o in name for o in only):
            continue
        fig = make()
        fig.savefig(FIGURES / f"{name}.png")
        if args.preview:
            args.preview.mkdir(parents=True, exist_ok=True)
            fig.savefig(args.preview / f"{name}.png", dpi=72)
        plt.close(fig)
        print("wrote", f"figures/{name}.png")


if __name__ == "__main__":
    main()
