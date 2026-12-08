"""Plot the degradation benchmark from the csv files written by `benchmark.py`.

Three views, each a grid of charts with one column per sweep found in the csv
(separation, easy -> no structure; answer noise, the probability that an
answer is replaced by another value; redundant features added to the
informative ones; random features added to them; and, when it was run, the
random-points sweep):

- `--view nmi` (default), from `best_fits.csv`: agreement with the true
  classes of the best-fits grid (for each validity index, the best fit of
  each algorithm — k-means, AHC, HDBSCAN, LCA: up to 16 fits per scenario).
  Three rows:
    1. one curve per validity index, the mean NMI over the algorithms (its
       4 fits); the thin bar spans the lowest to the highest of them, the
       small dots are the fits themselves;
    2. one curve, the mean over the top fit of each index (the algorithm
       with the best value of the index: 4 fits), drawn over those fits,
       coloured by index;
    3. one curve, the mean over all the fits (up to 16), drawn over a box
       plot of them (box = quartiles, bar = median, whiskers = lowest and
       highest fit).
  `--metric nmi` (default) scores the whole sample. In the random-points
  sweep the random points count as one extra true class (k-means / AHC / LCA
  cannot label them, so they cannot reach 1 there); `--metric nmi_classes`
  scores only the points that have a true class (the same thing in the
  other sweeps, where every point has one).
  Under each chart, a thin panel gives the number of clusters of the same
  fits, drawn the same way (mean, range, individual values or box plot), with
  a reference line at the true k. Its axis stops at 12: a bar or whisker
  reaching the top edge goes beyond (the means use the actual values).
  An algorithm whose best fit is the same for several indices counts once
  per index; an algorithm without any eligible fit for an index is missing
  from the means of that scenario.
- `--view best`, from `summary.csv`: rows = best distance-based / best LCA
  solution, one line per clustering validity index.
- `--view models`, from `summary.csv`: rows = validity index, one line per
  algorithm (k-means, AHC, HDBSCAN, LCA — each at its own best gap-selected
  configuration for that index), to compare how the algorithms degrade.

In every view the sweep levels are evenly spaced on the x axis (they are not
on a regular grid, and the marks of neighbouring levels would overlap on a
linear axis).

For the last two views, `--metric k` (default) plots the number of identified
clusters excluding singletons, fixed 0-20 axis with unit ticks and a
reference line at the true k; `--metric ari` plots the adjusted Rand index
against the true classes.

With several seeds, lines show the mean across seeds (in the nmi view, the
mean of the per-run means) and the dots, bars and boxes pool the seeds.

Usage:
    python plot_benchmark.py [--view nmi|best|models]
                             [--metric nmi|nmi_classes|k|ari]
                             [--summary <csv>] [--out <png>]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

# Validated categorical palette (dataviz reference, light mode) — fixed order.
INDEXES = {
    "silhouette": ("Silhouette", "#2a78d6"),
    "calinski_harabasz": ("Calinski-Harabasz", "#1baf7a"),
    "davies_bouldin": ("Davies-Bouldin", "#eda100"),
    "dunn": ("Dunn (GD43)", "#008300"),
}
MODELS = {
    "kmeans": ("K-means", "#2a78d6"),
    "AHC": ("AHC", "#1baf7a"),
    "HDBSCAN": ("HDBSCAN", "#eda100"),
    "latent": ("LCA", "#008300"),
}
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

TRUE_K = 4
# Fixed y scale so one extreme run cannot distort the whole grid; values
# above the cap are clipped at the axis edge.
METRICS = {
    "k": dict(col="n_clust_effective", label="clusters identified (≥ 2 members)",
              lim=(0, 20), tick=1, ref=TRUE_K, ref_label=f"true k = {TRUE_K}"),
    "ari": dict(col="ari", label="ARI vs true classes",
                lim=(-0.1, 1.0), tick=0.2, ref=None, ref_label=None),
}

# Metrics of the nmi view (columns of best_fits.csv).
NMI_METRICS = {
    "nmi": dict(
        col="nmi_truth",
        label="NMI with the true classes",
    ),
    "nmi_classes": dict(
        col="nmi_truth_classes",
        label="NMI with the true classes, random points left out",
    ),
}
# Horizontal offset between the validity indices at one sweep level (in
# levels), so marks with the same value stay visible side by side.
DODGE = 0.15

POOLS = [("distance", "Best distance-based solution"), ("LCA", "Best LCA solution")]
# (sweep, x column, x label, reversed x axis, column title)
SWEEPS = [
    ("separation", "class_sep", "Class separation (easy → no structure)", True,
     "Separation sweep (no noise)"),
    ("answer", "answer_noise",
     "Probability that an answer is replaced by another value", False,
     "Answer-noise sweep (class_sep = {sep})"),
    ("redundant", "n_redundant",
     "Redundant features added to the informative ones", False,
     "Redundant-features sweep (class_sep = {sep})"),
    ("uninformative", "n_uninformative",
     "Random features added to the informative ones", False,
     "Uninformative-features sweep (class_sep = {sep})"),
    ("random", "noise_prop", "Proportion of uniform random points", False,
     "Random-points sweep (class_sep = {sep})"),
]


def present_sweeps(df):
    """The sweeps of `SWEEPS` that have rows in `df`, in display order."""
    return [sw for sw in SWEEPS if df["sweep"].eq(sw[0]).any()]


def sweep_title(title, sub):
    return title.format(sep=f"{sub['class_sep'].iloc[0]:g}" if len(sub) else "—")


def draw_panel(ax, sub, levels, series_col, series_map, m):
    """One panel: metric `m` by sweep level, one line per value of `series_col`.

    `sub` carries the position of its sweep level in `pos`; the levels are
    evenly spaced on the x axis, as in the nmi view.
    """
    multi_seed = sub["seed"].nunique() > 1 if len(sub) else False
    lo, hi = m["lim"]
    for key, (label, color) in series_map.items():
        s = sub[sub[series_col] == key].dropna(subset=[m["col"]])
        if s.empty:
            continue
        mean = s.groupby("pos")[m["col"]].mean().reindex(range(len(levels)))
        # Semi-transparent marks so exactly juxtaposed lines (several series
        # flat at the same k) stay individually visible where they overlap.
        ax.plot(
            mean.index, mean.values.clip(lo, hi),
            color=color, lw=2, alpha=0.7,
            solid_capstyle="round", solid_joinstyle="round",
            marker="o", ms=8, mec=SURFACE, mew=2, label=label,
        )
        if multi_seed:
            ax.scatter(
                s["pos"], s[m["col"]].clip(lo, hi),
                color=color, s=14, alpha=0.35, linewidths=0, zorder=1,
            )

    if m["ref"] is not None:
        ax.axhline(m["ref"], color=AXIS, lw=1, zorder=0)
    ax.set_xlim(-0.6, max(len(levels), 1) - 0.4)
    ax.set_xticks(range(len(levels)), [f"{v:g}" for v in levels])
    style_axes(ax, lo, hi, m["tick"])


def sweep_levels(df, sweep, xcol, reverse_x):
    """Rows of one sweep with `pos`, the rank of their level in reading order."""
    sub = df[df["sweep"].eq(sweep)]
    levels = sorted(sub[xcol].unique(), reverse=reverse_x)
    return sub.assign(pos=sub[xcol].map({v: i for i, v in enumerate(levels)})), levels


def style_axes(ax, lo, hi, tick):
    """Fixed y scale, recessive grid and axes."""
    ax.yaxis.set_major_locator(MultipleLocator(tick))
    ax.set_ylim(lo, hi)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_facecolor(SURFACE)


# --------------------------- nmi view ---------------------------

LINE = dict(lw=2, solid_capstyle="round", solid_joinstyle="round",
            marker="o", ms=8, mec=SURFACE, mew=2)
# Number-of-clusters panels under the charts: lighter line, fixed axis.
LINE_K = dict(LINE, lw=1.5, ms=5, mew=1)
K_COL, K_LIM, K_TICK = "n_clust", (0, 12), 4


def run_means(s, col, n_pos):
    """Mean of `col` at each sweep level: per run first, then across seeds.

    Reindexed on every level of the sweep, so a level without any fit breaks
    the line instead of being bridged.
    """
    per_run = s.groupby(["pos", "seed"])[col].mean()
    return per_run.groupby(level="pos").mean().reindex(range(n_pos))


def index_offset(i):
    return (i - (len(INDEXES) - 1) / 2) * DODGE


def draw_by_index(ax, sub, col, n_pos, line=LINE):
    """Row 1: per validity index, the mean over the algorithms and their range."""
    for i, (key, (_, color)) in enumerate(INDEXES.items()):
        s = sub[sub["index"] == key]
        if s.empty:
            continue
        dx = index_offset(i)
        spread = s.groupby("pos")[col].agg(["min", "max"])
        ax.vlines(spread.index + dx, spread["min"], spread["max"],
                  color=color, lw=1.5, alpha=0.5, zorder=1)
        ax.scatter(s["pos"] + dx, s[col], color=color, s=12, alpha=0.5,
                   linewidths=0, zorder=2)
        mean = run_means(s, col, n_pos)
        ax.plot(mean.index + dx, mean.values, color=color, zorder=3, **line)


def draw_best_per_index(ax, sub, col, n_pos, line=LINE):
    """Row 2: mean over the top fit of each index, drawn over those fits."""
    best = sub[sub["rank"] == sub["rank"].min()] if len(sub) else sub
    if best.empty:
        return
    mean = run_means(best, col, n_pos)
    ax.plot(mean.index, mean.values, color=INK, zorder=2, **line)
    for i, (key, (_, color)) in enumerate(INDEXES.items()):
        s = best[best["index"] == key]
        ax.scatter(s["pos"] + index_offset(i), s[col], color=color, s=34,
                   edgecolors=SURFACE, linewidths=1, zorder=3)


def draw_all_fits(ax, sub, col, n_pos, line=LINE):
    """Row 3: mean over all the fits, drawn over a box plot of them."""
    if sub.empty:
        return
    groups = {pos: g[col].to_numpy() for pos, g in sub.groupby("pos")}
    ax.boxplot(
        list(groups.values()), positions=list(groups), widths=0.5,
        whis=(0, 100), showfliers=False, patch_artist=True, manage_ticks=False,
        boxprops=dict(facecolor=GRID, edgecolor=AXIS, lw=1),
        whiskerprops=dict(color=MUTED, lw=1), capprops=dict(color=MUTED, lw=1),
        medianprops=dict(color=INK_2, lw=1.5), zorder=1,
    )
    mean = run_means(sub, col, n_pos)
    ax.plot(mean.index, mean.values, color=INK, zorder=3, **line)


NMI_ROWS = [
    ("Mean over the algorithms,\nfor each index", draw_by_index),
    ("Mean of the top fit\nof each index", draw_best_per_index),
    ("Mean of all the fits", draw_all_fits),
]


def plot_nmi(df, metric, out):
    m = NMI_METRICS[metric]
    col = m["col"]
    df = df.dropna(subset=[col])

    # One chart per (row, sweep), with a thin number-of-clusters panel under it.
    sweeps = present_sweeps(df)
    fig = plt.figure(
        figsize=(5.5 * len(sweeps), 4.6 * len(NMI_ROWS)), facecolor=SURFACE
    )
    outer = fig.add_gridspec(
        len(NMI_ROWS), len(sweeps), left=0.08, right=0.98, top=0.95,
        bottom=0.09, hspace=0.22, wspace=0.05,
    )
    for j, (sweep, xcol, xlabel, reverse_x, title) in enumerate(sweeps):
        # Sweep levels in reading order, evenly spaced on the x axis.
        sub, levels = sweep_levels(df, sweep, xcol, reverse_x)
        for i, (row_label, draw) in enumerate(NMI_ROWS):
            ax, ax_k = outer[i, j].subgridspec(
                2, 1, height_ratios=[3, 1.1], hspace=0.08
            ).subplots()
            draw(ax, sub, col, len(levels))
            style_axes(ax, 0, 1.02, 0.2)
            draw(ax_k, sub, K_COL, len(levels), line=LINE_K)
            ax_k.axhline(TRUE_K, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=0)
            style_axes(ax_k, *K_LIM, K_TICK)
            for a in (ax, ax_k):
                a.set_xlim(-0.6, max(len(levels), 1) - 0.4)
                a.set_xticks(range(len(levels)), [f"{v:g}" for v in levels])
                a.tick_params(labelleft=j == 0)
            ax.tick_params(labelbottom=False)
            if i == 0:
                ax.set_title(sweep_title(title, sub), fontsize=10, color=INK)
            if i == len(NMI_ROWS) - 1:
                ax_k.set_xlabel(xlabel, fontsize=9, color=INK_2)
            if j == 0:
                ax.set_ylabel(row_label, fontsize=9, color=INK_2)
                ax_k.set_ylabel("clusters", fontsize=9, color=INK_2)
    fig.align_ylabels()

    handles = [plt.Line2D([], [], color=color, **LINE) for _, color in INDEXES.values()]
    labels = [label for label, _ in INDEXES.values()]
    handles += [
        plt.Line2D([], [], color=INK, **LINE),
        plt.Line2D([], [], color=MUTED, lw=1.5, marker="o", ms=4, mew=0),
        Patch(facecolor=GRID, edgecolor=AXIS),
        plt.Line2D([], [], color=MUTED, lw=1, ls=(0, (4, 3))),
    ]
    labels += [
        "mean of the fits (rows 2-3)",
        "individual fits, lowest to highest (row 1)",
        "quartiles, median, lowest to highest (row 3)",
        f"true k = {TRUE_K} (thin panels: clusters of the same fits)",
    ]
    fig.legend(
        handles, labels, loc="lower center", ncol=4, frameon=False,
        fontsize=9, labelcolor=INK_2, bbox_to_anchor=(0.5, 0.0),
    )
    label = m["label"]
    if metric == "nmi" and any(sw[0] == "random" for sw in sweeps):
        label += " (random points = one extra true class)"
    fig.suptitle(
        f"Best fit of each algorithm per validity index: {label}",
        fontsize=12, color=INK, y=0.995,
    )
    save(fig, out or Path(f"benchmark_results/benchmark_{metric}.png"))

    # Runs with an incomplete grid: an algorithm has no eligible fit for some
    # index, so their means cover fewer fits.
    n_full = len(MODELS) * len(INDEXES)
    sizes = df.groupby(
        ["sweep", "class_sep", "noise_prop", "answer_noise", "n_redundant",
         "n_uninformative", "seed"]
    ).size()
    short = sizes[sizes < n_full]
    if len(short):
        print(f"{len(short)}/{len(sizes)} runs have fewer than {n_full} fits:")
        print(short.rename("n_fits").to_string())


def save(fig, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    print(f"saved -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", choices=["nmi", "best", "models"], default="nmi")
    ap.add_argument(
        "--metric", choices=list(NMI_METRICS) + list(METRICS), default=None,
        help="nmi (default) / nmi_classes for the nmi view; "
        "k (default) / ari for the other views.",
    )
    ap.add_argument(
        "--summary", type=Path, default=None,
        help="Input csv (default: benchmark_results/best_fits.csv for the nmi "
        "view, benchmark_results/summary.csv otherwise).",
    )
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    metrics = NMI_METRICS if args.view == "nmi" else METRICS
    metric = args.metric or next(iter(metrics))
    if metric not in metrics:
        ap.error(f"--view {args.view} takes --metric {' / '.join(metrics)}")
    summary = args.summary or Path(
        "benchmark_results/best_fits.csv" if args.view == "nmi"
        else "benchmark_results/summary.csv"
    )
    if not summary.exists():
        ap.error(f"{summary} not found: run `python benchmark.py --summarize-only`")

    df = pd.read_csv(summary)
    # csv written before the answer / added-features sweeps
    for col in ("answer_noise", "n_redundant", "n_uninformative"):
        if col not in df.columns:
            df[col] = 0
    if args.view == "nmi":
        plot_nmi(df, metric, args.out)
        return
    if "rank" not in df.columns:  # summary written before the per-model schema
        df["rank"] = 0
    m = METRICS[metric]

    # Rows of the grid: (row filter, row label, series to draw as lines).
    if args.view == "best":
        rows = [
            (df["pool"].eq(pool) & df["rank"].eq(0), pool_label, "index", INDEXES)
            for pool, pool_label in POOLS
        ]
        title = "Best solution per validity index"
    else:
        rows = [
            (df["index"].eq(col), label, "model", MODELS)
            for col, (label, _) in INDEXES.items()
        ]
        title = "Each algorithm's best configuration, by validity index"

    sweeps = present_sweeps(df)
    fig, axes = plt.subplots(
        len(rows), len(sweeps),
        figsize=(5 * len(sweeps), 3.4 * len(rows)), sharey="row",
        facecolor=SURFACE, squeeze=False,
    )
    for i, (row_mask, row_label, series_col, series_map) in enumerate(rows):
        for j, (sweep, xcol, xlabel, reverse_x, col_title) in enumerate(sweeps):
            ax = axes[i, j]
            # Levels of the whole sweep, so every row shares the same x axis.
            sub, levels = sweep_levels(df, sweep, xcol, reverse_x)
            sub = sub[row_mask.loc[sub.index]]
            draw_panel(ax, sub, levels, series_col, series_map, m)
            if i == 0:
                ax.set_title(sweep_title(col_title, sub), fontsize=10, color=INK)
            if i == len(rows) - 1:
                ax.set_xlabel(xlabel, fontsize=9, color=INK_2)
            if j == 0:
                ax.set_ylabel(f"{row_label}\n{m['label']}", fontsize=9, color=INK_2)

    # Proxy handles at full opacity (the plotted marks are semi-transparent).
    series_map = INDEXES if args.view == "best" else MODELS
    handles = [
        plt.Line2D([], [], color=color, lw=2, marker="o", ms=8,
                   mec=SURFACE, mew=2)
        for _, color in series_map.values()
    ]
    labels = [label for label, _ in series_map.values()]
    if m["ref"] is not None:
        handles.append(plt.Line2D([], [], color=AXIS, lw=1))
        labels.append(m["ref_label"])
    fig.legend(
        handles, labels, loc="lower center", ncol=len(handles), frameon=False,
        fontsize=9, labelcolor=INK_2, bbox_to_anchor=(0.5, -0.005),
    )
    fig.suptitle(title, fontsize=12, color=INK, y=0.995)
    fig.tight_layout(rect=(0, 0.03, 1, 1))

    save(fig, args.out or Path(f"benchmark_results/benchmark_{args.view}_{metric}.png"))


if __name__ == "__main__":
    main()
