"""Benchmark: stability of the best clustering solution under degradation.

Sweeps over synthetic scenarios (4 true classes, 23 informative features),
reusing `process_dataset` for the full robustness pipeline:

- **separation**: class_sep degrades from easy to (almost) no structure, with
  no noise;
- **answer**: response error at the baseline separation. Each answer (one
  item of one respondent) is replaced with a probability growing from 0 to
  0.8 by one of the four other Likert values, drawn uniformly. Every
  respondent keeps its true class; at 0.8 the answers no longer depend on it.
  The grid is dense below 0.1 (from 0.001), where the degradation happens.
- **redundant**: 0 to 8 of the 23 features are replaced by redundant
  features (random linear combinations of the remaining informative ones),
  at the baseline separation. A redundant feature repeats the class
  structure without adding any, and it is correlated with the other items
  within a class.
- **uninformative**: 0 to 21 of the 23 features are replaced by features
  drawn at random, unrelated to the classes, at the baseline separation:
  each replacement removes one feature that carries the class structure and
  puts noise in its place.
  In these two sweeps the number of features stays at 23, and the
  informative features are a different draw at every level (the classes are
  placed in a space of fewer dimensions): the levels are not the same data
  with some columns changed.
- **random** (not run by default, `--sweep random`): the proportion of points
  replaced by uniform background noise (no true class, y_true = -1) grows
  from 0 to 0.5 at the baseline separation. It was the noise sweep before the
  answer one: respondents without any class are a less coherent model of
  survey noise than response error.
  (An earlier flip_y sweep was dropped: make_classification's flip_y only
  reassigns labels, the features are untouched, so clustering never sees it.)

For each scenario and each clustering validity index, the best distance-based
solution and the best LCA solution (same gap-statistic selection as the app,
via `selected_pools`) are looked up by their stored labels (`pred_clust` in
`all_models` — the exact partition the scores describe), and the number of
identified clusters is counted **excluding singleton clusters** (< 2 members)
and HDBSCAN noise. The question: is the recovered k stable near the baseline,
and where does it diverge as structure degrades?

A second table follows the agreement with the true classes: for each scenario
and each validity index, the best fit of each algorithm (`best_fits_nmi`, the
app's "Best fits vs true classes" tab; up to 4 x 4 = 16 fits per scenario) and
their NMI with the true classes (`best_fit_rows`).

Every scenario run is pickled to `--out-dir` keyed by its config hash (n_jobs
excluded), so re-runs are free and partial sweeps can be resumed. Two flat
files are (re)built from all cached runs at the end of every invocation:
`summary.csv` (best solution per index and algorithm) and `best_fits.csv`
(the best-fits grid).

Usage
-----
    python benchmark.py --list                     # show the scenario grid
    python benchmark.py --n-jobs 16                # run everything locally
    python benchmark.py --task-id 3                # run scenario 3 only
    python benchmark.py --summarize-only           # rebuild the two csv files

HPC (SLURM job array, one scenario per task — n tasks = `--list` count):

    #!/bin/bash
    #SBATCH --array=0-45
    #SBATCH --cpus-per-task=16
    #SBATCH --mem=8G
    export OMP_NUM_THREADS=1     # joblib workers own the parallelism
    python benchmark.py --task-id $SLURM_ARRAY_TASK_ID

(`--task-id` falls back to $SLURM_ARRAY_TASK_ID and `--n-jobs` to
$SLURM_CPUS_PER_TASK automatically, so the two flags can be omitted.)

Then aggregate and plot:

    python benchmark.py --summarize-only
    python plot_benchmark.py                       # NMI with the true classes
    python plot_benchmark.py --view best           # clusters identified
"""

import argparse
import hashlib
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from process_dataset import process_dataset
from src.app_viz import refit_labels
from src.data_gen import SimConfig, generate_clusters
from src.model_select import select_candidates
from src.model_similarity import best_fits_nmi
from src.tooling import INDEX_SPEC, selected_pools

# --------------------------- scenario grid ---------------------------

# Fixed data design requested for this benchmark: 4 true classes, 23
# informative features, Likert-binned like the replic_830 app. The redundant
# and uninformative sweeps replace some of these 23 (`scenario_data_cfg`).
# flip_y stays at 0 everywhere: it only relabels points, the features (and so
# the clustering problem) are unchanged.
BASE_DATA_CFG = dict(
    n_samples=830,
    n_features=23,
    n_informative=23,
    n_redundant=0,
    n_classes=4,
    n_clusters_per_class=1,
    class_balance=None,
    flip_y=0.0,
    likert=True,
)

# Sweep 1: separation degrades, no noise.
SEP_GRID = [10, 7, 5.0, 4.0, 3.0, 2.5, 2.0, 1.5, 1.0, 0.75, 0.5, 0.25, 0.1]
# Sweep 2: probability that an answer is replaced by another value, at the
# baseline separation. Dense at the low end, where the degradation happens
# and where real response error lies (uniform replacement is harsher than
# real error, mostly a move to a neighbouring category); 0.5 and 0.8 (answers
# independent of the class) are stress levels.
ANSWER_GRID = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8]
# Sweep 3: number of the 23 features replaced by redundant features (linear
# combinations of the remaining informative ones), at the baseline separation.
REDUNDANT_GRID = [0, 1, 2, 3, 4, 5, 6, 7, 8]
# Sweep 4: number of the 23 features replaced by features drawn at random,
# unrelated to the classes. Up to 21: the 4 classes need 2 informative
# features. On the generated data the classes stay recoverable up to about
# 12 replaced features and are lost around 20, hence the range.
UNINFORMATIVE_GRID = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 21]
# Optional sweep: proportion of uniform random points at the baseline separation.
RANDOM_GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
# Sweeps of a default run (`--sweep all`); the others are run on request.
DEFAULT_SWEEPS = ("separation", "answer", "redundant", "uninformative")
BASE_SEP = 5.0

# Clusters smaller than this do not count as "identified".
MIN_CLUSTER_SIZE = 2


def build_scenarios(seeds, sweeps=DEFAULT_SWEEPS):
    """Scenario list of `sweeps`: one dict per (sweep point, seed)."""
    grids = {
        "separation": [dict(class_sep=sep) for sep in SEP_GRID],
        "answer": [dict(answer_noise=p) for p in ANSWER_GRID],
        "redundant": [dict(n_redundant=n) for n in REDUNDANT_GRID],
        "uninformative": [dict(n_uninformative=n) for n in UNINFORMATIVE_GRID],
        "random": [dict(noise_prop=prop) for prop in RANDOM_GRID],
    }
    base = dict(
        class_sep=BASE_SEP, noise_prop=0.0, answer_noise=0.0,
        n_redundant=0, n_uninformative=0,
    )
    return [
        dict(base, sweep=sweep, seed=seed, **point)
        for seed in seeds
        for sweep in sweeps
        for point in grids[sweep]
    ]


def scenario_data_cfg(scn):
    # Redundant and uninformative features take the place of informative
    # ones: the number of features is fixed (make_classification fills the
    # columns that are neither informative nor redundant with random values).
    # With neither, the config (and its cache key) is the one of the runs
    # made before these sweeps.
    cfg = dict(
        BASE_DATA_CFG,
        n_informative=BASE_DATA_CFG["n_informative"]
        - scn["n_redundant"] - scn["n_uninformative"],
        n_redundant=scn["n_redundant"],
        class_sep=scn["class_sep"],
        noise_prop=scn["noise_prop"],
        random_state=scn["seed"],
    )
    # Left out at 0, so the runs cached before the option keep their key.
    if scn["answer_noise"] > 0:
        cfg["answer_noise"] = scn["answer_noise"]
    return cfg


def make_pipe_cfg(args):
    return dict(
        max_clust=args.max_clust,
        gap_iters=args.gap_iters,
        msrt="categorical",
        standardize=True,
        run_hdbscan=True,
        subtract_one=True,
    )


def config_key(data_cfg, pipe_cfg):
    """Stable short hash of the config. n_jobs is kept out on purpose: it
    changes the schedule, not the result, so runs cache across machines."""
    blob = json.dumps({"data": data_cfg, "pipeline": pipe_cfg}, sort_keys=True)
    return hashlib.md5(blob.encode()).hexdigest()[:12]


# --------------------------- per-scenario summary ---------------------------


def effective_n_clusters(labels, min_size=MIN_CLUSTER_SIZE):
    """Clusters with at least `min_size` members; HDBSCAN noise (-1) excluded."""
    labels = np.asarray(labels)
    _, counts = np.unique(labels[labels >= 0], return_counts=True)
    return int((counts >= min_size).sum()), int((counts < min_size).sum())


def solution_labels(df, all_models, row, pipe_cfg):
    """Label vector of the scored fit behind a `selected_pools` row.

    The pipeline stores each fit's partition in `all_models['pred_clust']`
    (k-means and StepMix are unseeded, so a re-fit could land on a different
    local optimum than the one the recorded CVI scores describe). Look the
    winning (model, params, n_clust) up there; fall back to `refit_labels`
    only for payloads cached before `pred_clust` was persisted.
    """
    if "pred_clust" not in all_models.columns:
        return refit_labels(
            df,
            row["model"],
            row["params"],
            int(row["n_clust"]),
            standardize=pipe_cfg["standardize"],
            msrt=pipe_cfg["msrt"],
            subtract_one=pipe_cfg["subtract_one"],
        )
    hit = all_models[
        (all_models["model"] == row["model"])
        & (all_models["n_clust"] == row["n_clust"])
    ]
    hit = hit[hit["params"].apply(lambda p: p == row["params"])]
    return np.asarray(hit.iloc[0]["pred_clust"])


# Bump when the summary schema or logic changes: cached payloads carry their
# version, and stale summaries are recomputed from the stored labels (cheap —
# no refit) instead of being silently reused.
SUMMARY_VERSION = 7


def summarize_run(df, y_true, result, pipe_cfg):
    """One row per (validity index, algorithm), so models can be compared.

    The distance pool from `selected_pools` is already deduplicated to each
    algorithm's best gap-selected configuration (k-means / AHC / HDBSCAN),
    ranked best-first: rank 0 within the pool is the old "best solution". The
    LCA pool contributes its single best latent row. Labels come from the
    scored fit itself (see `solution_labels`), so counts and ARI describe
    exactly the partition behind each recorded score.
    """
    all_models = result["all_models"]
    # Selection recomputed from the stored gap values, so runs cached under an
    # older selection rule follow the current one (no re-fit).
    candidates = select_candidates(all_models, result["gap_values"])
    dist_by_index, lca_by_index = selected_pools(all_models, candidates)

    rows = []
    for col, label, _ in INDEX_SPEC:
        for pool_name, pool in [("distance", dist_by_index), ("LCA", lca_by_index)]:
            top = pool[col]
            if pool_name == "LCA":
                top = top.head(1)
            if len(top) == 0:
                rows.append(
                    dict(index=col, index_label=label, pool=pool_name,
                         rank=0, model=None)
                )
                continue
            for rank in range(len(top)):
                r = top.iloc[rank]
                labels_pred = solution_labels(df, all_models, r, pipe_cfg)
                n_eff, n_singleton = effective_n_clusters(labels_pred)
                rows.append(
                    dict(
                        index=col,
                        index_label=label,
                        pool=pool_name,
                        rank=rank,
                        model=r["model"],
                        params=str(r["params"]),
                        n_clust=int(r["n_clust"]),
                        n_clust_effective=n_eff,
                        n_singleton=n_singleton,
                        n_noise=int((labels_pred == -1).sum()),
                        score=float(r[col]),
                        ari=float(adjusted_rand_score(y_true, labels_pred)),
                    )
                )
    return rows


def best_fit_rows(df, y_true, result, pipe_cfg):
    """One row per fit of the best-fits grid, with its NMI with the true classes.

    The grid is the one of the app's "Best fits vs true classes" tab
    (`best_fits_nmi`): for each validity index, the best fit of each
    algorithm (gap-selected k-means / AHC / LCA, HDBSCAN under the default
    noise cap) — the fits of `summarize_run`. Up to 4 x 4 rows; an algorithm
    without any eligible fit for an index gives none. `rank` orders the
    algorithms within the index on its value, LCA re-scored on the
    standardized data so the four are on one scale; it starts at 1 (the top
    fit of the index), unlike `summarize_run`.

    Two NMI columns: `nmi_truth` on the whole sample, the random points of
    the scenario (y_true = -1) counting as one extra true class, and
    `nmi_truth_classes` on the points that have a true class (equal to
    `nmi_truth` when the scenario has no random points).
    """
    all_models = result["all_models"]
    if "pred_clust" not in all_models.columns:
        return []  # cached before the partitions were stored: nothing to compare
    candidates = select_candidates(all_models, result["gap_values"])
    # Standardized data, as the pipeline builds it for the distance-based models.
    data_n = StandardScaler().fit_transform(df) if pipe_cfg["standardize"] else df
    fits = best_fits_nmi(all_models, candidates, y_true=y_true, data_n=data_n)["fits"]
    if "nmi_truth_classes" not in fits.columns:
        fits["nmi_truth_classes"] = fits["nmi_truth"]
    return [
        dict(
            index=r["index_key"],
            index_label=r["index"],
            rank=int(r["rank"]),
            model=r["model"],
            params=str(r["params"]),
            n_clust=int(r["n_clust"]),
            score=float(r["score"]),
            noise=float(r["noise"]),
            nmi_truth=float(r["nmi_truth"]),
            nmi_truth_classes=float(r["nmi_truth_classes"]),
        )
        for _, r in fits.iterrows()
    ]


def ensure_summary(payload, path):
    """Recompute and persist the payload's summaries if their version is stale."""
    if payload.get("summary_version") != SUMMARY_VERSION:
        args = (
            payload["df"], payload["y_true"], payload["result"], payload["pipe_cfg"]
        )
        payload["summary"] = summarize_run(*args)
        payload["best_fits"] = best_fit_rows(*args)
        payload["summary_version"] = SUMMARY_VERSION
        with open(path, "wb") as fh:
            pickle.dump(payload, fh)
    return payload


# --------------------------- run / cache ---------------------------


def run_scenario(scn, pipe_cfg, out_dir, n_jobs):
    """Run one scenario (or load it from cache); returns its payload."""
    data_cfg = scenario_data_cfg(scn)
    key = config_key(data_cfg, pipe_cfg)
    path = out_dir / f"{key}.pkl"

    if path.exists():
        with open(path, "rb") as fh:
            payload = pickle.load(fh)
        payload = ensure_summary(payload, path)
        print(f"[cached] {key}  {scn}")
        return payload

    print(f"[run]    {key}  {scn}")
    t0 = time.time()
    df, y_true = generate_clusters(SimConfig(**data_cfg))
    result = process_dataset(df, verbose=False, n_jobs=n_jobs, **pipe_cfg)
    payload = dict(
        key=key,
        data_cfg=data_cfg,
        pipe_cfg=pipe_cfg,
        df=df,
        y_true=y_true,
        result=result,
        summary=summarize_run(df, y_true, result, pipe_cfg),
        best_fits=best_fit_rows(df, y_true, result, pipe_cfg),
        summary_version=SUMMARY_VERSION,
        timestamp=time.time(),
    )
    with open(path, "wb") as fh:
        pickle.dump(payload, fh)
    print(f"         done in {time.time() - t0:.0f}s -> {path}")
    return payload


def build_summary(scenarios, pipe_cfg, out_dir):
    """Aggregate the cached summaries of `scenarios` into two flat frames.

    Returns `(summary, best_fits)`: the rows of `summarize_run` and those of
    `best_fit_rows`, each with the scenario columns in front. Scenarios whose
    cache file is missing are skipped (useful while a job array is still
    filling the cache). A scenario shared by several sweeps (the baseline:
    sep=5, no noise, no added feature) contributes its rows once per sweep.
    """
    rows, fit_rows, missing = [], [], 0
    for scn in scenarios:
        data_cfg = scenario_data_cfg(scn)
        path = out_dir / f"{config_key(data_cfg, pipe_cfg)}.pkl"
        if not path.exists():
            missing += 1
            continue
        with open(path, "rb") as fh:
            payload = pickle.load(fh)
        payload = ensure_summary(payload, path)
        for row in payload["summary"]:
            rows.append(dict(scn, key=payload["key"], **row))
        for row in payload["best_fits"]:
            fit_rows.append(dict(scn, key=payload["key"], **row))
    if missing:
        print(f"[summary] {missing}/{len(scenarios)} scenarios not computed yet")
    return pd.DataFrame(rows), pd.DataFrame(fit_rows)


# --------------------------- CLI ---------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--sweep", nargs="+", default=["all"],
        choices=["separation", "answer", "redundant", "uninformative", "random",
                 "all"],
        help="One or several sweeps. all = separation + answer + redundant + "
        "uninformative; the random-points sweep is run on request "
        "(`--sweep all random` adds it to the default ones).",
    )
    ap.add_argument(
        "--task-id",
        type=int,
        default=int(os.environ.get("SLURM_ARRAY_TASK_ID", -1)),
        help="Run a single scenario by index (for SLURM job arrays); "
        "-1 runs every scenario sequentially.",
    )
    ap.add_argument(
        "--n-jobs",
        type=int,
        default=int(os.environ.get("SLURM_CPUS_PER_TASK", -1)),
        help="joblib workers inside process_dataset (-1 = all cores).",
    )
    ap.add_argument("--max-clust", type=int, default=10)
    ap.add_argument(
        "--gap-iters",
        type=int,
        default=50,
        help="Gap-statistic bootstrap iterations (500 = headline replication).",
    )
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out-dir", type=Path, default=Path("benchmark_results"))
    ap.add_argument("--list", action="store_true", help="Print scenarios and exit.")
    ap.add_argument(
        "--summarize-only",
        action="store_true",
        help="Rebuild summary.csv and best_fits.csv from cached runs without "
        "computing anything.",
    )
    args = ap.parse_args()

    sweeps = []
    for name in args.sweep:
        for sweep in DEFAULT_SWEEPS if name == "all" else (name,):
            if sweep not in sweeps:
                sweeps.append(sweep)
    scenarios = build_scenarios(args.seeds, sweeps)
    pipe_cfg = make_pipe_cfg(args)

    if args.list:
        for i, scn in enumerate(scenarios):
            key = config_key(scenario_data_cfg(scn), pipe_cfg)
            print(f"{i:3d}  {key}  {scn}")
        print(f"\n{len(scenarios)} scenarios (SLURM: --array=0-{len(scenarios) - 1})")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if not args.summarize_only:
        todo = scenarios if args.task_id < 0 else [scenarios[args.task_id]]
        for scn in todo:
            run_scenario(scn, pipe_cfg, args.out_dir, args.n_jobs)

    summary, best_fits = build_summary(scenarios, pipe_cfg, args.out_dir)
    if summary.empty:
        print("[summary] nothing cached yet — summary.csv not written")
        return
    for name, frame in [("summary", summary), ("best_fits", best_fits)]:
        out_csv = args.out_dir / f"{name}.csv"
        frame.to_csv(out_csv, index=False)
        print(f"[summary] {len(frame)} rows -> {out_csv}")


if __name__ == "__main__":
    main()
