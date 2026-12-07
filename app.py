"""Streamlit app: run the clustering robustness pipeline on synthetic datasets.

Set a cluster scenario in the sidebar, run the treatment, and inspect the
resulting clusters and best/second-best model comparison. Each run is cached to
disk keyed by its config, so re-launching an identical configuration loads
instantly instead of recomputing.

Run with:
    streamlit run app.py
"""

import ast
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import StandardScaler

from process_dataset import process_dataset
from src.app_viz import nmi_heatmap, pca_scatter, refit_labels
from src.data_gen import SimConfig, generate_clusters
from src.model_select import select_candidates
from src.model_similarity import TRUTH_LABEL, best_fits_nmi, partition_similarity
from src.tooling import (
    INDEX_SPEC,
    MAX_NOISE,
    MIN_CLUSTER_SHARE,
    model_comparison_table,
    selected_pools,
)

CACHE_DIR = Path(__file__).parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)

# Pipeline parameters are fixed for now (sidebar section hidden). Edit here to
# change the treatment; HDBSCAN is forced on.
PIPE_CFG = dict(
    max_clust=10,
    gap_iters=50,
    n_jobs=15,
    msrt="categorical",
    standardize=True,
    run_hdbscan=True,
    subtract_one=True,
    n_combo=3,
)

st.set_page_config(page_title="Clustering robustness", layout="wide")


# --------------------------- caching ---------------------------


def config_key(data_cfg: dict, pipe_cfg: dict) -> str:
    """Stable short hash of the full (data + pipeline) configuration."""
    blob = json.dumps({"data": data_cfg, "pipeline": pipe_cfg}, sort_keys=True)
    return hashlib.md5(blob.encode()).hexdigest()[:12]


def run_or_load(data_cfg: dict, pipe_cfg: dict, preview=None):
    """Return the pipeline output for this config, computing it only if needed.

    On a cache miss the dataset is generated first and handed to `preview(df,
    y_true)` (so its PCA can be shown live while the treatment runs), then the
    pipeline runs and the result is persisted to `cache/<key>.pkl`.
    """
    key = config_key(data_cfg, pipe_cfg)
    path = CACHE_DIR / f"{key}.pkl"

    if path.exists():
        with open(path, "rb") as fh:
            payload = pickle.load(fh)
        payload["from_cache"] = True
        return payload

    df, y_true = generate_clusters(SimConfig(**data_cfg))
    if preview is not None:
        preview(df, y_true)
    result = process_dataset(df, verbose=False, **pipe_cfg)

    payload = {
        "key": key,
        "data_cfg": data_cfg,
        "pipe_cfg": pipe_cfg,
        "df": df,
        "y_true": y_true,
        "result": result,
        "timestamp": time.time(),
    }
    with open(path, "wb") as fh:
        pickle.dump(payload, fh)
    payload["from_cache"] = False
    return payload


def list_cached():
    """List cached runs as payload dicts (newest first)."""
    runs = []
    for path in CACHE_DIR.glob("*.pkl"):
        try:
            with open(path, "rb") as fh:
                runs.append(pickle.load(fh))
        except Exception:
            continue
    return sorted(runs, key=lambda p: p.get("timestamp", 0), reverse=True)


# --------------------------- solution selection ---------------------------


def best_solutions(
    all_models, candidate_models, max_noise=MAX_NOISE, min_share=MIN_CLUSTER_SHARE
):
    """Recover the best / second-best / best-LCA rows behind the comparison table.

    Uses the same gap-statistic-based selection as `model_comparison_table` (via
    the shared `selected_pools` helper) but keeps the underlying (model, params,
    n_clust) so each solution can be looked up and plotted. This guarantees the
    "Solution to visualize" dropdown offers exactly the solutions shown in the
    comparison panel. Returns a deduplicated DataFrame of distance-based best
    (rank 0) and second-best (rank 1) solutions plus the best LCA, across all
    validity indices.
    """
    dist_by_index, lca_by_index = selected_pools(
        all_models, candidate_models, max_noise=max_noise, min_share=min_share
    )

    rows = []
    for col, label, _ in INDEX_SPEC:
        top = dist_by_index[col]
        for rank, tag in [(0, "Best"), (1, "Second-best")]:
            if len(top) > rank:
                r = top.iloc[rank]
                rows.append(
                    {
                        "tag": tag,
                        "index": label,
                        "model": r["model"],
                        "params": r["params"],
                        "n_clust": int(r["n_clust"]),
                    }
                )
        top_lca = lca_by_index[col]
        if len(top_lca) > 0:
            r = top_lca.iloc[0]
            rows.append(
                {
                    "tag": "Best LCA",
                    "index": label,
                    "model": r["model"],
                    "params": r["params"],
                    "n_clust": int(r["n_clust"]),
                }
            )

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["params_str"] = out["params"].astype(str)
    return out.drop_duplicates(subset=["model", "params_str", "n_clust"]).reset_index(
        drop=True
    )


@st.cache_data(show_spinner=False)
def cached_refit(run_key, model, params_str, n_clust, _df):
    """Cache re-fits per (run, solution) so reselecting is instant."""
    params = ast.literal_eval(params_str)
    return refit_labels(
        _df,
        model,
        params,
        n_clust,
        standardize=PIPE_CFG["standardize"],
        msrt=PIPE_CFG["msrt"],
        subtract_one=PIPE_CFG["subtract_one"],
    )


def solution_labels(all_models, row, run_key, df):
    """Labels of the fit the pipeline actually scored for a `best_solutions` row.

    k-means and StepMix are unseeded, so a re-fit can land on a different
    partition than the one behind the CVIs in the comparison table. Read the
    stored `pred_clust` instead; re-fit only for runs cached before it existed.
    """
    if "pred_clust" in all_models.columns:
        hit = all_models[
            (all_models["model"] == row["model"])
            & (all_models["params"] == row["params"])
            & (all_models["n_clust"] == row["n_clust"])
        ]
        if not hit.empty:
            return np.asarray(hit["pred_clust"].iloc[0])
    return cached_refit(run_key, row["model"], row["params_str"], row["n_clust"], df)


# --------------------------- sidebar form ---------------------------

st.title("Clustering robustness explorer")
st.caption(
    "Generate a synthetic cluster scenario, run the full robustness pipeline "
    "(LCA · K-means · AHC · HDBSCAN), and compare the best solutions."
)

defaults = SimConfig()
# Levels of the "Answer noise" slider (those of the benchmark sweep and a few more).
ANSWER_NOISE_LEVELS = [
    0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05,
    0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8,
]

with st.sidebar:
    st.header("Cluster scenario")
    n_samples = st.number_input("Samples", 50, 5000, defaults.n_samples, step=10)
    n_classes = st.number_input("True classes", 2, 12, defaults.n_classes, step=1)
    # The three kinds of features are entered separately and the total is
    # their sum, so the split can never exceed the number of features.
    n_informative = st.number_input(
        "Informative features", 1, 100, defaults.n_informative, step=1,
        help="Features that carry the class structure.",
    )
    n_redundant = st.number_input(
        "Redundant features", 0, 100, defaults.n_redundant, step=1,
        help="Linear combinations of the informative features: they repeat "
        "the class structure without adding any.",
    )
    n_noise_features = st.number_input(
        "Non-informative features", 0, 100,
        defaults.n_features - defaults.n_informative - defaults.n_redundant,
        step=1,
        help="Random features, unrelated to the classes.",
    )
    n_features = n_informative + n_redundant + n_noise_features
    st.caption(
        f"Total: **{n_features} features** = {n_informative} informative "
        f"+ {n_redundant} redundant + {n_noise_features} non-informative"
    )
    if n_features < 2:
        st.error("At least 2 features are needed.")
    n_clusters_per_class = st.number_input(
        "Clusters per class", 1, 5, defaults.n_clusters_per_class, step=1
    )
    class_sep = st.slider("Class separation", 0.1, 10.0, defaults.class_sep, step=0.1)
    # flip_y is not exposed: it only relabels points (features unchanged), so
    # the clustering problem is identical — the two noise options below
    # (random points, answer noise) change the features themselves.
    noise_prop = st.slider(
        "Random points proportion",
        0.0, 0.5, defaults.noise_prop, step=0.05,
        help="Share of samples replaced by uniform background points "
        "(no true class, shown as noise in the ground-truth plot).",
    )
    likert = st.checkbox("Bin to Likert {1..5}", value=defaults.likert)
    # Uneven levels: fine steps at the low end, where the degradation happens
    # (0.001 = one answer in a thousand), coarse ones up to 0.8.
    answer_noise = st.select_slider(
        "Answer noise",
        options=ANSWER_NOISE_LEVELS, value=defaults.answer_noise,
        disabled=not likert,
        help="Probability that each answer (one item of one respondent) is "
        "replaced by one of the four other Likert values, drawn uniformly. "
        "Every respondent keeps its true class; at 0.8 the answers no longer "
        "depend on it. Needs the Likert binning.",
    )
    random_state = st.number_input(
        "Random seed", 0, 9999, defaults.random_state, step=1
    )

    run_clicked = st.button(
        "▶ Run treatment", type="primary", use_container_width=True,
        disabled=n_features < 2,
    )

    st.header("Selection of best solutions")
    # Display-time setting: it filters the stored fits, so it is not part of
    # the cache key and changing it never triggers a new run.
    max_noise = st.slider(
        "HDBSCAN maximum noise (%)",
        0, 100, MAX_NOISE, step=5,
        help="HDBSCAN fits leaving more than this share of the sample as noise "
        "cannot be picked as a best solution (table, plotted solutions, "
        "similarity and best-fits grid). 100 removes the cap. Applies "
        "immediately to the loaded run, without re-running it.",
    )
    min_share = (
        st.slider(
            "Minimum cluster size (% of sample)",
            0.0, 10.0, 100 * MIN_CLUSTER_SHARE, step=0.5,
            help="A fit with a cluster smaller than this share of the sample "
            "cannot be picked as a best solution: it removes partitions that "
            "only isolate a few outliers. 0 removes the filter. Applies "
            "immediately to the loaded run, without re-running it.",
        )
        / 100
    )

data_cfg = dict(
    n_samples=int(n_samples),
    n_features=int(n_features),
    n_informative=int(n_informative),
    n_redundant=int(n_redundant),
    n_classes=int(n_classes),
    n_clusters_per_class=int(n_clusters_per_class),
    class_balance=None,
    flip_y=0.0,
    class_sep=float(class_sep),
    noise_prop=float(noise_prop),
    random_state=int(random_state),
    likert=bool(likert),
)
# Left out at 0, so the runs cached before the option keep their key.
if likert and answer_noise > 0:
    data_cfg["answer_noise"] = float(answer_noise)


# --------------------------- run / load ---------------------------

if run_clicked:
    key = config_key(data_cfg, PIPE_CFG)
    cached = (CACHE_DIR / f"{key}.pkl").exists()
    if cached:
        with st.spinner("Loading cached run…"):
            st.session_state["payload"] = run_or_load(data_cfg, PIPE_CFG)
    else:
        live = st.container()

        def preview(df, y_true):
            with live:
                st.caption(
                    "Generated cluster scenario (true classes) — treatment running…"
                )
                fig, _ = pca_scatter(df, y_true, title="Ground-truth classes")
                st.pyplot(fig)

        with st.spinner("Running treatment (this can take a while)…"):
            st.session_state["payload"] = run_or_load(
                data_cfg, PIPE_CFG, preview=preview
            )

# Sidebar: browse previously cached runs
with st.sidebar:
    st.header("Cached runs")
    runs = list_cached()
    if runs:
        labels = {
            f"{r['data_cfg']['n_classes']} cls · "
            f"{r['data_cfg']['n_samples']}×{r['data_cfg']['n_features']} · "
            f"sep={r['data_cfg']['class_sep']} · "
            f"rnd={r['data_cfg'].get('noise_prop', 0.0)} · "
            f"ans={r['data_cfg'].get('answer_noise', 0.0)} · [{r['key']}]": r["key"]
            for r in runs
        }
        pick = st.selectbox("Reload a run", ["—"] + list(labels.keys()))
        if pick != "—" and st.button("Load selected", use_container_width=True):
            chosen = labels[pick]
            st.session_state["payload"] = next(r for r in runs if r["key"] == chosen)
            st.session_state["payload"]["from_cache"] = True
        if st.button("🗑 Clear all cache", use_container_width=True):
            for p in CACHE_DIR.glob("*.pkl"):
                p.unlink()
            st.session_state.pop("payload", None)
            st.rerun()
    else:
        st.caption("No cached runs yet.")


# --------------------------- display ---------------------------

payload = st.session_state.get("payload")

if payload is None:
    st.info("Set a scenario in the sidebar, then click **Run treatment**.")
    st.stop()

df = payload["df"]
y_true = payload["y_true"]
result = payload["result"]
all_models = result["all_models"]

# Gap selection recomputed from the stored gap values (cheap, no re-fit), so
# cached runs follow the current selection rule and the minimum cluster size
# set in the sidebar. Runs cached before the labels were stored keep theirs.
if "pred_clust" in all_models.columns:
    candidates = select_candidates(all_models, result["gap_values"], min_share)
else:
    candidates = result["candidate_models"]

src_tag = "loaded from cache" if payload.get("from_cache") else "freshly computed"
st.success(
    f"Run `{payload['key']}` — {src_tag}. Dataset: {df.shape[0]} × {df.shape[1]}."
)
if candidates.empty:
    st.warning(
        "No k-means / AHC / LCA configuration scores better than the uniform "
        "null with clusters above the minimum size: the gap statistic finds no "
        "cluster structure in this dataset. Only HDBSCAN fits (which have no "
        "null test) can appear below."
    )

tab_clusters, tab_table, tab_similarity, tab_truth = st.tabs(
    [
        "Clusters",
        "Best-solution comparison",
        "Partition similarity",
        "Best fits vs true classes",
    ]
)

with tab_clusters:
    left, right = st.columns(2)
    with left:
        st.subheader("True configuration")
        fig_true, pca = pca_scatter(
            df, y_true, title="Ground-truth classes", figsize=(5, 3.75)
        )
        st.pyplot(fig_true, use_container_width=True)

    with right:
        st.subheader("Best / second-best solution")
        sols = best_solutions(all_models, candidates, max_noise, min_share)
        if sols.empty:
            st.caption("No gap-selectable solutions for this run.")
        else:
            sols["label"] = sols.apply(
                lambda r: f"{r['tag']} · {r['index']} · {r['model']} (n={r['n_clust']})",
                axis=1,
            )
            choice = st.selectbox("Solution to visualize", sols["label"].tolist())
            row = sols[sols["label"] == choice].iloc[0]
            with st.spinner("Loading selected solution…"):
                labels = solution_labels(all_models, row, payload["key"], df)
            fig_pred, _ = pca_scatter(
                df,
                labels,
                title=f"{row['model']} (n={int(row['n_clust'])})",
                pca=pca,
                figsize=(5, 3.75),
            )
            st.pyplot(fig_pred, use_container_width=True)

with tab_table:
    st.subheader("Model comparison — best & second-best by validity index")
    table = model_comparison_table(
        all_models,
        candidates,
        n_samples=len(df),
        max_noise=max_noise,
        min_share=min_share,
    )
    st.dataframe(
        table.set_index(["Section", "Clustering Validity Index"]),
        use_container_width=True,
    )
    st.download_button(
        "Download table (CSV)",
        table.to_csv(index=False).encode(),
        file_name=f"table_{payload['key']}_noise{max_noise}.csv",
        mime="text/csv",
    )

with tab_similarity:
    st.subheader("Partition similarity — average AMI of the best solutions")
    # Always recomputed from the stored label vectors (cheap, no re-fit) rather
    # than read from the cached result, so this tab uses the same selection
    # (`selected_pools`, including the HDBSCAN noise cap) as the table and the
    # dropdown even for runs cached under an older selection rule.
    if "pred_clust" in all_models.columns:
        similarity = partition_similarity(
            all_models,
            candidates,
            n_combo=PIPE_CFG["n_combo"],
            max_noise=max_noise,
            min_share=min_share,
        )
    else:
        similarity = None
        st.caption(
            "This run was cached before the partitions were stored — re-run the "
            "scenario to compare its partitions."
        )

    if similarity is None:
        pass
    elif similarity["best"] is None:
        st.caption("Fewer than two distinct best partitions — nothing to compare.")
    else:
        best = similarity["best"]
        n_shown = min(similarity["n_combo"], len(similarity["pool"]))
        if similarity["partial"]:
            st.warning(
                f"Only {len(similarity['pool'])} distinct best partitions available "
                f"(fewer than the requested combination size of "
                f"{similarity['n_combo']}); the average AMI is computed over all "
                f"of them."
            )
        col_mean, col_min = st.columns(2)
        col_mean.metric(
            f"Highest average AMI ({n_shown}-partition combination)",
            f"{best['ami']:.3f}",
        )
        col_min.metric(
            "Weakest pair within that combination (min AMI)",
            f"{best['ami_min']:.3f}",
        )
        st.markdown(
            f"**Indicators kept:** {best['indices']}  \n"
            f"**Solutions:** {best['members']}"
        )
        merged_rows = similarity["pool"][
            similarity["pool"]["duplicates"].apply(len) > 0
        ]
        for _, row in merged_rows.iterrows():
            st.info(
                f"{' and '.join(row['duplicates'])} produced the same partition "
                f"as {row['label']} (identical labels up to renumbering); they "
                f"were merged into a single pool entry so duplicated solutions "
                f"do not inflate the average AMI."
            )

        st.markdown(f"**All {n_shown}-partition combinations**")
        st.dataframe(
            similarity["combos"].rename(
                columns={
                    "members": "Solutions",
                    "indices": "Validity indices",
                    "ami": "Average AMI",
                    "ami_min": "Min pairwise AMI",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("**Pairwise AMI between best partitions**")
        st.dataframe(similarity["pairwise_ami"].round(3), use_container_width=True)

    st.caption(
        "Pool: the best distance-based solution (k-means / AHC / HDBSCAN) per "
        "validity index; solutions with identical partitions (across indices "
        "or parameter settings) are merged. AMI (chance-corrected: "
        "1 = identical, ~0 = chance-level, <0 = worse than chance) is computed "
        "on the stored pipeline labels; HDBSCAN noise counts as its own cluster."
    )

with tab_truth:
    st.subheader("Best fit of each algorithm per validity index vs true classes (NMI)")
    # Computed from the stored label vectors (cheap, no re-fit), on the same
    # solutions as the table and the dropdown (`selected_pools`).
    if "pred_clust" in all_models.columns:
        # Standardized data, as the pipeline builds it for the distance-based
        # models: the LCA fit is re-scored on it so all algorithms rank on one scale.
        data_n = StandardScaler().fit_transform(df) if PIPE_CFG["standardize"] else df
        grid = best_fits_nmi(
            all_models,
            candidates,
            y_true=y_true,
            max_noise=max_noise,
            min_share=min_share,
            data_n=data_n,
        )
        fits = grid["fits"]
    else:
        fits = None

    if fits is None:
        st.caption(
            "This run was cached before the partitions were stored — re-run the "
            "scenario to compare its fits."
        )
    elif fits.empty:
        st.caption("No eligible fit for this run.")
    else:
        groups = fits["index_key"].tolist()
        if TRUTH_LABEL in grid["nmi"].index:
            groups = [TRUTH_LABEL] + groups
        st.pyplot(nmi_heatmap(grid["nmi"], groups=groups), use_container_width=False)

        st.markdown("**Agreement of each fit with the true classes**")
        st.dataframe(
            fits.assign(
                model=fits["model"].map(
                    {"kmeans": "K-means", "AHC": "AHC", "HDBSCAN": "HDBSCAN", "latent": "LCA"}
                ),
                params=fits["params"].astype(str),
            )[
                ["index", "model", "rank", "n_clust", "noise", "score"]
                + [c for c in ["nmi_truth", "nmi_truth_classes"] if c in fits.columns]
                + ["params"]
            ]
            .sort_values(
                "nmi_truth" if "nmi_truth" in fits.columns else "index",
                ascending=False,
                kind="stable",
            )
            .rename(
                columns={
                    "index": "Validity index",
                    "rank": "Rank within index",
                    "model": "Algorithm",
                    "n_clust": "Clusters Nb",
                    "score": "Index score",
                    "noise": "Noise (%)",
                    "nmi_truth": "NMI with true classes",
                    "nmi_truth_classes": "NMI without random points",
                    "params": "Parameters",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        with st.expander("Pairwise NMI matrix (table)"):
            st.dataframe(grid["nmi"].round(3), use_container_width=True)

    st.caption(
        "For each validity index, the best fit of each algorithm (the solutions "
        "of the comparison table: gap-selected k-means / AHC / LCA; HDBSCAN with at "
        f"most {max_noise}% noise), compared with each other and with the true classes. "
        "'Rank within index' orders the four algorithms on the index value "
        "(1 = top fit of the index); for it the LCA index value is recomputed on the "
        "standardized data, like the other algorithms (the comparison table keeps "
        "the raw-data values). 'Noise (%)' is the share of the sample a fit leaves "
        "unclassified: the index score only describes the remaining points. NMI runs from 0 to 1 (1 = identical) and is not corrected for chance, "
        "so unrelated partitions score above 0, more so with many clusters; it is "
        "computed on the stored pipeline labels; noise points (HDBSCAN noise, "
        "random points of the scenario) count as their own cluster, so with "
        "random points k-means / AHC / LCA cannot reach 1 against the true "
        "classes: the 'NMI without random points' column scores the same fits "
        "on the points that have a true class. Identical partitions are not "
        "merged: two algorithms reaching the same partition, or an algorithm "
        "whose best fit is the same for several indices, appear once each."
    )
