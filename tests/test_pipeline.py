"""The whole pipeline (`process_dataset`) on data whose classes are known.

One run, shared by all the tests of this file (about 10 seconds): 200
respondents in 3 well separated classes, 6 Likert items, k from 1 to 6, 8
random datasets for the gap statistic, without HDBSCAN.

These tests are marked `slow`: `./run_test.sh --fast` skips them.

What is asserted on the number of clusters, and why only that. On this draw
of the data (`random_state=1`: the true partition has a silhouette of 0.75)
and on another one (`random_state=4`), over 5 runs each with different
random seeds, the gap statistic chose k=3

- for the silhouette, Calinski-Harabasz and Davies-Bouldin,
- with each of the 9 k-means settings, with Ward's AHC and with LCA,

without exception. These are the cases asserted. Dunn, and the other AHC
linkages (single linkage, Hamming distance...), did not always choose 3 and
are not asserted. On a less clear-cut draw (`random_state=0`, silhouette of
the true partition 0.47) the silhouette itself chose 3 for only 4 of the 9
k-means settings: the result below is about clear-cut classes, not about
the method in general.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from process_dataset import process_dataset
from src.data_gen import SimConfig, generate_clusters
from src.model_eval import sil_score
from src.model_select import select_candidates
from src.model_similarity import partition_similarity
from src.tooling import selected_pools

pytestmark = pytest.mark.slow

MAX_CLUST = 6
N_KMEANS_CONFIGS = 9   # 3 distances x 3 kinds of centre
N_AHC_CONFIGS = 13     # 4 distances x 3 linkages + Ward
WARD = {"dist": "euclidean", "link": "ward"}

RELIABLE_INDICES = ["silhouette", "calinski_harabasz", "davies_bouldin"]


@pytest.fixture(scope="module")
def survey():
    """200 respondents, 6 Likert items, 3 well separated classes."""
    config = SimConfig(
        n_samples=200, n_features=6, n_informative=6, n_classes=3,
        class_sep=5.0, flip_y=0.0, random_state=1,
    )
    return generate_clusters(config)


@pytest.fixture(scope="module")
def result(survey):
    np.random.seed(0)
    data, _ = survey
    return process_dataset(
        data, max_clust=MAX_CLUST, gap_iters=8, n_jobs=1,
        run_hdbscan=False, verbose=False,
    )


def selected_k(result, index, model):
    """`{setting: [k selected by the gap statistic for this index]}` for the
    settings of one algorithm."""
    candidates = result["candidate_models"]
    flagged = candidates[(candidates["model"] == model) & (candidates[f"{index}_gap"] == 1)]
    chosen = {}
    for _, row in flagged.iterrows():
        chosen.setdefault(str(row["params"]), []).append(int(row["n_clust"]))
    return chosen


def stored_fit(result, row):
    """The row of `all_models` behind a selected solution."""
    fits = result["all_models"]
    match = fits[
        (fits["model"] == row["model"])
        & (fits["params"] == row["params"])
        & (fits["n_clust"] == row["n_clust"])
    ]
    return match.iloc[0]


# --------------------------------------------------------------------------
# The gap statistic selects the true number of classes
# --------------------------------------------------------------------------

@pytest.mark.parametrize("index", RELIABLE_INDICES)
def test_every_kmeans_setting_selects_three_clusters(index, result):
    """One k per setting, and it is 3, for each of the 9 settings."""
    chosen = selected_k(result, index, "kmeans")

    assert len(chosen) == N_KMEANS_CONFIGS
    assert all(k == [3] for k in chosen.values()), chosen


@pytest.mark.parametrize("index", RELIABLE_INDICES)
def test_lca_selects_three_classes(index, result):
    chosen = selected_k(result, index, "latent")

    assert list(chosen.values()) == [[3]]


@pytest.mark.parametrize("index", RELIABLE_INDICES)
def test_ward_selects_three_clusters(index, result):
    chosen = selected_k(result, index, "AHC")

    assert chosen[str(WARD)] == [3]


@pytest.mark.parametrize("algorithm", ["kmeans", "AHC", "latent"])
def test_best_silhouette_solution_is_the_true_partition(algorithm, result, survey):
    """The solution the comparison table shows for each algorithm."""
    _, classes = survey
    distance, lca = selected_pools(result["all_models"], result["candidate_models"])
    pool = lca["silhouette"] if algorithm == "latent" else distance["silhouette"]

    best = pool[pool["model"] == algorithm].iloc[0]
    labels = stored_fit(result, best)["pred_clust"]

    assert best["n_clust"] == 3
    assert adjusted_rand_score(classes, labels) > 0.95


# --------------------------------------------------------------------------
# The gap statistic itself
# --------------------------------------------------------------------------

def test_null_has_a_spread_for_every_index_and_k(result):
    """s > 0 wherever the index is defined (k >= 2): the random datasets
    differ from one another."""
    gaps = result["gap_values"]
    defined = gaps[gaps["n_clust"] >= 2]

    for index in ("silhouette", "calinski_harabasz", "davies_bouldin", "dunn"):
        assert (defined[f"{index}_s"] > 0).all(), index


def test_three_classes_beat_the_null_and_one_class_has_no_gap(result):
    """LCA: at k=3 the silhouette gap is above its null spread; at k=1 no
    index is defined, so there is no gap."""
    gaps = result["gap_values"]
    lca = gaps[gaps["model"] == "latent"].set_index("n_clust")

    assert lca.loc[3, "silhouette_gs"] > lca.loc[3, "silhouette_s"]
    assert np.isnan(lca.loc[1, "silhouette_gs"])


# --------------------------------------------------------------------------
# The tables returned
# --------------------------------------------------------------------------

def test_result_has_the_four_tables(result):
    assert set(result) == {"all_models", "candidate_models", "gap_values", "similarity"}


def test_every_configuration_is_fitted_for_every_k(result):
    """LCA and AHC from k=1, k-means from k=2."""
    fits_per_algorithm = result["all_models"]["model"].value_counts().to_dict()

    assert fits_per_algorithm == {
        "latent": MAX_CLUST,
        "kmeans": N_KMEANS_CONFIGS * (MAX_CLUST - 1),
        "AHC": N_AHC_CONFIGS * MAX_CLUST,
    }


def test_gap_is_computed_for_every_configuration_and_k(result):
    """From k=2 for k-means and AHC, from k=1 for LCA."""
    gaps_per_algorithm = result["gap_values"]["model"].value_counts().to_dict()

    assert gaps_per_algorithm == {
        "latent": MAX_CLUST,
        "kmeans": N_KMEANS_CONFIGS * (MAX_CLUST - 1),
        "AHC": N_AHC_CONFIGS * (MAX_CLUST - 1),
    }


def test_every_fit_stores_a_label_for_each_respondent(result):
    assert (result["all_models"]["pred_clust"].apply(len) == 200).all()


def test_candidates_are_the_selection_applied_to_the_stored_tables(result):
    """Stage 3 reads nothing but `all_models` and `gap_values`, with the
    default settings: the app and the benchmark re-run it on cached results."""
    rebuilt = select_candidates(result["all_models"], result["gap_values"])

    pd.testing.assert_frame_equal(rebuilt, result["candidate_models"])


def test_similarity_is_the_one_of_the_selected_partitions(result):
    """Stage 4 is `partition_similarity` on the two tables above."""
    recomputed = partition_similarity(result["all_models"], result["candidate_models"])
    stored = result["similarity"]

    assert not stored["pool"].empty
    assert list(stored["pool"]["label"]) == list(recomputed["pool"]["label"])
    pd.testing.assert_frame_equal(stored["pairwise_ami"], recomputed["pairwise_ami"])


# --------------------------------------------------------------------------
# Each kind of model is scored on the data it was fitted on
# (which data each stage receives is tested in `test_pipeline_inputs.py`)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("model", ["kmeans", "AHC"])
def test_distance_models_are_scored_on_the_standardized_data(model, result, survey):
    data, _ = survey
    standardized = StandardScaler().fit_transform(data)
    fits = result["all_models"]
    fit = fits[(fits["model"] == model) & (fits["n_clust"] == 3)].iloc[0]

    on_standardized = sil_score(standardized, fit["pred_clust"])
    on_raw = sil_score(data.to_numpy(), fit["pred_clust"])

    assert fit["silhouette"] == pytest.approx(on_standardized)
    assert fit["silhouette"] != pytest.approx(on_raw, abs=1e-6)


def test_lca_is_scored_on_the_answers_not_on_the_standardized_data(result, survey):
    data, _ = survey
    standardized = StandardScaler().fit_transform(data)
    fits = result["all_models"]
    lca = fits[(fits["model"] == "latent") & (fits["n_clust"] == 3)].iloc[0]

    on_answers = sil_score(data.to_numpy(), lca["pred_clust"])
    on_standardized = sil_score(standardized, lca["pred_clust"])

    assert lca["silhouette"] == pytest.approx(on_answers)
    assert lca["silhouette"] != pytest.approx(on_standardized, abs=1e-6)
