"""Agreement between partitions (`src/model_similarity.py`).

- `partition_similarity`: takes the best distance solution of each validity
  index and scores how much these partitions agree, with the AMI (adjusted
  mutual information: 1 = same partition, about 0 = no more agreement than
  by chance);
- `best_fits_nmi`: the best fit of each algorithm for each index, compared
  with each other and with the true classes, with the NMI (1 = same
  partition, 0 = unrelated; not corrected for chance).

The partitions are written by hand on 120 points. Three of them are unrelated
by construction: knowing the cluster of a point in one tells nothing about
its cluster in the others.

    point      0  1  2  3  4  5  6  7  8  9 10 11 ...
    HALVES     0  1  0  1  0  1  0  1  0  1  0  1     i % 2
    PAIRS      0  0  1  1  0  0  1  1  0  0  1  1     (i // 2) % 2
    THIRDS     0  0  0  0  1  1  1  1  2  2  2  2     (i // 4) % 3
"""

import numpy as np
import pytest
from sklearn.metrics import adjusted_mutual_info_score, normalized_mutual_info_score

from helpers import (
    AHC,
    HDBSCAN,
    HDBSCAN_LARGE,
    KMEANS,
    KMEANS_MANHATTAN,
    LCA,
    LCA_CONTINUOUS,
    TOY_LABELS,
    TOY_POINTS,
    candidates_table,
    fit_row,
    models_table,
)
from src.tooling import model_comparison_table
from src.model_similarity import (
    TRUTH_LABEL,
    _canonical,
    best_fits_nmi,
    partition_similarity,
)

POINTS = np.arange(120)
HALVES = POINTS % 2
PAIRS = (POINTS // 2) % 2
THIRDS = (POINTS // 4) % 3

# Value that makes a fit the best one of an index (the others are at 0.5).
TOP = {"silhouette": 0.9, "calinski_harabasz": 0.9, "davies_bouldin": 0.1, "dunn": 0.9}


def moved(labels, points):
    """`labels` with the given points sent to the next cluster: a close partition."""
    changed = labels.copy()
    changed[points] = (changed[points] + 1) % (labels.max() + 1)
    return changed


def tables_where_best_is(**best):
    """`(all_models, candidate_models)` where the best distance solution of each
    index is the one given: `silhouette=("kmeans", KMEANS, labels)`.

    Each fit gets the top value on its index (0.5 elsewhere) and, for k-means
    and AHC, the gap flag of that index only. A fit is one setting of an
    algorithm at one number of clusters: the same setting can be the best
    for two indices with different k, as in real runs.
    """
    fits = {}
    for index, (model, params, labels) in best.items():
        fit = fits.setdefault(
            (model, str(params), len(set(labels))),
            {"row": fit_row(model, params, labels), "indices": []},
        )
        fit["row"][index] = TOP[index]
        fit["indices"].append(index)
    all_models = models_table(*[fit["row"] for fit in fits.values()])
    candidates = candidates_table(
        *[
            (fit["row"], fit["indices"])
            for fit in fits.values()
            if fit["row"]["model"] != "HDBSCAN"
        ]
    )
    return all_models, candidates


# --------------------------------------------------------------------------
# Same partition, whatever the cluster numbers
# --------------------------------------------------------------------------

def test_canonical_form_numbers_the_clusters_by_order_of_appearance():
    assert _canonical([5, 5, 2, -1, 2]) == (0, 0, 1, 2, 1)


def test_two_numberings_of_one_partition_have_the_same_canonical_form():
    assert _canonical([0, 0, 1, 2]) == _canonical([2, 2, 0, 1])
    assert _canonical([0, 0, 1, 2]) != _canonical([0, 1, 1, 2])


# --------------------------------------------------------------------------
# partition_similarity: the pool of partitions
# --------------------------------------------------------------------------

def test_pool_holds_the_best_distance_solution_of_each_index():
    tables = tables_where_best_is(
        silhouette=("kmeans", KMEANS, HALVES),
        calinski_harabasz=("AHC", AHC, PAIRS),
        davies_bouldin=("kmeans", KMEANS_MANHATTAN, THIRDS),
    )

    pool = partition_similarity(*tables)["pool"]

    assert list(pool["label"]) == ["K-means (n=2)", "AHC (n=2)", "K-means (n=3)"]
    assert list(pool["indices"]) == [
        ["Silhouette (SL)"], ["Calinski-Harab. (CH)"], ["Davies-Bouldin (DB)"]
    ]


def test_a_fit_chosen_by_two_indices_is_one_partition():
    tables = tables_where_best_is(
        silhouette=("kmeans", KMEANS, HALVES),
        dunn=("kmeans", KMEANS, HALVES),
        calinski_harabasz=("AHC", AHC, PAIRS),
    )

    pool = partition_similarity(*tables)["pool"]

    assert len(pool) == 2
    assert pool["indices"].iloc[0] == ["Silhouette (SL)", "Generalized Dunn (GD43)"]


def test_two_algorithms_reaching_the_same_partition_are_merged():
    """AHC finds the k-means partition with other cluster numbers: one entry,
    so that the pair does not count as a perfect agreement."""
    same_with_other_numbers = 1 - HALVES
    tables = tables_where_best_is(
        silhouette=("kmeans", KMEANS, HALVES),
        calinski_harabasz=("AHC", AHC, same_with_other_numbers),
        davies_bouldin=("kmeans", KMEANS_MANHATTAN, THIRDS),
    )

    pool = partition_similarity(*tables)["pool"]

    assert list(pool["label"]) == ["K-means (n=2)", "K-means (n=3)"]
    assert pool["indices"].iloc[0] == ["Silhouette (SL)", "Calinski-Harab. (CH)"]
    assert len(pool["duplicates"].iloc[0]) == 1
    assert pool["duplicates"].iloc[0][0].startswith("AHC (n=2)")


def test_hdbscan_noise_counts_as_one_more_cluster():
    """HDBSCAN: two clusters and noise. k-means: the same two clusters and a
    third one holding exactly the noise points. Same partition."""
    hdbscan_labels = HALVES.copy()
    hdbscan_labels[:20] = -1
    kmeans_labels = HALVES.copy()
    kmeans_labels[:20] = 2
    tables = tables_where_best_is(
        silhouette=("kmeans", KMEANS, kmeans_labels),
        davies_bouldin=("HDBSCAN", HDBSCAN, hdbscan_labels),
    )

    pool = partition_similarity(*tables, max_noise=None)["pool"]

    assert len(pool) == 1


def test_labels_are_those_of_the_k_selected_by_each_index():
    """One k-means setting, selected with 2 clusters by the silhouette and
    with 3 clusters by Calinski-Harabasz: two partitions, each with the
    labels of its own k (here unrelated, so their AMI is about 0)."""
    tables = tables_where_best_is(
        silhouette=("kmeans", KMEANS, HALVES),
        calinski_harabasz=("kmeans", KMEANS, THIRDS),
    )

    result = partition_similarity(*tables)

    assert list(result["pool"]["label"]) == ["K-means (n=2)", "K-means (n=3)"]
    assert result["pairwise_ami"].iloc[0, 1] == pytest.approx(
        adjusted_mutual_info_score(HALVES, THIRDS)
    )


def test_noise_points_weigh_on_the_ami():
    """HDBSCAN finds the three k-means clusters but leaves 12 points as
    noise. On the points it clusters the two partitions are identical; with
    the noise counted as a fourth cluster their AMI is below 1."""
    with_noise = THIRDS.copy()
    with_noise[:12] = -1
    tables = tables_where_best_is(
        silhouette=("kmeans", KMEANS, THIRDS),
        davies_bouldin=("HDBSCAN", HDBSCAN, with_noise),
    )

    ami = partition_similarity(*tables)["pairwise_ami"].iloc[0, 1]

    assert ami == pytest.approx(adjusted_mutual_info_score(THIRDS, with_noise))
    assert ami < 0.95


def test_similarity_leaves_out_an_hdbscan_fit_with_too_much_noise():
    """24 noise points out of 120 (20%): over the default cap of 15%."""
    too_noisy = HALVES.copy()
    too_noisy[:24] = -1
    tables = tables_where_best_is(
        silhouette=("kmeans", KMEANS, THIRDS),
        davies_bouldin=("HDBSCAN", HDBSCAN, too_noisy),
    )

    by_default = partition_similarity(*tables)["pool"]
    with_a_cap_of_30 = partition_similarity(*tables, max_noise=30)["pool"]

    assert list(by_default["label"]) == ["K-means (n=3)"]
    assert list(with_a_cap_of_30["label"]) == ["K-means (n=3)", "HDBSCAN (n=2)"]


def test_similarity_leaves_out_a_fit_with_a_tiny_cluster():
    """AHC isolates one point of the 120: under the minimum share of 1%."""
    one_point_apart = np.array([1] + [0] * 119)
    tables = tables_where_best_is(
        silhouette=("kmeans", KMEANS, THIRDS),
        calinski_harabasz=("AHC", AHC, one_point_apart),
    )

    by_default = partition_similarity(*tables)["pool"]
    without_minimum = partition_similarity(*tables, min_share=0)["pool"]

    assert list(by_default["label"]) == ["K-means (n=3)"]
    assert list(without_minimum["label"]) == ["K-means (n=3)", "AHC (n=2)"]


def test_two_partitions_with_the_same_name_are_told_apart():
    tables = tables_where_best_is(
        silhouette=("kmeans", KMEANS, HALVES),
        calinski_harabasz=("kmeans", KMEANS_MANHATTAN, PAIRS),
    )

    pool = partition_similarity(*tables)["pool"]

    assert list(pool["label"]) == ["K-means (n=2)", "K-means (n=2) #2"]


# --------------------------------------------------------------------------
# partition_similarity: the AMI
# --------------------------------------------------------------------------

def test_ami_of_unrelated_partitions_is_about_zero():
    tables = tables_where_best_is(
        silhouette=("kmeans", KMEANS, HALVES),
        calinski_harabasz=("AHC", AHC, THIRDS),
    )

    ami = partition_similarity(*tables)["pairwise_ami"]

    assert ami.loc["K-means (n=2)", "AHC (n=3)"] == pytest.approx(0, abs=0.02)


def test_ami_gives_no_credit_for_agreement_by_chance():
    """Two random partitions in 20 clusters overlap by accident: their NMI is
    far from 0, and it grows with the number of clusters. The AMI removes
    what chance alone produces and stays about 0. This is why the similarity
    step uses the AMI.
    """
    rng = np.random.default_rng(0)
    random_a = rng.integers(0, 20, size=120)
    random_b = rng.integers(0, 20, size=120)
    tables = tables_where_best_is(
        silhouette=("kmeans", KMEANS, random_a),
        calinski_harabasz=("AHC", AHC, random_b),
    )

    ami = partition_similarity(*tables)["pairwise_ami"]

    assert normalized_mutual_info_score(random_a, random_b) > 0.3
    assert ami.iloc[0, 1] == pytest.approx(0, abs=0.1)


def test_ami_matrix_is_symmetric_with_ones_on_the_diagonal():
    tables = tables_where_best_is(
        silhouette=("kmeans", KMEANS, THIRDS),
        calinski_harabasz=("AHC", AHC, moved(THIRDS, [0, 1, 2, 3, 4, 5])),
        davies_bouldin=("kmeans", KMEANS_MANHATTAN, HALVES),
    )

    ami = partition_similarity(*tables)["pairwise_ami"]

    assert np.allclose(ami, ami.T)
    assert np.allclose(np.diag(ami), 1)


def test_ami_is_higher_for_close_partitions_than_for_unrelated_ones():
    """AHC moves 6 of the 120 points of the k-means partition."""
    tables = tables_where_best_is(
        silhouette=("kmeans", KMEANS, THIRDS),
        calinski_harabasz=("AHC", AHC, moved(THIRDS, [0, 1, 2, 3, 4, 5])),
        davies_bouldin=("kmeans", KMEANS_MANHATTAN, HALVES),
    )

    ami = partition_similarity(*tables)["pairwise_ami"]

    close = ami.loc["K-means (n=3)", "AHC (n=3)"]
    unrelated = ami.loc["K-means (n=3)", "K-means (n=2)"]
    assert 0.7 < close < 1
    assert unrelated < 0.05
    assert close == pytest.approx(
        adjusted_mutual_info_score(THIRDS, moved(THIRDS, [0, 1, 2, 3, 4, 5]))
    )


# --------------------------------------------------------------------------
# partition_similarity: the combinations
# --------------------------------------------------------------------------

@pytest.fixture
def three_close_one_unrelated():
    """Four partitions: three variants of THIRDS and the unrelated HALVES."""
    return tables_where_best_is(
        silhouette=("kmeans", KMEANS, THIRDS),
        calinski_harabasz=("AHC", AHC, moved(THIRDS, [0, 1, 2, 3, 4, 5])),
        davies_bouldin=("HDBSCAN", HDBSCAN, moved(THIRDS, [60, 61, 62, 63, 64, 65])),
        dunn=("kmeans", KMEANS_MANHATTAN, HALVES),
    )


def test_best_combination_is_the_three_partitions_that_agree(three_close_one_unrelated):
    result = partition_similarity(*three_close_one_unrelated, n_combo=3)

    assert result["best"]["members"] == "K-means (n=3) + AHC (n=3) + HDBSCAN (n=3)"
    assert len(result["combos"]) == 4  # 3 partitions among 4
    assert not result["partial"]


def test_combination_scores_are_the_mean_and_the_minimum_of_its_pairs(
    three_close_one_unrelated,
):
    result = partition_similarity(*three_close_one_unrelated, n_combo=3)
    ami = result["pairwise_ami"]
    pairs = [
        ami.loc["K-means (n=3)", "AHC (n=3)"],
        ami.loc["K-means (n=3)", "HDBSCAN (n=3)"],
        ami.loc["AHC (n=3)", "HDBSCAN (n=3)"],
    ]

    assert result["best"]["ami"] == pytest.approx(np.mean(pairs))
    assert result["best"]["ami_min"] == pytest.approx(np.min(pairs))


def test_best_combination_has_the_highest_mean_not_the_highest_minimum():
    """Four variants of one partition (points moved to the next cluster):

        A  the partition itself
        B  5 points moved                 very close to A
        C  55 other points moved          far from A and B
        D  35 of these 55 points moved    in between

    A + B + D has the highest mean AMI (0.54) thanks to the pair A-B. Its
    weakest pair (0.32) is weaker than the weakest pair of A + C + D (0.36),
    whose mean is lower (0.46). The best combination is the first one.
    """
    a = THIRDS
    b = moved(THIRDS, np.arange(5))
    c = moved(THIRDS, np.arange(60, 115))
    d = moved(THIRDS, np.arange(60, 95))
    tables = tables_where_best_is(
        silhouette=("kmeans", KMEANS, a),
        calinski_harabasz=("AHC", AHC, b),
        davies_bouldin=("HDBSCAN", HDBSCAN, c),
        dunn=("kmeans", KMEANS_MANHATTAN, d),
    )

    result = partition_similarity(*tables, n_combo=3)
    combos = result["combos"]
    highest_minimum = combos.sort_values("ami_min", ascending=False).iloc[0]

    assert result["best"]["members"] == "K-means (n=3) + AHC (n=3) + K-means (n=3) #2"
    assert highest_minimum["members"] == "K-means (n=3) + HDBSCAN (n=3) + K-means (n=3) #2"
    assert result["best"]["ami"] > highest_minimum["ami"]


def test_combinations_are_listed_best_first(three_close_one_unrelated):
    scores = partition_similarity(*three_close_one_unrelated, n_combo=3)["combos"]["ami"]

    assert list(scores) == sorted(scores, reverse=True)


def test_pairs_can_be_scored_instead_of_triplets(three_close_one_unrelated):
    result = partition_similarity(*three_close_one_unrelated, n_combo=2)

    assert len(result["combos"]) == 6  # 2 partitions among 4
    assert "K-means (n=2)" not in result["best"]["members"]


def test_a_pool_smaller_than_the_combination_is_scored_whole():
    """Two distinct partitions for triplets: the pair is scored, flagged partial."""
    tables = tables_where_best_is(
        silhouette=("kmeans", KMEANS, HALVES),
        calinski_harabasz=("AHC", AHC, PAIRS),
    )

    result = partition_similarity(*tables, n_combo=3)

    assert result["partial"]
    assert result["best"]["members"] == "K-means (n=2) + AHC (n=2)"


def test_no_combination_with_a_single_partition():
    tables = tables_where_best_is(silhouette=("kmeans", KMEANS, HALVES))

    result = partition_similarity(*tables)

    assert result["best"] is None
    assert result["combos"].empty
    assert len(result["pool"]) == 1


def test_lca_stays_out_of_the_similarity_pool():
    """The similarity is about the distance-based solutions: a selected LCA
    model alone gives an empty pool."""
    lca_only = fit_row("latent", LCA, HALVES)
    result = partition_similarity(
        models_table(lca_only), candidates_table((lca_only, ["silhouette"]))
    )

    assert result["best"] is None
    assert result["pool"].empty


# --------------------------------------------------------------------------
# best_fits_nmi: the grid of best fits and the true classes
# --------------------------------------------------------------------------

@pytest.fixture
def silhouette_fits():
    """Three gap-selected fits for the silhouette; the true classes are THIRDS.

                 partition                     silhouette
    k-means      the true classes, renumbered  0.8
    AHC          HALVES (unrelated)            0.6
    LCA          the true classes              0.7
    """
    renumbered = np.array([2, 0, 1])[THIRDS]
    kmeans = fit_row("kmeans", KMEANS, renumbered, silhouette=0.8)
    ahc = fit_row("AHC", AHC, HALVES, silhouette=0.6)
    lca = fit_row("latent", LCA, THIRDS, silhouette=0.7)
    all_models = models_table(kmeans, ahc, lca)
    candidates = candidates_table(
        (kmeans, ["silhouette"]), (ahc, ["silhouette"]), (lca, ["silhouette"])
    )
    return all_models, candidates


def test_grid_has_the_best_fit_of_each_algorithm(silhouette_fits):
    """In the fixed order k-means, AHC, HDBSCAN, LCA, named after their index."""
    fits = best_fits_nmi(*silhouette_fits)["fits"]

    assert list(fits["label"]) == [
        "SL · K-means (n=3)", "SL · AHC (n=2)", "SL · LCA (n=3)"
    ]


def test_grid_lists_the_algorithms_in_a_fixed_order_whatever_their_scores():
    """k-means, AHC, HDBSCAN, LCA: here from the lowest silhouette to the
    highest, and entered in the tables in another order."""
    lca = fit_row("latent", LCA, THIRDS, silhouette=0.9)
    hdbscan = fit_row("HDBSCAN", HDBSCAN, PAIRS, silhouette=0.8)
    ahc = fit_row("AHC", AHC, HALVES, silhouette=0.7)
    kmeans = fit_row("kmeans", KMEANS, THIRDS, silhouette=0.6)
    all_models = models_table(lca, hdbscan, ahc, kmeans)
    candidates = candidates_table(
        (lca, ["silhouette"]), (ahc, ["silhouette"]), (kmeans, ["silhouette"])
    )

    fits = best_fits_nmi(all_models, candidates)["fits"]
    silhouette_fits = fits[fits["index_key"] == "silhouette"]

    assert list(silhouette_fits["model"]) == ["kmeans", "AHC", "HDBSCAN", "latent"]
    assert list(silhouette_fits["rank"]) == [4, 3, 2, 1]


def test_grid_shows_the_best_lca_model_only():
    """Two gap-selected LCA models for the silhouette (0.3 and 0.6): the
    grid has one LCA entry, the one at 0.6."""
    worse = fit_row("latent", LCA, THIRDS, silhouette=0.3)
    better = fit_row("latent", LCA_CONTINUOUS, PAIRS, silhouette=0.6)
    all_models = models_table(worse, better)
    candidates = candidates_table((worse, ["silhouette"]), (better, ["silhouette"]))

    fits = best_fits_nmi(all_models, candidates)["fits"]

    assert list(fits["label"]) == ["SL · LCA (n=2)"]
    assert fits["score"].iloc[0] == 0.6


def test_grid_reads_the_labels_of_the_k_selected_by_each_index():
    """One k-means setting, selected with 2 clusters by the silhouette and
    with 3 by Calinski-Harabasz; the true classes are THIRDS."""
    tables = tables_where_best_is(
        silhouette=("kmeans", KMEANS, HALVES),
        calinski_harabasz=("kmeans", KMEANS, THIRDS),
    )

    fits = best_fits_nmi(*tables, y_true=THIRDS)["fits"]
    nmi_truth = dict(zip(fits["label"], fits["nmi_truth"]))

    assert nmi_truth["SL · K-means (n=2)"] == pytest.approx(0, abs=1e-9)
    assert nmi_truth["CH · K-means (n=3)"] == pytest.approx(1)


def test_noise_points_weigh_on_the_nmi():
    """HDBSCAN finds the three true classes but leaves 12 points as noise:
    counted as a fourth cluster, they keep its NMI with the truth below 1."""
    with_noise = THIRDS.copy()
    with_noise[:12] = -1
    all_models = models_table(fit_row("HDBSCAN", HDBSCAN, with_noise))

    fit = best_fits_nmi(all_models, candidates_table(), y_true=THIRDS)["fits"].iloc[0]

    assert fit["nmi_truth"] == pytest.approx(normalized_mutual_info_score(THIRDS, with_noise))
    assert fit["nmi_truth"] < 0.95


def test_grid_applies_the_noise_cap_and_the_minimum_share():
    """An HDBSCAN fit with 20% of noise and an AHC fit that isolates one
    point: neither is in the grid by default, both are when the cap and the
    minimum share are lifted."""
    too_noisy = HALVES.copy()
    too_noisy[:24] = -1
    one_point_apart = np.array([1] + [0] * 119)
    hdbscan = fit_row("HDBSCAN", HDBSCAN, too_noisy)
    ahc = fit_row("AHC", AHC, one_point_apart)
    kmeans = fit_row("kmeans", KMEANS, THIRDS)
    all_models = models_table(hdbscan, ahc, kmeans)
    candidates = candidates_table((ahc, ["silhouette"]), (kmeans, ["silhouette"]))

    def models_in_the_grid(**caps):
        fits = best_fits_nmi(all_models, candidates, **caps)["fits"]
        return set(fits[fits["index_key"] == "silhouette"]["model"])

    assert models_in_the_grid() == {"kmeans"}
    assert models_in_the_grid(max_noise=None) == {"kmeans", "HDBSCAN"}
    assert models_in_the_grid(min_share=0) == {"kmeans", "AHC"}


def test_nmi_with_the_true_classes(silhouette_fits):
    """1 for the fits that recover the classes, 0 for the unrelated one."""
    grid = best_fits_nmi(*silhouette_fits, y_true=THIRDS)
    nmi_truth = dict(zip(grid["fits"]["model"], grid["fits"]["nmi_truth"]))

    assert nmi_truth["kmeans"] == pytest.approx(1)
    assert nmi_truth["latent"] == pytest.approx(1)
    assert nmi_truth["AHC"] == pytest.approx(0, abs=1e-9)


def test_true_classes_come_first_in_the_nmi_matrix(silhouette_fits):
    nmi = best_fits_nmi(*silhouette_fits, y_true=THIRDS)["nmi"]

    assert list(nmi.index) == [
        TRUTH_LABEL, "SL · K-means (n=3)", "SL · AHC (n=2)", "SL · LCA (n=3)"
    ]
    assert np.allclose(nmi, nmi.T)
    assert np.allclose(np.diag(nmi), 1)


def test_identical_partitions_stay_separate_entries(silhouette_fits):
    """k-means and LCA found the same partition: two entries, NMI of 1."""
    nmi = best_fits_nmi(*silhouette_fits)["nmi"]

    assert nmi.loc["SL · K-means (n=3)", "SL · LCA (n=3)"] == pytest.approx(1)


def test_rank_orders_the_algorithms_within_an_index(silhouette_fits):
    """Silhouette: k-means 0.8, LCA 0.7, AHC 0.6."""
    fits = best_fits_nmi(*silhouette_fits)["fits"]

    assert dict(zip(fits["model"], fits["rank"])) == {"kmeans": 1, "latent": 2, "AHC": 3}


def test_rank_of_davies_bouldin_puts_the_lowest_value_first():
    kmeans = fit_row("kmeans", KMEANS, THIRDS, davies_bouldin=0.9)
    ahc = fit_row("AHC", AHC, HALVES, davies_bouldin=0.4)
    all_models = models_table(kmeans, ahc)
    candidates = candidates_table((kmeans, ["davies_bouldin"]), (ahc, ["davies_bouldin"]))

    fits = best_fits_nmi(all_models, candidates)["fits"]

    assert dict(zip(fits["model"], fits["rank"])) == {"AHC": 1, "kmeans": 2}


def test_noise_share_of_each_fit_is_reported():
    """30 of the 120 points labelled noise by HDBSCAN: 25%."""
    with_noise = HALVES.copy()
    with_noise[:30] = -1
    all_models = models_table(fit_row("HDBSCAN", HDBSCAN, with_noise))

    fits = best_fits_nmi(all_models, candidates_table(), max_noise=None)["fits"]

    assert fits["noise"].iloc[0] == pytest.approx(25)


def test_points_without_a_true_class_get_a_second_nmi():
    """The first 20 points are random points (true class -1).

    k-means cannot label noise: it recovers the three classes and puts the 20
    random points in them, so its NMI with the truth is below 1. On the
    points that have a true class it is 1.
    """
    truth = THIRDS.copy()
    truth[:20] = -1
    kmeans = fit_row("kmeans", KMEANS, THIRDS)
    all_models = models_table(kmeans)
    candidates = candidates_table((kmeans, ["silhouette"]))

    fit = best_fits_nmi(all_models, candidates, y_true=truth)["fits"].iloc[0]

    assert fit["nmi_truth"] == pytest.approx(normalized_mutual_info_score(truth, THIRDS))
    assert fit["nmi_truth"] < 1
    assert fit["nmi_truth_classes"] == pytest.approx(1)


def test_no_second_nmi_when_every_point_has_a_true_class(silhouette_fits):
    fits = best_fits_nmi(*silhouette_fits, y_true=THIRDS)["fits"]

    assert "nmi_truth_classes" not in fits.columns


# Values of the four indices on the toy points, computed by hand in
# `test_validity_indices.py`.
TOY_VALUES = {
    "silhouette": np.mean([8 / 10, 6 / 8, 6 / 8, 8 / 10, 5 / 11, 11 / 17]),
    "calinski_harabasz": 164 / 11,
    "davies_bouldin": (2 / np.sqrt(41) + 4 / np.sqrt(117) + 4 / np.sqrt(117)) / 3,
    "dunn": 3.0,
}


@pytest.mark.parametrize("index", TOY_VALUES)
def test_lca_is_scored_again_on_the_standardized_data(index):
    """LCA indices are computed on the raw data, the others on the
    standardized data. With `data_n`, the LCA score is recomputed from its
    stored labels: here on the toy points, whose four indices are known,
    instead of the stored value of 99."""
    lca = fit_row("latent", LCA, TOY_LABELS, **{index: 99.0})
    all_models = models_table(lca)
    candidates = candidates_table((lca, [index]))

    stored = best_fits_nmi(all_models, candidates)["fits"]
    rescored = best_fits_nmi(all_models, candidates, data_n=TOY_POINTS)["fits"]

    assert stored["score"].iloc[0] == 99.0
    assert rescored["score"].iloc[0] == pytest.approx(TOY_VALUES[index])


def test_rank_uses_the_rescored_lca_value_and_leaves_the_others_alone():
    """Stored silhouettes: LCA 0.99 (on the raw data), k-means 0.8. On the
    standardized data (the toy points) the LCA partition scores 0.70: LCA
    goes from first to second. The k-means score is not recomputed."""
    lca = fit_row("latent", LCA, TOY_LABELS, silhouette=0.99)
    kmeans = fit_row("kmeans", KMEANS, np.array([0, 0, 0, 1, 1, 1]), silhouette=0.8)
    all_models = models_table(lca, kmeans)
    candidates = candidates_table((lca, ["silhouette"]), (kmeans, ["silhouette"]))

    def ranks_and_scores(**options):
        fits = best_fits_nmi(all_models, candidates, **options)["fits"]
        return dict(zip(fits["model"], fits["rank"])), dict(zip(fits["model"], fits["score"]))

    ranks, _ = ranks_and_scores()
    assert ranks == {"latent": 1, "kmeans": 2}

    ranks, scores = ranks_and_scores(data_n=TOY_POINTS)
    assert ranks == {"kmeans": 1, "latent": 2}
    assert scores["kmeans"] == 0.8


# --------------------------------------------------------------------------
# The table, the similarity and the grid show the same solutions
# --------------------------------------------------------------------------

def test_table_similarity_and_grid_agree_on_the_best_solution_of_each_index(
    three_close_one_unrelated,
):
    """The three outputs are built on `selected_pools`: for each index, the
    best distance solution of the comparison table is the one in the
    similarity pool and the first-ranked one of the grid."""
    all_models, candidates = three_close_one_unrelated

    table = model_comparison_table(all_models, candidates, n_samples=120)
    best_rows = table[table["Section"] == "Best configurations"]
    in_table = {
        row["Clustering Validity Index"]: f"{row['Algorithm']} (n={row['Clusters Nb']})"
        for _, row in best_rows.iterrows()
    }

    pool = partition_similarity(all_models, candidates)["pool"]
    in_similarity = {
        index: row["label"] for _, row in pool.iterrows() for index in row["indices"]
    }

    grid = best_fits_nmi(all_models, candidates)["fits"]
    first_ranked = grid[grid["rank"] == 1]
    in_grid = {
        row["index"]: row["label"].split(" · ")[1] for _, row in first_ranked.iterrows()
    }

    assert in_table == in_similarity == in_grid
    assert len(in_table) == 4
