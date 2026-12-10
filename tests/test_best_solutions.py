"""Which fits count as the "best" solutions (`src/tooling.py`).

`selected_pools` is the single eligibility rule behind the comparison table,
the app's solution picker, the similarity step and the best-fits grid:

- k-means, AHC and LCA: only the fits selected by the gap statistic for the
  index at hand;
- HDBSCAN (no gap statistic): every fit with at most `max_noise` % of noise;
- no cluster under `min_share` of the sample;
- distance pool (k-means, AHC, HDBSCAN): one row per algorithm, best first;
  LCA is ranked apart.

All the tables are written by hand on 120 points.
"""

import numpy as np
import pytest

from helpers import (
    AHC,
    HDBSCAN,
    HDBSCAN_LARGE,
    KMEANS,
    KMEANS_MANHATTAN,
    LCA,
    LCA_CONTINUOUS,
    balanced_labels,
    candidates_table,
    fit_row,
    models_table,
)
from src.tooling import (
    MAX_NOISE,
    min_cluster_size,
    model_comparison_table,
    selected_pools,
)


def labels_with_noise(share):
    """Two clusters, the first `share` of the 120 points labelled noise (-1)."""
    labels = balanced_labels(2)
    labels[: int(round(share * 120))] = -1
    return labels


# --------------------------------------------------------------------------
# Smallest admissible cluster
# --------------------------------------------------------------------------

def sample_of(n_samples):
    return models_table(fit_row("kmeans", KMEANS, balanced_labels(2, n_samples)))


def test_minimum_size_is_the_share_of_the_sample_rounded_up():
    """1% of 830 respondents is 8.3: a cluster needs 9."""
    assert min_cluster_size(sample_of(830), 0.01) == 9


def test_minimum_size_is_exact_when_the_share_falls_on_an_integer():
    """7% of 300 is 21, not 22 (0.07 x 300 is 21.000000000000004 in floats)."""
    assert 0.07 * 300 > 21
    assert min_cluster_size(sample_of(300), 0.07) == 21


def test_minimum_size_is_one_point_at_least():
    """1% of 50 points is half a point."""
    assert min_cluster_size(sample_of(50), 0.01) == 1


@pytest.mark.parametrize("no_share", [0, None])
def test_no_minimum_share_means_one_point(no_share):
    assert min_cluster_size(sample_of(830), no_share) == 1


def test_minimum_size_is_a_share_of_the_whole_sample_noise_included():
    """830 respondents, half of them labelled noise by the first fit of the
    table: 1% is still 8.3 respondents, so 9."""
    half_noise = balanced_labels(2, 830)
    half_noise[:415] = -1
    table = models_table(fit_row("HDBSCAN", HDBSCAN, half_noise))

    assert min_cluster_size(table, 0.01) == 9


# --------------------------------------------------------------------------
# Gap selection: k-means, AHC, LCA
# --------------------------------------------------------------------------

def test_a_fit_counts_only_for_the_indices_that_selected_it():
    """The k-means fit is gap-selected for the silhouette, not for Dunn."""
    kmeans = fit_row("kmeans", KMEANS, balanced_labels(3))
    all_models = models_table(kmeans)
    candidates = candidates_table((kmeans, ["silhouette"]))

    distance, _ = selected_pools(all_models, candidates)

    assert list(distance["silhouette"]["model"]) == ["kmeans"]
    assert distance["dunn"].empty


def test_a_fit_that_is_not_gap_selected_is_left_out_whatever_its_score():
    """k=2 has the best silhouette (0.9) but the gap statistic chose k=3."""
    k2 = fit_row("kmeans", KMEANS, balanced_labels(2), silhouette=0.9)
    k3 = fit_row("kmeans", KMEANS, balanced_labels(3), silhouette=0.4)
    all_models = models_table(k2, k3)
    candidates = candidates_table((k3, ["silhouette"]))

    distance, _ = selected_pools(all_models, candidates)

    assert list(distance["silhouette"]["n_clust"]) == [3]


def test_an_lca_fit_that_is_not_gap_selected_is_left_out_whatever_its_score():
    """Same for LCA: 2 classes have the best silhouette (0.9), but the gap
    statistic chose 4 classes. Ranking the raw fits instead would show a
    degenerate 2-class model."""
    two_classes = fit_row("latent", LCA, balanced_labels(2), silhouette=0.9)
    four_classes = fit_row("latent", LCA, balanced_labels(4), silhouette=0.4)
    all_models = models_table(two_classes, four_classes)
    candidates = candidates_table((four_classes, ["silhouette"]))

    _, latent = selected_pools(all_models, candidates)

    assert list(latent["silhouette"]["n_clust"]) == [4]


def test_lca_is_ranked_apart_from_the_distance_models():
    kmeans = fit_row("kmeans", KMEANS, balanced_labels(3))
    lca = fit_row("latent", LCA, balanced_labels(4))
    all_models = models_table(kmeans, lca)
    candidates = candidates_table((kmeans, ["silhouette"]), (lca, ["silhouette"]))

    distance, latent = selected_pools(all_models, candidates)

    assert list(distance["silhouette"]["model"]) == ["kmeans"]
    assert list(latent["silhouette"]["model"]) == ["latent"]


# --------------------------------------------------------------------------
# HDBSCAN: noise cap
# --------------------------------------------------------------------------

def hdbscan_in_pool(noise_share, **caps):
    """Is an HDBSCAN fit with this share of noise in the silhouette pool?"""
    all_models = models_table(fit_row("HDBSCAN", HDBSCAN, labels_with_noise(noise_share)))
    distance, _ = selected_pools(all_models, candidates_table(), **caps)
    return "HDBSCAN" in list(distance["silhouette"]["model"])


def test_hdbscan_needs_no_gap_selection():
    assert hdbscan_in_pool(noise_share=0.0)


def test_hdbscan_with_too_much_noise_is_left_out():
    """The default cap is 15% of the sample."""
    assert MAX_NOISE == 15
    assert hdbscan_in_pool(noise_share=0.10)
    assert not hdbscan_in_pool(noise_share=0.20)


def test_hdbscan_exactly_at_the_cap_is_kept():
    """18 noise points out of 120 = 15%."""
    assert hdbscan_in_pool(noise_share=0.15)


def test_the_noise_cap_can_be_moved_or_removed():
    assert hdbscan_in_pool(noise_share=0.20, max_noise=30)
    assert hdbscan_in_pool(noise_share=0.90, max_noise=None)


def test_the_best_hdbscan_fit_under_the_cap_is_taken():
    """Two HDBSCAN fits: the better silhouette (0.9) has 20% of noise, the
    other one (0.6) has 5%. The cap removes the first before the ranking,
    so HDBSCAN is still there, with its second fit."""
    too_noisy = fit_row("HDBSCAN", HDBSCAN, labels_with_noise(0.20), silhouette=0.9)
    under_the_cap = fit_row("HDBSCAN", HDBSCAN_LARGE, labels_with_noise(0.05), silhouette=0.6)
    all_models = models_table(too_noisy, under_the_cap)

    distance, _ = selected_pools(all_models, candidates_table())
    pool = distance["silhouette"]

    assert list(pool["model"]) == ["HDBSCAN"]
    assert pool.iloc[0]["silhouette"] == 0.6


# --------------------------------------------------------------------------
# Minimum cluster share
# --------------------------------------------------------------------------

def test_hdbscan_with_a_tiny_cluster_is_left_out():
    """A cluster of 1 point out of 120 is under 1% of the sample (2 points)."""
    tiny_cluster = np.array([1] + [0] * 119)
    all_models = models_table(fit_row("HDBSCAN", HDBSCAN, tiny_cluster))

    with_default_share, _ = selected_pools(all_models, candidates_table())
    without_share, _ = selected_pools(all_models, candidates_table(), min_share=0)

    assert with_default_share["silhouette"].empty
    assert list(without_share["silhouette"]["model"]) == ["HDBSCAN"]


def test_a_cluster_exactly_at_the_minimum_size_is_accepted():
    """1% of 120 points is 2 points (rounded up): a cluster of 2 is enough."""
    two_points_apart = np.array([1, 1] + [0] * 118)
    all_models = models_table(fit_row("HDBSCAN", HDBSCAN, two_points_apart))

    distance, _ = selected_pools(all_models, candidates_table())

    assert len(distance["silhouette"]) == 1


def test_the_best_fit_without_a_tiny_cluster_is_taken():
    """For HDBSCAN and for k-means, the fit with the best silhouette (0.9)
    isolates one point. It is removed before the ranking: each algorithm is
    still there, with its other fit (0.6)."""
    one_point_apart = np.array([1] + [0] * 119)
    hdbscan_tiny = fit_row("HDBSCAN", HDBSCAN, one_point_apart, silhouette=0.9)
    hdbscan_even = fit_row("HDBSCAN", HDBSCAN_LARGE, balanced_labels(2), silhouette=0.6)
    kmeans_tiny = fit_row("kmeans", KMEANS, one_point_apart, silhouette=0.9)
    kmeans_even = fit_row("kmeans", KMEANS_MANHATTAN, balanced_labels(3), silhouette=0.6)
    all_models = models_table(hdbscan_tiny, hdbscan_even, kmeans_tiny, kmeans_even)
    candidates = candidates_table(
        (kmeans_tiny, ["silhouette"]), (kmeans_even, ["silhouette"])
    )

    distance, _ = selected_pools(all_models, candidates)
    pool = distance["silhouette"]

    assert sorted(pool["model"]) == ["HDBSCAN", "kmeans"]
    assert list(pool["silhouette"]) == [0.6, 0.6]


def test_a_gap_selected_fit_with_a_tiny_cluster_is_left_out():
    """The share can be raised at display time, above the one used by the gap."""
    uneven = np.array([1] * 5 + [0] * 115)  # smallest cluster: 5 points, 4.2%
    kmeans = fit_row("kmeans", KMEANS, uneven)
    all_models = models_table(kmeans)
    candidates = candidates_table((kmeans, ["silhouette"]))

    at_1_percent, _ = selected_pools(all_models, candidates, min_share=0.01)
    at_5_percent, _ = selected_pools(all_models, candidates, min_share=0.05)

    assert len(at_1_percent["silhouette"]) == 1
    assert at_5_percent["silhouette"].empty


# --------------------------------------------------------------------------
# Ranking
# --------------------------------------------------------------------------

@pytest.fixture
def three_algorithms():
    """One fit per distance algorithm, with distinct values on every index.

                silhouette   Calinski-H.   Davies-B.   Dunn
    k-means     0.6          300           0.9         1.5
    AHC         0.4          500           0.7         2.5
    HDBSCAN     0.5          400           1.2         0.5
    """
    kmeans = fit_row("kmeans", KMEANS, balanced_labels(3),
                     silhouette=0.6, calinski_harabasz=300, davies_bouldin=0.9, dunn=1.5)
    ahc = fit_row("AHC", AHC, balanced_labels(4),
                  silhouette=0.4, calinski_harabasz=500, davies_bouldin=0.7, dunn=2.5)
    hdbscan = fit_row("HDBSCAN", HDBSCAN, balanced_labels(2),
                      silhouette=0.5, calinski_harabasz=400, davies_bouldin=1.2, dunn=0.5)
    every_index = ["silhouette", "calinski_harabasz", "davies_bouldin", "dunn"]
    all_models = models_table(kmeans, ahc, hdbscan)
    candidates = candidates_table((kmeans, every_index), (ahc, every_index))
    return all_models, candidates


def test_pools_are_ranked_best_first(three_algorithms):
    """Highest first, except Davies-Bouldin where the lowest is the best."""
    distance, _ = selected_pools(*three_algorithms)

    assert list(distance["silhouette"]["model"]) == ["kmeans", "HDBSCAN", "AHC"]
    assert list(distance["calinski_harabasz"]["model"]) == ["AHC", "HDBSCAN", "kmeans"]
    assert list(distance["davies_bouldin"]["model"]) == ["AHC", "kmeans", "HDBSCAN"]
    assert list(distance["dunn"]["model"]) == ["AHC", "kmeans", "HDBSCAN"]


def test_distance_pool_keeps_the_best_fit_of_each_algorithm():
    """Several eligible fits per algorithm (two gap-selected k-means
    settings, two HDBSCAN fits): only the best of each stays, so the
    second-best solution is always another algorithm. In the table the worse
    fit of each algorithm comes first.

                             silhouette
    k-means (Manhattan)      0.6
    k-means (Euclidean)      0.7     <- kept
    HDBSCAN (clusters >= 10) 0.4
    HDBSCAN (clusters >= 5)  0.5     <- kept
    AHC                      0.3     <- kept
    """
    kmeans_worse = fit_row("kmeans", KMEANS_MANHATTAN, balanced_labels(4), silhouette=0.6)
    kmeans_best = fit_row("kmeans", KMEANS, balanced_labels(3), silhouette=0.7)
    hdbscan_worse = fit_row("HDBSCAN", HDBSCAN_LARGE, balanced_labels(5), silhouette=0.4)
    hdbscan_best = fit_row("HDBSCAN", HDBSCAN, balanced_labels(6), silhouette=0.5)
    ahc = fit_row("AHC", AHC, balanced_labels(2), silhouette=0.3)
    all_models = models_table(kmeans_worse, kmeans_best, hdbscan_worse, hdbscan_best, ahc)
    candidates = candidates_table(
        (kmeans_worse, ["silhouette"]), (kmeans_best, ["silhouette"]), (ahc, ["silhouette"])
    )

    distance, _ = selected_pools(all_models, candidates)
    pool = distance["silhouette"]

    assert list(pool["model"]) == ["kmeans", "HDBSCAN", "AHC"]
    assert list(pool["silhouette"]) == [0.7, 0.5, 0.3]
    assert pool.iloc[0]["params"] == KMEANS


def test_lca_models_are_ranked_best_first_like_the_distance_models():
    """Two gap-selected LCA models: the best one has the highest silhouette
    but the lowest Davies-Bouldin.

                          silhouette   Davies-Bouldin
    LCA, 3 classes        0.3          0.4
    LCA, 4 classes        0.6          0.9
    """
    three = fit_row("latent", LCA, balanced_labels(3), silhouette=0.3, davies_bouldin=0.4)
    four = fit_row("latent", LCA_CONTINUOUS, balanced_labels(4),
                   silhouette=0.6, davies_bouldin=0.9)
    both = ["silhouette", "davies_bouldin"]
    all_models = models_table(three, four)
    candidates = candidates_table((three, both), (four, both))

    _, latent = selected_pools(all_models, candidates)

    assert list(latent["silhouette"]["n_clust"]) == [4, 3]
    assert list(latent["davies_bouldin"]["n_clust"]) == [3, 4]


def test_a_fit_without_a_value_for_the_index_is_left_out():
    undefined = fit_row("HDBSCAN", HDBSCAN, balanced_labels(2), dunn=np.nan)

    distance, _ = selected_pools(models_table(undefined), candidates_table())

    assert distance["dunn"].empty
    assert len(distance["silhouette"]) == 1


# --------------------------------------------------------------------------
# The comparison table ("Table 2")
# --------------------------------------------------------------------------

def table_rows(table, section):
    """`{index label: (algorithm, clusters, score)}` for one section."""
    rows = table[table["Section"] == section]
    return {
        r["Clustering Validity Index"]: (r["Algorithm"], r["Clusters Nb"], r["Score"])
        for _, r in rows.iterrows()
    }


def test_table_shows_the_best_and_the_second_best_solution(three_algorithms):
    table = model_comparison_table(*three_algorithms, n_samples=120)

    best = table_rows(table, "Best configurations")
    second = table_rows(table, "Second-best configurations")

    assert best["Silhouette (SL)"] == ("K-means", "3", "0,60")
    assert second["Silhouette (SL)"] == ("HDBSCAN", "2", "0,50")
    assert best["Davies-Bouldin (DB)"] == ("AHC", "4", "0,70")
    assert second["Davies-Bouldin (DB)"] == ("K-means", "3", "0,90")


def test_table_shows_the_best_lca_model_apart():
    lca = fit_row("latent", LCA, balanced_labels(4), silhouette=0.25)
    table = model_comparison_table(
        models_table(lca), candidates_table((lca, ["silhouette"])), n_samples=120
    )

    assert table_rows(table, "Best LCA models") == {"Silhouette (SL)": ("LCA", "4", "0,25")}
    assert table_rows(table, "Best configurations") == {}


def test_table_stars_a_solution_with_almost_everyone_in_one_cluster():
    """110 of the 120 points (92%) in one cluster: above the 90% threshold."""
    lopsided = np.array([0] * 110 + [1] * 10)
    kmeans = fit_row("kmeans", KMEANS, lopsided)
    table = model_comparison_table(
        models_table(kmeans), candidates_table((kmeans, ["silhouette"])), n_samples=120
    )

    assert table["Clusters Nb"].iloc[0] == "2*"


def test_table_stars_a_solution_with_exactly_nine_tenths_in_one_cluster():
    """108 of the 120 points: 90%, the threshold itself."""
    at_the_threshold = np.array([0] * 108 + [1] * 12)
    kmeans = fit_row("kmeans", KMEANS, at_the_threshold)
    table = model_comparison_table(
        models_table(kmeans), candidates_table((kmeans, ["silhouette"])), n_samples=120
    )

    assert table["Clusters Nb"].iloc[0] == "2*"


def test_table_does_not_star_a_balanced_solution(three_algorithms):
    table = model_comparison_table(*three_algorithms, n_samples=120)

    assert not table["Clusters Nb"].str.contains("*", regex=False).any()


def test_table_stars_a_solution_with_almost_everyone_in_the_noise():
    """HDBSCAN leaves 95% of the points as noise (shown here with the noise
    cap removed): its largest cluster is small, but the solution is as
    lopsided as one big cluster."""
    mostly_noise = fit_row("HDBSCAN", HDBSCAN, labels_with_noise(0.95))
    table = model_comparison_table(
        models_table(mostly_noise), candidates_table(), n_samples=120, max_noise=None
    )

    assert table["Clusters Nb"].iloc[0] == "2*"


def test_table_can_write_scores_with_a_decimal_point(three_algorithms):
    table = model_comparison_table(*three_algorithms, n_samples=120, decimal=".")

    assert table_rows(table, "Best configurations")["Silhouette (SL)"][2] == "0.60"
