"""The four clustering validity indices (`src/model_eval.py`).

Each index is checked against a value computed by hand on six points (drawn
in `helpers.py`), then for its direction, and for the cases where it is not
defined.

    cluster   points              centre     mean distance to the centre
    A         (0, 0)  (2, 0)      (1, 0)     1
    B         (5, 4)  (7, 4)      (6, 4)     1
    C         (0, 10) (0, 16)     (0, 13)    3
"""

from math import sqrt

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import silhouette_score

from helpers import make_blobs_data
from src.model_eval import (
    ch_score,
    clust_size,
    db_score,
    dunn_score,
    get_metrics,
    sil_score,
)

ALL_INDICES = [sil_score, ch_score, db_score, dunn_score]


# --------------------------------------------------------------------------
# Values computed by hand
# --------------------------------------------------------------------------

def test_silhouette_matches_the_hand_computation(toy):
    """Silhouette, with the Manhattan distance.

    For each point: a = mean distance to the other points of its cluster,
    b = mean distance to the points of the nearest other cluster, and its
    silhouette is (b - a) / max(a, b). The index is the mean over the points.

        point        a    b (nearest cluster)   silhouette
        A (0, 0)     2    10  (B)               8 / 10
        A (2, 0)     2     8  (B)               6 / 8
        B (5, 4)     2     8  (A)               6 / 8
        B (7, 4)     2    10  (A)               8 / 10
        C (0, 10)    6    11  (A)               5 / 11
        C (0, 16)    6    17  (A)               11 / 17
    """
    points, labels = toy
    expected = np.mean([8 / 10, 6 / 8, 6 / 8, 8 / 10, 5 / 11, 11 / 17])

    assert sil_score(points, labels) == pytest.approx(expected)


def test_silhouette_uses_the_manhattan_distance(toy):
    """The Euclidean silhouette of the same points is another number."""
    points, labels = toy
    euclidean = silhouette_score(points, labels, metric="euclidean")

    assert sil_score(points, labels) != pytest.approx(euclidean, abs=1e-3)


def test_calinski_harabasz_matches_the_hand_computation(toy):
    """Calinski-Harabasz = [between / (k - 1)] / [within / (n - k)].

    The centre of the six points is (7/3, 17/3).

    between = sum over the clusters of size x squared distance from the
              cluster centre to the overall centre
            = 2 x (305/9 + 146/9 + 533/9) = 1968/9
    within  = sum of the squared distances from the points to their cluster
              centre = (1 + 1) + (1 + 1) + (9 + 9) = 22
    """
    points, labels = toy
    n, k = 6, 3
    between, within = 1968 / 9, 22
    expected = (between / (k - 1)) / (within / (n - k))  # = 164 / 11

    assert ch_score(points, labels) == pytest.approx(expected)


def test_davies_bouldin_matches_the_hand_computation(toy):
    """Davies-Bouldin, with the Euclidean distance (lower is better).

    For two clusters, R = (sum of their mean distances to the centre) /
    (distance between their centres). Each cluster keeps its worst (highest)
    R, and the index is the mean over the clusters.

        pair    spreads    centres apart             R
        A, B    1 + 1      sqrt(5² + 4²)  = sqrt(41)    2 / sqrt(41)   = 0.312
        A, C    1 + 3      sqrt(1² + 13²) = sqrt(170)   4 / sqrt(170)  = 0.307
        B, C    1 + 3      sqrt(6² + 9²)  = sqrt(117)   4 / sqrt(117)  = 0.370

    Worst R: A -> 0.312 (with B), B -> 0.370 (with C), C -> 0.370 (with B).
    """
    points, labels = toy
    worst_a = 2 / sqrt(41)
    worst_b = 4 / sqrt(117)
    worst_c = 4 / sqrt(117)
    expected = (worst_a + worst_b + worst_c) / 3

    assert db_score(points, labels) == pytest.approx(expected)


def test_dunn_matches_the_hand_computation(toy):
    """Generalized Dunn, with the Manhattan distance.

    Dunn = (smallest distance between two cluster centres) /
           (largest mean distance from the points of a cluster to its centre).

    Centres apart: A-B = 5 + 4 = 9, A-C = 1 + 13 = 14, B-C = 6 + 9 = 15,
    so the smallest is 9. Mean distances to the centre: 1, 1 and 3, so the
    largest is 3.

    Note: the "diameter" here is the mean distance to the centre. Bezdek and
    Pal's GD43 takes twice that, so their value is half of this one. The
    factor is the same for every partition: rankings and gaps do not change.
    """
    points, labels = toy

    assert dunn_score(points, labels) == pytest.approx(9 / 3)


def test_dunn_follows_the_distance_it_is_given(toy):
    """With the Euclidean distance the closest centres are sqrt(41) apart."""
    points, labels = toy

    assert dunn_score(points, labels, metric="euclidean") == pytest.approx(sqrt(41) / 3)


# --------------------------------------------------------------------------
# Second hand computation: clusters of unequal size and shape
# --------------------------------------------------------------------------
#
# In the six toy points every cluster is a pair of points on one row or one
# column: a mean, a median and a maximum over a cluster are then the same
# number, and so are its Manhattan and Euclidean spreads. These five points
# tell them apart.
#
#   cluster   points                     centre
#   X         (0, 0)  (1, 0)  (5, 3)     (2, 1)
#   Y         (20, 0) (22, 4)            (21, 2)
#
#   distances to the centre      Manhattan          Euclidean
#   X                            3, 2, 5            sqrt(5), sqrt(2), sqrt(13)
#   Y                            3, 3               sqrt(5), sqrt(5)

UNEVEN_POINTS = np.array([[0, 0], [1, 0], [5, 3], [20, 0], [22, 4]], dtype=float)
UNEVEN_LABELS = np.array([0, 0, 0, 1, 1])


def test_silhouette_is_the_mean_over_the_points_not_over_the_clusters():
    """Manhattan distances; a and b as in the first silhouette test.

        point        a                  b                      silhouette
        X (0, 0)     (1 + 8) / 2        (20 + 26) / 2 = 23     18.5 / 23
        X (1, 0)     (1 + 7) / 2        (19 + 25) / 2 = 22     18 / 22
        X (5, 3)     (8 + 7) / 2        (18 + 18) / 2 = 18     10.5 / 18
        Y (20, 0)    6                  (20 + 19 + 18) / 3     13 / 19
        Y (22, 4)    6                  (26 + 25 + 18) / 3     17 / 23

    Mean over the five points: 0.7258. (The mean of the two cluster means
    would be 0.7235.)
    """
    expected = np.mean([18.5 / 23, 18 / 22, 10.5 / 18, 13 / 19, 17 / 23])

    assert sil_score(UNEVEN_POINTS, UNEVEN_LABELS) == pytest.approx(expected)


def test_calinski_harabasz_weights_each_cluster_by_its_size():
    """Overall centre (9.6, 1.4).

    between = 3 x (7.6² + 0.4²) + 2 x (11.4² + 0.6²) = 434.4
    within  = (4 + 1) + (1 + 1) + (9 + 4)  +  (1 + 4) + (1 + 4) = 30
    index   = (434.4 / 1) / (30 / 3) = 43.44
    """
    between = 3 * (7.6**2 + 0.4**2) + 2 * (11.4**2 + 0.6**2)
    within = 30

    assert ch_score(UNEVEN_POINTS, UNEVEN_LABELS) == pytest.approx(
        (between / (2 - 1)) / (within / (5 - 2))
    )


def test_davies_bouldin_spread_is_the_mean_euclidean_distance_to_the_centre():
    """Spread of X: (sqrt(5) + sqrt(2) + sqrt(13)) / 3; spread of Y: sqrt(5).
    Centres sqrt(19² + 1²) = sqrt(362) apart. With two clusters there is a
    single R, which is the index."""
    spread_x = (sqrt(5) + sqrt(2) + sqrt(13)) / 3
    spread_y = sqrt(5)

    assert db_score(UNEVEN_POINTS, UNEVEN_LABELS) == pytest.approx(
        (spread_x + spread_y) / sqrt(362)
    )


def test_dunn_spread_is_the_mean_manhattan_distance_to_the_centre():
    """Spread of X: (3 + 2 + 5) / 3 = 10/3 (its median is 3, its maximum 5);
    spread of Y: 3. The largest is 10/3. Centres 19 + 1 = 20 apart.

    Dunn = 20 / (10/3) = 6. (With Euclidean spreads it would be 8.27.)
    """
    assert dunn_score(UNEVEN_POINTS, UNEVEN_LABELS) == pytest.approx(20 / (10 / 3))


# --------------------------------------------------------------------------
# Direction of the indices
# --------------------------------------------------------------------------

def test_true_classes_score_better_than_scrambled_labels(blobs):
    """Higher is better for all the indices but Davies-Bouldin."""
    data, classes = blobs
    scrambled = np.random.default_rng(0).permutation(classes)

    assert sil_score(data, classes) > sil_score(data, scrambled)
    assert ch_score(data, classes) > ch_score(data, scrambled)
    assert dunn_score(data, classes) > dunn_score(data, scrambled)
    assert db_score(data, classes) < db_score(data, scrambled)


def test_tighter_clusters_score_better():
    """Same centres, points closer to them: every index improves."""
    tight, classes = make_blobs_data(spread=0.5)
    loose, _ = make_blobs_data(spread=3.0)

    assert sil_score(tight, classes) > sil_score(loose, classes)
    assert ch_score(tight, classes) > ch_score(loose, classes)
    assert dunn_score(tight, classes) > dunn_score(loose, classes)
    assert db_score(tight, classes) < db_score(loose, classes)


@pytest.mark.parametrize("index", ALL_INDICES)
def test_renumbering_the_clusters_changes_nothing(index, toy):
    """Cluster numbers are arbitrary: (0, 1, 2) and (7, 3, 5) score the same."""
    points, labels = toy
    renumbered = np.array([7, 3, 5])[labels]

    assert index(points, renumbered) == pytest.approx(index(points, labels))


# --------------------------------------------------------------------------
# Undefined cases: NaN, never an error
# --------------------------------------------------------------------------

@pytest.mark.parametrize("index", ALL_INDICES)
def test_index_is_nan_with_a_single_cluster(index, toy):
    points, _ = toy
    one_cluster = np.zeros(6, dtype=int)

    assert np.isnan(index(points, one_cluster))


@pytest.mark.parametrize("index", ALL_INDICES)
def test_index_is_nan_when_every_point_is_its_own_cluster(index, toy):
    points, _ = toy
    all_alone = np.arange(6)

    assert np.isnan(index(points, all_alone))


# --------------------------------------------------------------------------
# Cluster sizes
# --------------------------------------------------------------------------

def test_cluster_sizes_are_the_smallest_and_the_largest():
    labels = np.array([0, 0, 0, 1, 1, 2])

    assert clust_size(labels) == (1, 3)


def test_cluster_sizes_are_nan_without_any_point():
    smallest, largest = clust_size(np.array([], dtype=int))

    assert np.isnan(smallest) and np.isnan(largest)


# --------------------------------------------------------------------------
# get_metrics: the row stored for each fit
# --------------------------------------------------------------------------

@pytest.fixture
def toy_with_noise(toy):
    """The toy points plus three far away points that HDBSCAN would call noise (-1)."""
    points, labels = toy
    points = np.vstack([points, [[50, 50], [-40, 30], [60, -20]]])
    labels = np.concatenate([labels, [-1, -1, -1]])
    return points, labels


def test_metrics_describe_the_clustered_points_only(toy, toy_with_noise):
    """Noise points are left out: the indices are those of the six toy points."""
    points, labels = toy
    noisy_points, noisy_labels = toy_with_noise

    metrics = get_metrics("HDBSCAN", {}, 3, noisy_points, noisy_labels)

    assert metrics["silhouette"] == pytest.approx(sil_score(points, labels))
    assert metrics["calinski_harabasz"] == pytest.approx(ch_score(points, labels))
    assert metrics["davies_bouldin"] == pytest.approx(db_score(points, labels))
    assert metrics["dunn"] == pytest.approx(dunn_score(points, labels))


def test_cluster_sizes_leave_the_noise_out(toy_with_noise):
    """Three clusters of 2 points; the 3 noise points are not a cluster."""
    points, labels = toy_with_noise

    metrics = get_metrics("HDBSCAN", {}, 3, points, labels)

    assert (metrics["min_clust_size"], metrics["max_clust_size"]) == (2, 2)


def test_metrics_keep_the_full_label_vector(toy_with_noise):
    """The stored partition still has its noise points: similarity needs them."""
    points, labels = toy_with_noise

    metrics = get_metrics("HDBSCAN", {}, 3, points, labels)

    assert list(metrics["pred_clust"]) == [0, 0, 1, 1, 2, 2, -1, -1, -1]


def test_metrics_are_nan_when_every_point_is_noise(toy):
    points, _ = toy
    all_noise = np.full(6, -1)

    metrics = get_metrics("HDBSCAN", {}, 0, points, all_noise)

    for column in ("silhouette", "calinski_harabasz", "davies_bouldin", "dunn",
                   "min_clust_size", "max_clust_size"):
        assert np.isnan(metrics[column]), column


def test_metrics_record_the_fit_and_its_extra_columns(toy):
    points, labels = toy
    params = {"dist": "euclidean", "link": "mean"}

    metrics = get_metrics("kmeans", params, 3, points, labels, bic=12.5)

    assert metrics["model"] == "kmeans"
    assert metrics["params"] == params
    assert metrics["n_clust"] == 3
    assert metrics["bic"] == 12.5


def test_metrics_are_the_same_for_a_dataframe_and_an_array(toy):
    points, labels = toy
    frame = pd.DataFrame(points, columns=["x", "y"])

    from_frame = get_metrics("kmeans", {}, 3, frame, labels)
    from_array = get_metrics("kmeans", {}, 3, points, labels)

    for column in ("silhouette", "calinski_harabasz", "davies_bouldin", "dunn"):
        assert from_frame[column] == pytest.approx(from_array[column])
