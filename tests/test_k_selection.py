"""Choice of the number of clusters from the gaps (`get_gap`, `select_candidates`).

The rule (docstring of `get_gap`):

1. a k is admissible only if its gap is above the spread of the null:
   gap(k) > s(k);
2. and only if its smallest cluster has at least `min_size` points;
3. among the admissible k, take the smallest one whose gap is within one s
   of the highest gap: gap(k) >= gap(k*) - s(k*), k* being the admissible k
   with the highest gap.

Every test writes the gaps by hand. Unless stated otherwise they are listed
for k = 2, 3, 4... and s is 0.1 for every k.
"""

import numpy as np
import pandas as pd
import pytest
from helpers import (
    AHC,
    KMEANS,
    KMEANS_MANHATTAN,
    balanced_labels,
    fit_row,
    gap_table,
    models_table,
)

from src.model_select import get_gap, select_candidates


def best_k(gaps, s=0.1, first_k=2, **size_filter):
    """k chosen by `get_gap` for these gaps (listed from k = `first_k`)."""
    table = gap_table("kmeans", KMEANS, s=s, first_k=first_k, silhouette=gaps)
    return get_gap(table, "kmeans", KMEANS, "silhouette", **size_filter)


# --------------------------------------------------------------------------
# 1. Beating the null
# --------------------------------------------------------------------------

def test_no_k_when_no_fit_beats_the_null():
    """All the gaps are negative: the data scores worse than random data."""
    assert best_k([-0.5, -0.2, -0.8]) == "none"


def test_no_k_when_the_gaps_stay_within_the_spread_of_the_null():
    """Positive gaps, but none above s = 0.3."""
    assert best_k([0.1, 0.25, 0.05], s=0.3) == "none"


def test_a_gap_equal_to_s_does_not_beat_the_null():
    """The rule is strict: gap > s."""
    assert best_k([0.3, 0.3], s=0.3) == "none"


def test_a_k_under_the_null_is_never_chosen_even_close_to_the_best():
    """k=2: gap 0.25 under its s of 0.3. k=3: gap 2.0 above its s of 1.9.

    The threshold is 2.0 - 1.9 = 0.1, which k=2 passes; but k=2 does not
    beat the null, so the answer is 3.
    """
    assert best_k([0.25, 2.0], s=[0.3, 1.9]) == 3


# --------------------------------------------------------------------------
# 3. Smallest k within one s of the highest gap
# --------------------------------------------------------------------------

def test_a_clear_peak_is_chosen():
    """k:    2    3    4    5
    gap:  0.5  0.6  2.0  0.7      threshold = 2.0 - 0.1 = 1.9 -> only k=4
    """
    assert best_k([0.5, 0.6, 2.0, 0.7]) == 4


def test_the_smallest_k_within_one_s_of_the_peak_is_chosen():
    """k:    2    3     4    5
    gap:  1.0  1.95  2.0  1.5     threshold = 1.9 -> k=3 and k=4, take 3
    """
    assert best_k([1.0, 1.95, 2.0, 1.5]) == 3


def test_a_k_just_under_the_threshold_is_not_chosen():
    """k:    2    3     4
    gap:  1.0  1.85  2.0          threshold = 1.9 -> only k=4
    """
    assert best_k([1.0, 1.85, 2.0]) == 4


def test_the_threshold_uses_the_s_of_the_best_k():
    """k:    2     3     4
    gap:  1.0   1.7   2.0
    s:    0.05  0.05  0.4         threshold = 2.0 - 0.4 = 1.6 -> k=3

    (With the s of k=3 the threshold would be 1.95 and the answer 4.)
    """
    assert best_k([1.0, 1.7, 2.0], s=[0.05, 0.05, 0.4]) == 3


def test_a_dip_before_the_true_k_does_not_stop_the_search():
    """k:    2    3    4    5
    gap:  1.0  0.4  2.0  1.2      threshold = 1.9 -> k=4

    Tibshirani's rule (first k with gap(k) >= gap(k+1) - s(k+1)) stops at 2
    here, since 1.0 >= 0.4 - 0.1. The validity indices often dip at k=3 with
    4 separated classes, which is why that rule was dropped.
    """
    assert best_k([1.0, 0.4, 2.0, 1.2]) == 4


def test_a_k_exactly_at_the_threshold_is_chosen():
    """k:    2    3    4
    gap:  1.0  1.5  2.0
    s:    0.5  0.5  0.5           threshold = 2.0 - 0.5 = 1.5 -> k=3 (>=)
    """
    assert best_k([1.0, 1.5, 2.0], s=0.5) == 3


def test_the_threshold_does_not_use_the_largest_s():
    """k:    2     3    4
    gap:  1.0   1.7  2.0
    s:    0.05  0.6  0.2          threshold = 2.0 - 0.2 = 1.8 -> k=4

    (With the largest s, 0.6, the threshold would be 1.4 and the answer 3.)
    """
    assert best_k([1.0, 1.7, 2.0], s=[0.05, 0.6, 0.2]) == 4


def test_the_highest_gap_is_looked_for_among_the_k_that_beat_the_null():
    """k:    2    3    4
    gap:  1.0  2.0  5.0
    s:    0.1  0.1  6.0

    k=4 has the highest gap but does not beat its null (5 < 6). The best
    admissible k is 3: threshold 2.0 - 0.1 = 1.9 -> k=3. (Starting from k=4
    the threshold would be 5 - 6 = -1 and the answer 2.)
    """
    assert best_k([1.0, 2.0, 5.0], s=[0.1, 0.1, 6.0]) == 3


def test_equal_gaps_give_the_smallest_k():
    assert best_k([1.0, 1.0, 1.0]) == 2


def test_gaps_that_keep_rising_give_the_largest_k():
    """k:    2    3    4
    gap:  1.0  2.0  3.0           threshold = 2.9 -> only k=4
    """
    assert best_k([1.0, 2.0, 3.0]) == 4


# --------------------------------------------------------------------------
# 2. Minimum cluster size
# --------------------------------------------------------------------------

def test_a_k_with_a_too_small_cluster_is_skipped():
    """k:              2    3    4
    gap:            3.0  2.0  1.0
    smallest cluster  1   40   30    at least 2 points required

    k=2 isolates one point: it is left out, and the highest gap among the
    others is k=3.
    """
    sizes = pd.Series({2: 1, 3: 40, 4: 30})

    assert best_k([3.0, 2.0, 1.0], sizes=sizes, min_size=2) == 3


def test_the_size_filter_does_nothing_when_every_cluster_is_large_enough():
    sizes = pd.Series({2: 60, 3: 40, 4: 30})

    assert best_k([3.0, 2.0, 1.0], sizes=sizes, min_size=2) == 2


def test_no_k_when_every_fit_has_a_too_small_cluster():
    sizes = pd.Series({2: 1, 3: 1, 4: 1})

    assert best_k([3.0, 2.0, 1.0], sizes=sizes, min_size=2) == "none"


# --------------------------------------------------------------------------
# Reading the table
# --------------------------------------------------------------------------

def test_undefined_gaps_are_ignored():
    """LCA starts at k=1, where no index is defined (NaN).

    k:    1    2    3
    gap:  NaN  1.0  1.05          threshold = 0.95 -> k=2
    """
    assert best_k([np.nan, 1.0, 1.05], first_k=1) == 2


def test_each_configuration_and_each_index_has_its_own_k():
    """k:                              2    3    4
    k-means (Euclidean) silhouette:  2.0  0.5  0.5    -> 2
    k-means (Euclidean) Dunn:        0.5  0.5  2.0    -> 4
    k-means (Manhattan) silhouette:  0.5  0.5  2.0    -> 4
    AHC silhouette:                  0.5  2.0  0.5    -> 3

    The two k-means rows differ by their parameters only.
    """
    table = pd.concat(
        [
            gap_table("kmeans", KMEANS, silhouette=[2.0, 0.5, 0.5], dunn=[0.5, 0.5, 2.0]),
            gap_table("kmeans", KMEANS_MANHATTAN, silhouette=[0.5, 0.5, 2.0]),
            gap_table("AHC", AHC, silhouette=[0.5, 2.0, 0.5]),
        ],
        ignore_index=True,
    )

    assert get_gap(table, "kmeans", KMEANS, "silhouette") == 2
    assert get_gap(table, "kmeans", KMEANS, "dunn") == 4
    assert get_gap(table, "kmeans", KMEANS_MANHATTAN, "silhouette") == 4
    assert get_gap(table, "AHC", AHC, "silhouette") == 3


# --------------------------------------------------------------------------
# select_candidates: the table of gap-selected fits
# --------------------------------------------------------------------------

@pytest.fixture
def kmeans_fits():
    """k-means fits for k = 2, 3, 4 on 120 points, clusters of equal size."""
    return models_table(
        fit_row("kmeans", KMEANS, balanced_labels(2), silhouette=0.21),
        fit_row("kmeans", KMEANS, balanced_labels(3), silhouette=0.35),
        fit_row("kmeans", KMEANS, balanced_labels(4), silhouette=0.28),
    )


def flags(candidates, n_clust):
    """The indices that selected the fit with `n_clust` clusters."""
    row = candidates[candidates["n_clust"] == n_clust].iloc[0]
    return {
        index for index in ("silhouette", "calinski_harabasz", "davies_bouldin", "dunn")
        if row[f"{index}_gap"] == 1
    }


def test_candidates_flag_the_k_chosen_by_each_index(kmeans_fits):
    """Silhouette and Calinski-Harabasz peak at k=3, Dunn at k=4,
    Davies-Bouldin never beats the null."""
    gaps = gap_table(
        "kmeans", KMEANS,
        silhouette=[0.5, 2.0, 0.5],
        calinski_harabasz=[0.5, 2.0, 0.5],
        dunn=[0.5, 0.5, 2.0],
    )

    candidates = select_candidates(kmeans_fits, gaps)

    assert sorted(candidates["n_clust"]) == [3, 4]
    assert flags(candidates, 3) == {"silhouette", "calinski_harabasz"}
    assert flags(candidates, 4) == {"dunn"}


def test_candidates_carry_the_values_of_the_selected_fit(kmeans_fits):
    gaps = gap_table("kmeans", KMEANS, silhouette=[0.5, 2.0, 0.5])

    candidate = select_candidates(kmeans_fits, gaps).iloc[0]

    assert candidate["model"] == "kmeans" and candidate["params"] == KMEANS
    assert candidate["n_clust"] == 3
    assert candidate["silhouette"] == 0.35
    assert (candidate["min_clust_size"], candidate["max_clust_size"]) == (40, 40)


def test_candidates_are_empty_when_nothing_beats_the_null(kmeans_fits):
    gaps = gap_table("kmeans", KMEANS, silhouette=[-0.5, -0.2, -0.8])

    candidates = select_candidates(kmeans_fits, gaps)

    assert candidates.empty
    assert "silhouette_gap" in candidates.columns


def test_candidates_leave_out_a_fit_that_isolates_one_point():
    """120 points: 1% of the sample is 1.2 points, so a cluster needs 2.

    k=2 puts a single point apart and has the highest gap: with the default
    minimum share k=3 is chosen instead; without it (share 0), k=2.
    """
    one_point_apart = np.array([1] + [0] * 119)
    fits = models_table(
        fit_row("kmeans", KMEANS, one_point_apart),
        fit_row("kmeans", KMEANS, balanced_labels(3)),
    )
    gaps = gap_table("kmeans", KMEANS, silhouette=[3.0, 2.0])

    assert list(select_candidates(fits, gaps)["n_clust"]) == [3]
    assert list(select_candidates(fits, gaps, min_share=0)["n_clust"]) == [2]


def test_candidates_keep_the_configurations_apart(kmeans_fits):
    """Three configurations, each with its own gaps and its own fits:
    k-means (Euclidean) selects k=2, k-means (Manhattan) k=3 and AHC k=4.
    The silhouette copied is the one of the selected fit."""
    manhattan_silhouette = {2: 0.62, 3: 0.63, 4: 0.64}
    ahc_silhouette = {2: 0.82, 3: 0.83, 4: 0.84}
    other_fits = [
        fit_row("kmeans", KMEANS_MANHATTAN, balanced_labels(k), silhouette=value)
        for k, value in manhattan_silhouette.items()
    ] + [
        fit_row("AHC", AHC, balanced_labels(k), silhouette=value)
        for k, value in ahc_silhouette.items()
    ]
    fits = pd.concat([kmeans_fits, models_table(*other_fits)], ignore_index=True)
    gaps = pd.concat(
        [
            gap_table("kmeans", KMEANS, silhouette=[2.0, 0.5, 0.5]),
            gap_table("kmeans", KMEANS_MANHATTAN, silhouette=[0.5, 2.0, 0.5]),
            gap_table("AHC", AHC, silhouette=[0.5, 0.5, 2.0]),
        ],
        ignore_index=True,
    )

    candidates = select_candidates(fits, gaps)
    selected = {
        (row["model"], row["params"]["dist"]): (row["n_clust"], row["silhouette"])
        for _, row in candidates.iterrows()
    }

    assert selected == {
        ("kmeans", "euclidean"): (2, 0.21),
        ("kmeans", "manhattan"): (3, 0.63),
        ("AHC", "euclidean"): (4, 0.84),
    }
