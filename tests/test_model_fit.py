"""The four clustering algorithms (`src/model_fit.py`).

Two kinds of tests:

- on data whose classes are known and obvious, each algorithm has to find
  them. The agreement with the true classes is the adjusted Rand index (ARI):
  1 means the same partition, whatever the cluster numbers. These blobs are
  so far apart that every distance, centre and linkage gives the same
  answer: they show that each configuration works, not that it differs from
  the others;
- on a few points chosen so that the distance, the centre or the linkage
  changes the answer, each setting has to give the answer worked out by hand.
"""

from math import log, sqrt

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import HDBSCAN
from sklearn.metrics import adjusted_rand_score

from src import model_fit
from src.model_eval import ch_score, db_score, dunn_score, sil_score
from src.model_fit import (
    FlexibleKMeans,
    build_latent_model,
    do_AHC,
    do_hdbscan,
    do_kmeans,
    do_StepMix,
)

INDICES = {
    "silhouette": sil_score,
    "calinski_harabasz": ch_score,
    "davies_bouldin": db_score,
    "dunn": dunn_score,
}


def same_partition(labels, expected):
    """True when the two label vectors describe the same groups."""
    return adjusted_rand_score(labels, expected) == 1


# --------------------------------------------------------------------------
# k-means: separated classes
# --------------------------------------------------------------------------

DISTANCES = ["euclidean", "manhattan", "chebyshev"]
CENTRES = ["mean", "median", "medoid"]


@pytest.mark.parametrize("distance", DISTANCES)
@pytest.mark.parametrize("centre", CENTRES)
def test_kmeans_finds_separated_classes(distance, centre, blobs):
    """Every distance and every kind of centre of the parameter grid works."""
    data, classes = blobs

    fit = do_kmeans(data, 3, distance, centre)

    assert same_partition(fit["pred_clust"], classes)
    assert len(set(fit["pred_clust"])) == 3


def test_kmeans_result_describes_the_fit(blobs):
    data, _ = blobs

    fit = do_kmeans(data, 3, "manhattan", "median")

    assert fit["model"] == "kmeans"
    assert fit["params"] == {"dist": "manhattan", "link": "median"}
    assert fit["n_clust"] == 3
    assert (fit["min_clust_size"], fit["max_clust_size"]) == (30, 30)


@pytest.mark.parametrize("index", INDICES)
def test_kmeans_indices_are_those_of_its_partition(index, blobs):
    data, _ = blobs

    fit = do_kmeans(data, 3, "euclidean", "mean")

    assert fit[index] == pytest.approx(INDICES[index](data, fit["pred_clust"]))


def test_kmeans_keeps_the_best_of_its_starts(blobs):
    """The fit kept has the lowest inertia (sum of squared distances to the
    nearest centre): here the one of the true classes, which no partition in
    three clusters can beat on these blobs."""
    data, classes = blobs
    points = data.to_numpy()
    class_centres = np.array([points[classes == c].mean(axis=0) for c in range(3)])
    inertia_of_the_classes = ((points - class_centres[classes]) ** 2).sum()

    kmeans = FlexibleKMeans(n_clusters=3, n_init=15).fit(data)

    assert kmeans.inertia_ == pytest.approx(inertia_of_the_classes)


def test_kmeans_rejects_an_unknown_distance_or_centre():
    with pytest.raises(ValueError, match="metric"):
        FlexibleKMeans(n_clusters=2, metric="cosine")
    with pytest.raises(ValueError, match="center_method"):
        FlexibleKMeans(n_clusters=2, center_method="mode")


# --------------------------------------------------------------------------
# k-means: the distance and the centre change the answer
# --------------------------------------------------------------------------

def test_kmeans_nearest_centre_depends_on_the_distance():
    """One point at (0, 0) and three centres; its distance to each:

        centre      Euclidean   Manhattan   Chebyshev (largest coordinate gap)
        (3, 3)      4.24        6           3      <- nearest for Chebyshev
        (4.5, 0)    4.5         4.5         4.5    <- nearest for Manhattan
        (4, 1)      4.12        5           4      <- nearest for Euclidean
    """
    centres = np.array([[3, 3], [4.5, 0], [4, 1]])
    point = np.array([[0.0, 0.0]])

    def nearest(distance):
        kmeans = FlexibleKMeans(n_clusters=3, metric=distance)
        kmeans.cluster_centers_ = centres
        return kmeans.predict(point)[0]

    assert nearest("chebyshev") == 0
    assert nearest("manhattan") == 1
    assert nearest("euclidean") == 2


def test_kmeans_centres_are_computed_as_asked():
    """Four points in one cluster:

        (0, 0)  (4, 1)  (1, 3)  (9, 9)

    mean    (3.5, 3.25)   average of each coordinate
    median  (2.5, 2)      median of each coordinate: x 0 1 | 4 9, y 0 1 | 3 9
    medoid  (1, 3)        the point with the smallest total distance to the
                          others (16.8, against 17.2 for (4, 1))
    """
    points = np.array([[0, 0], [4, 1], [1, 3], [9, 9]], dtype=float)
    one_cluster = np.zeros(4, dtype=int)

    def centre(method):
        kmeans = FlexibleKMeans(n_clusters=1, center_method=method)
        return list(kmeans._compute_centers(points, one_cluster)[0])

    assert centre("mean") == [3.5, 3.25]
    assert centre("median") == [2.5, 2.0]
    assert centre("medoid") == [1.0, 3.0]


def test_kmeans_medoid_depends_on_the_distance():
    """Four points in one cluster; total distance from each to the others:

        point     Euclidean   Manhattan
        (1, 0)    22.8        29
        (1, 6)    16.2        17    <- medoid for Manhattan (6 + 7 + 4)
        (8, 6)    20.3        25
        (4, 7)    14.9        19    <- medoid for Euclidean
    """
    points = np.array([[1, 0], [1, 6], [8, 6], [4, 7]], dtype=float)
    one_cluster = np.zeros(4, dtype=int)

    def medoid(distance):
        kmeans = FlexibleKMeans(n_clusters=1, metric=distance, center_method="medoid")
        return list(kmeans._compute_centers(points, one_cluster)[0])

    assert medoid("manhattan") == [1.0, 6.0]
    assert medoid("euclidean") == [4.0, 7.0]


def test_do_kmeans_fits_with_the_distance_and_the_centre_it_is_given(monkeypatch, blobs):
    """The settings reach the k-means (15 starts, as in the notebooks)."""
    data, _ = blobs
    asked = {}

    def recording_kmeans(**settings):
        asked.update(settings)
        return FlexibleKMeans(**settings)

    monkeypatch.setattr(model_fit, "FlexibleKMeans", recording_kmeans)
    do_kmeans(data, 3, "chebyshev", "medoid")

    assert asked == {
        "n_clusters": 3, "metric": "chebyshev", "center_method": "medoid", "n_init": 15
    }


# --------------------------------------------------------------------------
# AHC
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "distance, linkage",
    [
        ("euclidean", "ward"),
        ("euclidean", "single"),
        ("manhattan", "average"),
        ("chebyshev", "complete"),
    ],
)
def test_ahc_finds_separated_classes(distance, linkage, blobs):
    data, classes = blobs

    fit = do_AHC(data, 3, distance, linkage)

    assert same_partition(fit["pred_clust"], classes)
    assert fit["model"] == "AHC"
    assert fit["params"] == {"dist": distance, "link": linkage}
    assert fit["n_clust"] == 3


def test_ahc_groups_depend_on_the_distance():
    """Three points, two clusters: the two closest points go together.

        pair                  Euclidean   Manhattan   Chebyshev
        (0, 0) and (3, 3)     4.24        6           3
        (0, 0) and (-5, 0)    5           5           5
        (3, 3) and (-5, 0)    8.5         11          8

    Manhattan pairs (0, 0) with (-5, 0); the two others pair it with (3, 3).
    """
    points = pd.DataFrame([[0, 0], [3, 3], [-5, 0]], columns=["x", "y"])

    def groups(distance):
        return do_AHC(points, 2, distance, "complete")["pred_clust"]

    assert same_partition(groups("manhattan"), [0, 1, 0])
    assert same_partition(groups("euclidean"), [0, 0, 1])
    assert same_partition(groups("chebyshev"), [0, 0, 1])


def test_ahc_groups_depend_on_the_linkage():
    """Seven points on a line, with gaps that widen: two clusters.

        0    1    2.1    3.3    4.6    6.0    7.8
          1    1.1    1.2    1.3    1.4    1.8

    Single linkage (distance between the two nearest points of two clusters)
    cuts at the widest gap: the last point alone. Complete linkage (distance
    between the two farthest points) keeps both clusters short: 4 points of
    width 3.3 and 3 points of width 3.2.
    """
    line = pd.DataFrame({"x": [0, 1, 2.1, 3.3, 4.6, 6.0, 7.8]})

    single = do_AHC(line, 2, "euclidean", "single")["pred_clust"]
    complete = do_AHC(line, 2, "euclidean", "complete")["pred_clust"]

    assert same_partition(single, [0, 0, 0, 0, 0, 0, 1])
    assert same_partition(complete, [0, 0, 0, 0, 1, 1, 1])


def test_ahc_with_one_cluster_has_no_index(blobs):
    """k=1 is part of the AHC grid: the indices are undefined, not an error."""
    data, _ = blobs

    fit = do_AHC(data, 1, "euclidean", "ward")

    for index in INDICES:
        assert np.isnan(fit[index]), index


# --------------------------------------------------------------------------
# HDBSCAN
# --------------------------------------------------------------------------

@pytest.fixture
def blobs_with_outliers(blobs):
    """The 90 blob points plus 3 isolated points, far from everything."""
    data, classes = blobs
    outliers = pd.DataFrame(
        [[100, -100, 100, -100], [-100, 100, -100, 100], [200, 200, 200, 200]],
        columns=data.columns,
    )
    return (
        pd.concat([data, outliers], ignore_index=True),
        np.concatenate([classes, [-1, -1, -1]]),
    )


def test_hdbscan_finds_the_classes_and_sets_the_outliers_apart(blobs_with_outliers):
    data, classes = blobs_with_outliers

    fit = do_hdbscan(data, "euclidean", min_clust=5, min_smpl=5)

    assert same_partition(fit["pred_clust"], classes)
    assert (fit["pred_clust"][-3:] == -1).all()


def test_hdbscan_cluster_count_leaves_the_noise_out(blobs_with_outliers):
    data, _ = blobs_with_outliers

    fit = do_hdbscan(data, "euclidean", min_clust=5, min_smpl=5)

    assert fit["n_clust"] == 3
    assert (fit["min_clust_size"], fit["max_clust_size"]) == (30, 30)


def test_hdbscan_cluster_count_without_any_noise(blobs):
    """No outlier: every point is in one of the 3 clusters."""
    data, _ = blobs

    fit = do_hdbscan(data, "euclidean", min_clust=5, min_smpl=5)

    assert (fit["pred_clust"] != -1).all()
    assert fit["n_clust"] == 3
    assert fit["noise"] == 0


def test_hdbscan_noise_is_a_percentage_of_the_sample(blobs_with_outliers):
    """3 noise points out of 93."""
    data, _ = blobs_with_outliers

    fit = do_hdbscan(data, "euclidean", min_clust=5, min_smpl=5)

    assert fit["noise"] == pytest.approx(100 * 3 / 93)


@pytest.mark.parametrize("index", INDICES)
def test_hdbscan_indices_ignore_the_noise_points(index, blobs_with_outliers, blobs):
    """Same value as on the three blobs alone."""
    data, _ = blobs_with_outliers
    blob_data, classes = blobs

    fit = do_hdbscan(data, "euclidean", min_clust=5, min_smpl=5)

    assert fit[index] == pytest.approx(INDICES[index](blob_data, classes))


def test_hdbscan_smallest_cluster_follows_min_clust(blobs):
    """A group of 4 points next to the blobs is a cluster when clusters of 4
    are allowed, and noise when a cluster needs 6 points."""
    data, _ = blobs
    small_group = pd.DataFrame(
        [[50, 50, 50, 50], [50.2, 50, 50, 50], [50, 50.2, 50, 50], [50, 50, 50.2, 50]],
        columns=data.columns,
    )
    with_group = pd.concat([data, small_group], ignore_index=True)

    allowed = do_hdbscan(with_group, "euclidean", min_clust=4, min_smpl=2)
    too_small = do_hdbscan(with_group, "euclidean", min_clust=6, min_smpl=2)

    assert allowed["n_clust"] == 4
    assert too_small["n_clust"] == 3
    assert (too_small["pred_clust"][-4:] == -1).all()


@pytest.fixture
def hdbscan_settings(monkeypatch):
    """Record the settings `do_hdbscan` gives to scikit-learn's HDBSCAN."""
    asked = {}

    def recording_hdbscan(**settings):
        asked.update(settings)
        return HDBSCAN(**settings)

    monkeypatch.setattr(model_fit, "HDBSCAN", recording_hdbscan)
    return asked


def test_do_hdbscan_fits_with_the_settings_it_is_given(hdbscan_settings, blobs):
    """`min_clust` is the smallest cluster, `min_smpl` the neighbourhood size."""
    data, _ = blobs

    fit = do_hdbscan(data, "chebyshev", min_clust=7, min_smpl=4)

    assert hdbscan_settings == {
        "metric": "chebyshev", "min_cluster_size": 7, "min_samples": 4
    }
    assert fit["params"] == {"dist": "chebyshev", "min_clust": 7, "min_smpl": 4}


def test_hdbscan_mahalanobis_distance_is_scaled_by_the_spread_of_each_item(
    hdbscan_settings,
):
    """Mahalanobis distance: each difference is divided by the spread of the
    data in its direction.

    Four points at (+-2, +-1): no correlation, variance 16/3 on x and 4/3 on
    y (sum of squares 16 and 4, divided by n - 1 = 3). Crossing the data
    from left to right (4 units) or from bottom to top (2 units) is then the
    same distance: 4 / sqrt(16/3) = 2 / sqrt(4/3) = sqrt(3).
    """
    data = pd.DataFrame([[2, 1], [2, -1], [-2, 1], [-2, -1]], columns=["x", "y"])

    do_hdbscan(data, "mahalanobis", min_clust=2, min_smpl=1)
    distance = hdbscan_settings["metric"]

    left_to_right = distance(np.array([-2.0, 0.0]), np.array([2.0, 0.0]))
    bottom_to_top = distance(np.array([0.0, -1.0]), np.array([0.0, 1.0]))
    assert left_to_right == pytest.approx(sqrt(3))
    assert bottom_to_top == pytest.approx(sqrt(3))


# --------------------------------------------------------------------------
# LCA (StepMix): two obvious classes
# --------------------------------------------------------------------------

def survey_answers(low, high, n_respondents=120, seed=0):
    """Two classes of equal size answering 5 items on a 0..4 scale; `low` and
    `high` are the probabilities of the five answers in each class."""
    rng = np.random.default_rng(seed)
    classes = np.repeat([0, 1], n_respondents // 2)
    from_low = rng.choice(5, size=(n_respondents, 5), p=low)
    from_high = rng.choice(5, size=(n_respondents, 5), p=high)
    answers = np.where(classes[:, None] == 0, from_low, from_high)
    return pd.DataFrame(answers, columns=list("abcde")), classes


@pytest.fixture(scope="module")
def survey():
    """120 respondents: one class answers low (mostly 0 and 1), the other
    high (mostly 3 and 4)."""
    return survey_answers(low=[0.6, 0.3, 0.1, 0.0, 0.0], high=[0.0, 0.0, 0.1, 0.3, 0.6])


@pytest.fixture(scope="module")
def lca_fits(survey):
    """LCA with 1, 2 and 3 classes on the survey, as `{n classes: result}`."""
    np.random.seed(0)
    data, _ = survey
    return {n: do_StepMix(data, None, n, "categorical", "without") for n in (1, 2, 3)}


def test_lca_finds_the_two_classes(survey, lca_fits):
    _, classes = survey

    assert same_partition(lca_fits[2]["pred_clust"], classes)


def test_lca_result_describes_the_fit(lca_fits):
    fit = lca_fits[2]

    assert fit["model"] == "latent"
    assert fit["n_clust"] == 2
    assert fit["params"] == {
        "msrt": "categorical", "NAs": "without", "covar": "without", "wgt": "without"
    }


@pytest.mark.parametrize("index", INDICES)
def test_lca_indices_are_those_of_its_partition_on_the_answers(index, survey, lca_fits):
    data, _ = survey
    fit = lca_fits[2]

    assert fit[index] == pytest.approx(INDICES[index](data, fit["pred_clust"]))


def test_bic_is_lowest_at_the_true_number_of_classes(lca_fits):
    assert lca_fits[2]["bic"] < lca_fits[1]["bic"]
    assert lca_fits[2]["bic"] < lca_fits[3]["bic"]


def test_log_likelihood_does_not_decrease_with_more_classes(lca_fits):
    assert lca_fits[1]["LL"] < lca_fits[2]["LL"] <= lca_fits[3]["LL"] + 1e-6


def test_one_class_model_has_no_classification_error_and_no_index(lca_fits):
    fit = lca_fits[1]

    assert fit["classif_error"] == pytest.approx(0)
    for index in INDICES:
        assert np.isnan(fit[index]), index


def test_lca_accepts_a_number_of_classes_read_from_a_table(survey):
    """A numpy integer (as in a DataFrame column), which StepMix refuses as is."""
    data, classes = survey

    labels = do_StepMix(data, None, np.int64(2), "categorical", "without", refit=True)

    assert same_partition(labels, classes)


def test_continuous_lca_finds_separated_classes(blobs):
    """`msrt='continuous'`: Gaussian items instead of categories.

    The blobs are rescaled between 0 and 1: read as categories (integers)
    every answer would be 0 and the classes could not be told apart.
    """
    data, classes = blobs
    data = data / 100  # classes around 0, 0.1 and 0.2

    fit = do_StepMix(data, None, 3, "continuous", "without")

    assert same_partition(fit["pred_clust"], classes)
    assert fit["params"]["msrt"] == "continuous"


# --------------------------------------------------------------------------
# LCA: the likelihood and what is derived from it
# --------------------------------------------------------------------------
#
# With a single class the model has a closed form: the probability of each
# answer to an item is its share in the sample. Its log-likelihood, its
# number of parameters and its information criteria can then be written
# without StepMix.

N_PARAMETERS_ONE_CLASS = 5 * 4        # 5 items x (5 answers - 1)
N_PARAMETERS_TWO_CLASSES = 2 * 20 + 1  # both classes, plus one class share


def log_likelihood_of_one_class(data):
    """Sum over the items and the answers of count x log(share)."""
    total = 0.0
    for item in data.columns:
        counts = data[item].value_counts()
        total += (counts * np.log(counts / len(data))).sum()
    return total


def test_stored_log_likelihood_is_the_mean_per_respondent(survey, lca_fits):
    """`LL` is the log-likelihood divided by the number of respondents
    (`lrt` multiplies it back)."""
    data, _ = survey

    assert lca_fits[1]["LL"] == pytest.approx(
        log_likelihood_of_one_class(data) / len(data), rel=1e-6
    )


def test_aic_and_bic_follow_from_the_log_likelihood(survey, lca_fits):
    """AIC = 2 p - 2 logL and BIC = p log(n) - 2 logL, p parameters, n respondents."""
    data, _ = survey
    n, p = len(data), N_PARAMETERS_ONE_CLASS
    log_l = log_likelihood_of_one_class(data)
    fit = lca_fits[1]

    assert fit["aic"] == pytest.approx(2 * p - 2 * log_l, rel=1e-6)
    assert fit["bic"] == pytest.approx(p * log(n) - 2 * log_l, rel=1e-6)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "StepMix 3.0.0 computes the sample-size adjusted BIC with a penalty of "
        "p log(n (n + 2) / 24) where Sclove (1987) has p log((n + 2) / 24): the "
        "`sabic` column penalises more than the BIC instead of less. Upstream "
        "bug, not in this repository. Remove this marker if the column is "
        "corrected here or in StepMix."
    ),
)
def test_sabic_is_the_sample_size_adjusted_bic(survey, lca_fits):
    """Sclove's adjusted BIC replaces n by (n + 2) / 24 in the BIC penalty:
    p log((n + 2) / 24) - 2 logL."""
    data, _ = survey
    n, p = len(data), N_PARAMETERS_ONE_CLASS
    log_l = log_likelihood_of_one_class(data)

    assert lca_fits[1]["sabic"] == pytest.approx(
        p * log((n + 2) / 24) - 2 * log_l, rel=1e-6
    )


def test_residual_degrees_of_freedom_are_patterns_minus_parameters(survey, lca_fits):
    """`df` = number of distinct response patterns - number of parameters:
    21 fewer with two classes than with one."""
    data, _ = survey
    n_patterns = len(data.drop_duplicates())

    assert lca_fits[1]["df"] == n_patterns - N_PARAMETERS_ONE_CLASS
    assert lca_fits[2]["df"] == n_patterns - N_PARAMETERS_TWO_CLASSES


# --------------------------------------------------------------------------
# LCA: classification quality, on classes that overlap
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def overlapping_fit():
    """A 3-class LCA on two classes that overlap, and the same model fitted
    directly with StepMix from the same random state: `(result, model, data)`.

    The second fit gives the probability of each class for each respondent
    (the posteriors), from which the classification error and the entropy
    can be recomputed. Three classes, so that "1 - the highest probability"
    is not simply the lowest one.
    """
    data, _ = survey_answers(
        low=[0.35, 0.3, 0.2, 0.1, 0.05], high=[0.05, 0.1, 0.2, 0.3, 0.35],
        n_respondents=300,
    )
    np.random.seed(1)
    result = do_StepMix(data, None, 3, "categorical", "without")
    np.random.seed(1)
    model = build_latent_model(3, "categorical", "without").fit(data)
    return result, model, data


def test_classification_error_is_the_mean_doubt_on_the_assigned_class(overlapping_fit):
    """1 - probability of the most likely class, averaged over the respondents.
    Not zero here: the classes overlap."""
    result, model, data = overlapping_fit
    posteriors = model.predict_proba(data)

    assert 0.01 < result["classif_error"] < 0.5
    assert result["classif_error"] == pytest.approx(np.mean(1 - posteriors.max(axis=1)))


def test_relative_entropy_is_one_minus_the_scaled_entropy_of_the_posteriors(
    overlapping_fit,
):
    """1 - sum(-p log p) / (n log K): 1 when every respondent is classified
    with certainty, 0 when the classes are equally likely for everyone."""
    result, model, data = overlapping_fit
    posteriors = np.clip(model.predict_proba(data), 1e-15, 1)
    entropy = -(posteriors * np.log(posteriors)).sum()

    assert 0 < result["relative_entropy"] < 0.99
    assert result["relative_entropy"] == pytest.approx(
        1 - entropy / (len(data) * log(3)), abs=1e-6
    )


def test_classification_is_certain_when_the_classes_are_obvious(lca_fits):
    """Every respondent belongs to its class with a probability close to 1."""
    fit = lca_fits[2]

    assert fit["classif_error"] == pytest.approx(0, abs=0.01)
    assert fit["relative_entropy"] == pytest.approx(1, abs=0.01)
