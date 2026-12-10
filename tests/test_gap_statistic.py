"""The gap statistic (`bootstrap_gap` and `compute_gap` in `src/model_select.py`).

The gap compares the index of a fit on the data with the same index on fits
of uniform random data (the null). `compute_gap` is checked on null values
written by hand; `bootstrap_gap` is checked for the random data it draws.
The choice of k from the gaps is in `test_k_selection.py`.
"""

from math import log, sqrt

import numpy as np
import pandas as pd
import pytest
from helpers import AHC, KMEANS, KMEANS_MANHATTAN, LCA, make_blobs_data
from scipy.stats import kstest

from src import model_select
from src.model_select import bootstrap_gap, compute_gap


def gap_of(index, on_data, on_null, k=2):
    """Gap row of one index: `on_data` is the value of the fit on the data,
    `on_null` the values of the fits on the random datasets."""
    model_results = pd.DataFrame(
        [{"model": "kmeans", "params": KMEANS, "n_clust": k, index: on_data}]
    )
    bootstrap_results = pd.DataFrame(
        {
            "model": "kmeans",
            "params": [KMEANS] * len(on_null),
            "n_clust": k,
            index: on_null,
        }
    )
    gaps = compute_gap(bootstrap_results, model_results, "kmeans", KMEANS, [index])
    return gaps.iloc[0]


# --------------------------------------------------------------------------
# compute_gap: the formula
# --------------------------------------------------------------------------

def test_gap_is_the_log_ratio_of_the_fit_to_the_null():
    """Higher-is-better index: gap = log(value on the data) - log(mean null value).

    Null values 10 and 30 (mean 20), value on the data 80: gap = log(80 / 20).

    The null level is the log of the mean, where Tibshirani takes the mean
    of the logs (log(17.3) here). Known and kept from the original code.
    """
    row = gap_of("calinski_harabasz", on_data=80, on_null=[10, 30])

    assert row["calinski_harabasz_gs"] == pytest.approx(log(80 / 20))


def test_gap_of_davies_bouldin_is_reversed():
    """Lower is better: gap = log(mean null value) - log(value on the data).

    Null values 2 and 4 (mean 3), value on the data 0.75: gap = log(3 / 0.75).
    """
    row = gap_of("davies_bouldin", on_data=0.75, on_null=[2, 4])

    assert row["davies_bouldin_gs"] == pytest.approx(log(3 / 0.75))


def test_silhouette_is_rescaled_to_0_1_before_the_log():
    """(silhouette + 1) / 2, since a silhouette can be negative.

    Data: 0.76 -> 0.88. Null: 0.0 and 0.2 -> 0.5 and 0.6, mean 0.55.
    """
    row = gap_of("silhouette", on_data=0.76, on_null=[0.0, 0.2])

    assert row["silhouette_gs"] == pytest.approx(log(0.88 / 0.55))


def test_a_negative_silhouette_still_has_a_gap():
    """Data: -0.2 -> 0.4. Null: -0.4 and -0.2 -> 0.3 and 0.4, mean 0.35."""
    row = gap_of("silhouette", on_data=-0.2, on_null=[-0.4, -0.2])

    assert row["silhouette_gs"] == pytest.approx(log(0.4 / 0.35))


def test_s_is_the_spread_of_the_log_null_values():
    """s = sd(log null values) x sqrt(1 + 1/B), B = number of random datasets.

    With two null values the standard deviation of their logs is half their
    difference: (log 30 - log 10) / 2, and B = 2.
    """
    row = gap_of("calinski_harabasz", on_data=80, on_null=[10, 30])
    sd_of_logs = (log(30) - log(10)) / 2

    assert row["calinski_harabasz_s"] == pytest.approx(sd_of_logs * sqrt(1 + 1 / 2))


def test_s_of_the_silhouette_is_computed_on_the_rescaled_values():
    """Null 0.0 and 0.2 -> 0.5 and 0.6."""
    row = gap_of("silhouette", on_data=0.76, on_null=[0.0, 0.2])
    sd_of_logs = (log(0.6) - log(0.5)) / 2

    assert row["silhouette_s"] == pytest.approx(sd_of_logs * sqrt(1 + 1 / 2))


# --------------------------------------------------------------------------
# compute_gap: a larger gap always means "more structure than the null"
# --------------------------------------------------------------------------

# index, a value better than the null (null = 1.0 at every draw), a worse one
BETTER_AND_WORSE = [
    ("silhouette", 0.8, 0.1),         # null silhouette set to 0.5 below
    ("calinski_harabasz", 5.0, 0.5),
    ("davies_bouldin", 0.5, 5.0),     # lower is better
    ("dunn", 5.0, 0.5),
]


@pytest.mark.parametrize("index, better, worse", BETTER_AND_WORSE)
def test_gap_sign_tells_if_the_fit_beats_the_null(index, better, worse):
    null_value = 0.5 if index == "silhouette" else 1.0
    null = [null_value] * 3

    assert gap_of(index, better, null)[f"{index}_gs"] > 0
    assert gap_of(index, null_value, null)[f"{index}_gs"] == pytest.approx(0)
    assert gap_of(index, worse, null)[f"{index}_gs"] < 0


# --------------------------------------------------------------------------
# compute_gap: which rows are read
# --------------------------------------------------------------------------

def test_each_k_is_compared_with_the_null_fits_of_the_same_k():
    """k=2: 40 against a null of 10. k=3: 90 against a null of 30."""
    model_results = pd.DataFrame(
        [
            {"model": "kmeans", "params": KMEANS, "n_clust": 2, "dunn": 40},
            {"model": "kmeans", "params": KMEANS, "n_clust": 3, "dunn": 90},
        ]
    )
    bootstrap_results = pd.DataFrame(
        {
            "model": "kmeans",
            "params": [KMEANS] * 4,
            "n_clust": [2, 2, 3, 3],
            "dunn": [10, 10, 30, 30],
        }
    )

    gaps = compute_gap(bootstrap_results, model_results, "kmeans", KMEANS, ["dunn"])

    assert list(gaps["n_clust"]) == [2, 3]
    assert gaps["dunn_gs"].tolist() == pytest.approx([log(4), log(3)])


def test_the_fit_is_looked_up_for_its_own_configuration():
    """Neither another algorithm nor another setting of the same algorithm
    gets mixed in, even with the same k."""
    model_results = pd.DataFrame(
        [
            {"model": "AHC", "params": AHC, "n_clust": 2, "dunn": 1000},
            {"model": "kmeans", "params": KMEANS_MANHATTAN, "n_clust": 2, "dunn": 500},
            {"model": "kmeans", "params": KMEANS, "n_clust": 2, "dunn": 40},
        ]
    )
    bootstrap_results = pd.DataFrame(
        {"model": "kmeans", "params": [KMEANS] * 2, "n_clust": 2, "dunn": [10, 10]}
    )

    gaps = compute_gap(bootstrap_results, model_results, "kmeans", KMEANS, ["dunn"])

    assert gaps["dunn_gs"].iloc[0] == pytest.approx(log(40 / 10))


# --------------------------------------------------------------------------
# bootstrap_gap: the random data
# --------------------------------------------------------------------------

@pytest.fixture
def null_data(monkeypatch):
    """Replace the fits by a recorder, to look at the random data they get.

    After a call to `bootstrap_gap`, `null_data["drawn"]` is the dataset the
    model was fitted on.
    """
    seen = {}

    def recorder(model):
        def fake_fit(data, *args, **kwargs):
            seen["drawn"] = data
            return {"model": model, "n_clust": 2, "pred_clust": np.zeros(len(data)),
                    "silhouette": 0.1}
        return fake_fit

    monkeypatch.setattr(model_select, "do_kmeans", recorder("kmeans"))
    monkeypatch.setattr(model_select, "do_AHC", recorder("AHC"))
    monkeypatch.setattr(model_select, "do_StepMix", recorder("latent"))
    return seen


@pytest.fixture
def likert():
    """500 respondents, 4 items answered 0..4 (the data LCA is fitted on).

    Most answers are 0 (60%), so that a uniform draw cannot be mistaken for
    the data.
    """
    answers = np.random.default_rng(0).choice(
        5, size=(500, 4), p=[0.6, 0.2, 0.1, 0.05, 0.05]
    )
    return pd.DataFrame(answers, columns=["a", "b", "c", "d"])


@pytest.fixture
def clustered():
    """600 points in 3 tight groups: nothing like a uniform cloud."""
    data, _ = make_blobs_data(n_per_class=200)
    return data


def position_in_range(drawn, data):
    """Each drawn value as a position between the lowest (0) and the highest
    (1) value of its column in the data."""
    return ((drawn - data.min()) / (data.max() - data.min())).to_numpy().ravel()


@pytest.mark.parametrize("model, params", [("kmeans", KMEANS), ("AHC", AHC)])
def test_null_of_distance_models_stays_within_the_data_range(
    model, params, null_data, clustered
):
    bootstrap_gap(clustered, None, 2, model, params, iter_num=0)
    drawn = null_data["drawn"]

    assert drawn.shape == clustered.shape
    assert list(drawn.columns) == list(clustered.columns)
    assert (drawn.min() >= clustered.min()).all()
    assert (drawn.max() <= clustered.max()).all()


def test_null_of_distance_models_is_uniform_over_the_data_range(null_data, clustered):
    """Each quarter of the range of an item gets a quarter of the draws
    (2400 values): the null is spread evenly from the lowest to the highest
    value, whatever the shape of the data.

    The second check is the Kolmogorov-Smirnov distance to the uniform
    distribution: the largest difference between "share of the draws below
    x" and x itself. For 2400 uniform draws it is under 0.033 99 times out of
    100; a bell-shaped draw cut at the range gives about 0.08.
    """
    bootstrap_gap(clustered, None, 2, "kmeans", KMEANS, iter_num=0)
    positions = position_in_range(null_data["drawn"], clustered)
    quarters = np.histogram(positions, bins=[0, 0.25, 0.5, 0.75, 1])[0] / positions.size

    assert quarters == pytest.approx(0.25, abs=0.04)
    assert kstest(positions, "uniform").statistic < 0.033


def test_the_model_is_fitted_on_the_random_data_not_on_the_data(null_data, clustered):
    """The data has three groups and nothing in between: no value falls
    between 60% and 80% of the range of an item. A fifth of the uniform draw
    does."""
    bootstrap_gap(clustered, None, 2, "kmeans", KMEANS, iter_num=0)

    def share_between_the_groups(values):
        return ((values > 0.6) & (values < 0.8)).mean()

    assert share_between_the_groups(position_in_range(clustered, clustered)) == 0
    assert share_between_the_groups(
        position_in_range(null_data["drawn"], clustered)
    ) == pytest.approx(0.2, abs=0.04)


def test_each_draw_is_a_new_random_dataset(null_data, clustered):
    """Two draws differ: the spread s of the null comes from this."""
    bootstrap_gap(clustered, None, 2, "kmeans", KMEANS, iter_num=0)
    first = null_data["drawn"]
    bootstrap_gap(clustered, None, 2, "kmeans", KMEANS, iter_num=1)
    second = null_data["drawn"]

    assert not np.allclose(first, second)


def test_null_of_categorical_lca_has_every_category_from_lowest_to_highest(
    null_data, likert
):
    """Integers from the lowest to the highest answer, the highest included.

    (The draw is on [min, max + 1) and floored: without the + 1 the highest
    category would never be drawn.)
    """
    bootstrap_gap(likert, None, 2, "latent", LCA, iter_num=0)
    drawn = null_data["drawn"]

    for item in drawn.columns:
        assert sorted(drawn[item].unique()) == [0, 1, 2, 3, 4]


def test_null_of_categorical_lca_draws_every_category_equally(null_data, likert):
    """Each of the 5 answers gets about a fifth of the 2000 draws, although
    60% of the answers in the data are 0."""
    bootstrap_gap(likert, None, 2, "latent", LCA, iter_num=0)
    shares = pd.Series(null_data["drawn"].to_numpy().ravel()).value_counts(normalize=True)

    assert shares.to_numpy() == pytest.approx(0.2, abs=0.04)


def test_null_of_continuous_lca_stays_within_the_data_range(null_data, blobs):
    """No + 1 and no rounding when the latent model is continuous."""
    data, _ = blobs
    continuous = {"msrt": "continuous", "covar": "without"}

    bootstrap_gap(data, None, 2, "latent", continuous, iter_num=0)
    drawn = null_data["drawn"]

    assert (drawn.max() <= data.max()).all()
    assert not np.allclose(drawn, np.floor(drawn))


def test_bootstrap_returns_one_row_without_the_labels(null_data, blobs):
    """Only the indices are kept, with the draw numbered from 1."""
    data, _ = blobs

    row = bootstrap_gap(data, None, 2, "kmeans", KMEANS, iter_num=4)

    assert len(row) == 1
    assert "pred_clust" not in row.columns
    assert row["bootstrap_iter"].iloc[0] == 5


def test_bootstrap_scores_a_real_fit_on_random_data():
    """Without the recorder: the four indices of a k-means on uniform data."""
    data, _ = make_blobs_data()

    row = bootstrap_gap(data, None, 3, "kmeans", KMEANS, iter_num=0).iloc[0]

    assert row["model"] == "kmeans" and row["n_clust"] == 3
    for index in ("silhouette", "calinski_harabasz", "davies_bouldin", "dunn"):
        assert np.isfinite(row[index]), index
