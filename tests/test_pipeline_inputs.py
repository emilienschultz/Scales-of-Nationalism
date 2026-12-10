"""Which data each stage of the pipeline receives (`process_dataset`).

Preprocessing depends on the model and has to be the same for the fit and
for its null:

- k-means, AHC and HDBSCAN get the standardized answers;
- a categorical LCA gets the raw answers minus 1 (1..5 becomes 0..4, as
  StepMix expects), a continuous LCA the standardized answers;
- the random datasets of the gap statistic are drawn from the data the
  model itself was fitted on.

The fits are replaced by recorders that note the data they are given and
return a made-up partition, so these tests run in a moment and do not depend
on what the algorithms find.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

import process_dataset as pipeline
from src.model_eval import get_metrics


@pytest.fixture
def answers():
    """40 respondents, 4 items answered 1..5."""
    values = np.random.default_rng(0).integers(1, 6, size=(40, 4))
    return pd.DataFrame(values, columns=["a", "b", "c", "d"])


@pytest.fixture
def standardized(answers):
    """The answers with mean 0 and standard deviation 1 on each item."""
    return pd.DataFrame(StandardScaler().fit_transform(answers), columns=answers.columns)


@pytest.fixture
def received(monkeypatch):
    """Replace the fits of the pipeline by recorders.

    After a run, `received["kmeans"]` lists the datasets given to the k-means
    fits (same for "AHC", "HDBSCAN" and "latent"), and `received["null"]`
    the `(model, dataset)` pairs given to the gap statistic.
    """
    seen = {"latent": [], "kmeans": [], "AHC": [], "HDBSCAN": [], "null": []}

    def made_up_fit(model, params, n, data, **extra):
        seen[model].append(data)
        labels = np.arange(len(data)) % max(n, 1)
        return get_metrics(model, params, n, data, labels, **extra)

    def fake_stepmix(data, controls, n, msrt, covar):
        params = {"msrt": msrt, "NAs": "without", "covar": covar, "wgt": "without"}
        return made_up_fit("latent", params, n, data)

    def fake_kmeans(data, n, dist, link):
        return made_up_fit("kmeans", {"dist": dist, "link": link}, n, data)

    def fake_ahc(data, n, dist, link):
        return made_up_fit("AHC", {"dist": dist, "link": link}, n, data)

    def fake_hdbscan(data, dist, min_clust, min_smpl):
        params = {"dist": dist, "min_clust": min_clust, "min_smpl": min_smpl}
        return made_up_fit("HDBSCAN", params, 2, data, noise=0.0)

    def fake_bootstrap(data, controls, n, model, params, iter_num):
        seen["null"].append((model, data))
        row = {"model": model, "params": params, "n_clust": n, "silhouette": 0.1,
               "calinski_harabasz": 1.0, "davies_bouldin": 1.0, "dunn": 1.0,
               "bootstrap_iter": iter_num + 1}
        return pd.DataFrame([row])

    monkeypatch.setattr(pipeline, "do_StepMix", fake_stepmix)
    monkeypatch.setattr(pipeline, "do_kmeans", fake_kmeans)
    monkeypatch.setattr(pipeline, "do_AHC", fake_ahc)
    monkeypatch.setattr(pipeline, "do_hdbscan", fake_hdbscan)
    monkeypatch.setattr(pipeline, "bootstrap_gap", fake_bootstrap)
    return seen


def run(data, **settings):
    """A short run: k up to 3, 2 random datasets, no HDBSCAN unless asked."""
    settings = {"run_hdbscan": False, **settings}
    return pipeline.process_dataset(
        data, max_clust=3, gap_iters=2, n_jobs=1, verbose=False, **settings
    )


def all_equal(datasets, expected):
    """Every dataset of the list is `expected`."""
    return len(datasets) > 0 and all(
        np.allclose(np.asarray(d, dtype=float), np.asarray(expected, dtype=float))
        for d in datasets
    )


def given_to_the_null(received, model):
    return [data for name, data in received["null"] if name == model]


# --------------------------------------------------------------------------
# Default settings: the notebook's procedure
# --------------------------------------------------------------------------

@pytest.mark.parametrize("model", ["kmeans", "AHC", "HDBSCAN"])
def test_distance_models_get_the_standardized_answers(
    model, received, answers, standardized
):
    run(answers, run_hdbscan=(model == "HDBSCAN"))

    assert all_equal(received[model], standardized)


def test_categorical_lca_gets_the_raw_answers_minus_one(received, answers):
    """1..5 becomes 0..4: not standardized, and starting at 0."""
    run(answers)

    assert all_equal(received["latent"], answers - 1)
    assert received["latent"][0].min().min() == 0


@pytest.mark.parametrize("model", ["kmeans", "AHC"])
def test_null_of_distance_models_is_drawn_from_the_standardized_answers(
    model, received, answers, standardized
):
    run(answers)

    assert all_equal(given_to_the_null(received, model), standardized)


def test_null_of_categorical_lca_is_drawn_from_the_answers_minus_one(received, answers):
    run(answers)

    assert all_equal(given_to_the_null(received, "latent"), answers - 1)


def test_hdbscan_has_no_null(received, answers):
    """It chooses its number of clusters itself: no gap statistic."""
    run(answers, run_hdbscan=True)

    assert given_to_the_null(received, "HDBSCAN") == []
    assert {model for model, _ in received["null"]} == {"kmeans", "AHC", "latent"}


# --------------------------------------------------------------------------
# Options
# --------------------------------------------------------------------------

def test_answers_already_starting_at_0_are_left_as_they_are(received, answers):
    """`subtract_one=False`."""
    from_zero = answers - 1

    run(from_zero, subtract_one=False)

    assert all_equal(received["latent"], from_zero)
    assert all_equal(given_to_the_null(received, "latent"), from_zero)


def test_continuous_lca_gets_the_standardized_answers(received, answers, standardized):
    """`msrt='continuous'`: the same data as the distance models, also for
    its null."""
    run(answers, msrt="continuous")

    assert all_equal(received["latent"], standardized)
    assert all_equal(given_to_the_null(received, "latent"), standardized)


def test_without_standardization_distance_models_get_the_raw_answers(received, answers):
    """`standardize=False`."""
    run(answers, standardize=False)

    assert all_equal(received["kmeans"], answers)
    assert all_equal(received["AHC"], answers)
    assert all_equal(given_to_the_null(received, "kmeans"), answers)


# --------------------------------------------------------------------------
# The grid
# --------------------------------------------------------------------------

def test_every_k_is_fitted_and_given_a_null(received, answers):
    """k from 1 to 3 for LCA and AHC, from 2 for k-means; the null from 2
    for k-means and AHC, from 1 for LCA, with 2 random datasets each.

    9 k-means settings (3 distances x 3 centres), 13 AHC settings (4
    distances x 3 linkages, plus Ward), 1 LCA setting.
    """
    run(answers)

    assert len(received["latent"]) == 1 * 3
    assert len(received["kmeans"]) == 9 * 2
    assert len(received["AHC"]) == 13 * 3
    assert len(given_to_the_null(received, "latent")) == 1 * 3 * 2
    assert len(given_to_the_null(received, "kmeans")) == 9 * 2 * 2
    assert len(given_to_the_null(received, "AHC")) == 13 * 2 * 2
