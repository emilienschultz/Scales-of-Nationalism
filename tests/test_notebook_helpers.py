"""Helpers used by the notebooks only, outside the pipeline: the elbow of the
information criteria and the likelihood-ratio test (`src/model_select.py`),
and the Hopkins statistic (`src/hopkins.py`).

The tests of the likelihood-ratio test check its arithmetic (statistic,
degrees of freedom, chi-square p-value). They do not validate the chi-square
reference itself, which is known to be wrong for the number of classes of a
mixture: under a true one-class model it rejects far more often than its
nominal level (this is why the bootstrap test, BLRT, exists).
"""

import numpy as np
import pandas as pd
import pytest

from src.hopkins import hopkins
from src.model_fit import do_StepMix
from src.model_select import elbow_method, lrt


# --------------------------------------------------------------------------
# Elbow of a criterion over the number of classes
# --------------------------------------------------------------------------

def test_elbow_of_a_decreasing_criterion():
    """The BIC drops sharply down to 3 classes, then flattens.

    classes:  1     2    3    4    5    6
    BIC:      1000  600  300  280  270  265
    """
    fits = pd.DataFrame({"n_clust": range(1, 7), "bic": [1000, 600, 300, 280, 270, 265]})

    assert elbow_method(fits, "bic") == 3


RISING = [0.2, 0.9, 0.92, 0.93, 0.94, 0.945]


def test_elbow_of_a_rising_criterion_named_entropy():
    """A criterion that jumps at 2 classes, then barely rises.

    classes:  1    2    3     4     5     6
    value:    0.2  0.9  0.92  0.93  0.94  0.945

    The rising curve is only read when the column is called `entropy`.
    """
    fits = pd.DataFrame({"n_clust": range(1, 7), "entropy": RISING})

    assert elbow_method(fits, "entropy") == 2


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Known bug in elbow_method(): the rising curve is only read for a "
        "column named `entropy`, but the fits (do_StepMix) and the notebook "
        "3_latent_params_exploration.ipynb use `relative_entropy`, which is "
        "then read as a decreasing criterion like the BIC: the answer here is "
        "1 instead of 2. Remove this marker once elbow_method() is fixed."
    ),
)
def test_elbow_of_the_relative_entropy_is_read_on_a_rising_curve():
    """Same values under the name the fits actually use."""
    fits = pd.DataFrame({"n_clust": range(1, 7), "relative_entropy": RISING})

    assert elbow_method(fits, "relative_entropy") == 2


def test_elbow_skips_the_fits_without_a_value():
    """The one-class model has no entropy (NaN): the elbow is found among
    the others.

    classes:  1    2    3    4     5     6
    value:    NaN  0.2  0.9  0.92  0.93  0.94
    """
    fits = pd.DataFrame(
        {"n_clust": range(1, 7), "entropy": [np.nan, 0.2, 0.9, 0.92, 0.93, 0.94]}
    )

    assert elbow_method(fits, "entropy") == 3


# --------------------------------------------------------------------------
# Likelihood-ratio test
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def lca_one_and_two_classes():
    """LCA with 1 and 2 classes on a survey with two obvious classes.

    120 respondents, 5 items answered 0..4: half of them answer low, the
    other half high.
    """
    np.random.seed(0)
    rng = np.random.default_rng(0)
    classes = np.repeat([0, 1], 60)
    low = rng.choice(5, size=(120, 5), p=[0.6, 0.3, 0.1, 0.0, 0.0])
    high = rng.choice(5, size=(120, 5), p=[0.0, 0.0, 0.1, 0.3, 0.6])
    data = pd.DataFrame(np.where(classes[:, None] == 0, low, high), columns=list("abcde"))
    fits = [do_StepMix(data, None, n, "categorical", "without") for n in (1, 2)]
    return pd.DataFrame(fits)


def models(log_likelihoods, residual_df):
    """A table of latent fits as `lrt` reads it, the reference model first."""
    return pd.DataFrame({
        "n_clust": range(1, len(log_likelihoods) + 1),
        "LL": log_likelihoods,
        "df": residual_df,
    })


def test_lrt_matches_the_hand_computation():
    """100 respondents. Mean log-likelihood per respondent: -8.00 with one
    class, -7.97 with two, which has 2 more parameters (residual df 50 -> 48).

    statistic = 2 x 100 x (-7.97 - -8.00) = 6
    p-value   = P(chi-square with 2 df > 6) = exp(-6 / 2) = 0.0498
    """
    result = lrt(models([-8.00, -7.97], residual_df=[50, 48]), n_samples=100)

    assert result["LR ratio"].iloc[1] == pytest.approx(6)
    assert result["LR pval"].iloc[1] == pytest.approx(np.exp(-3))


def test_lrt_statistic_grows_with_the_number_of_respondents():
    """Same gain per respondent on 10 times more respondents: 10 times the
    statistic. p-value = exp(-60 / 2)."""
    result = lrt(models([-8.00, -7.97], residual_df=[50, 48]), n_samples=1000)

    assert result["LR ratio"].iloc[1] == pytest.approx(60)
    assert result["LR pval"].iloc[1] == pytest.approx(np.exp(-30))


def test_lrt_compares_every_model_with_the_first_one():
    """Three classes against one, not against two: 4 more parameters and
    2 x 100 x 0.05 = 10. For 4 df, P(chi-square > x) = exp(-x/2) (1 + x/2)."""
    result = lrt(models([-8.00, -7.97, -7.95], residual_df=[50, 48, 46]), n_samples=100)

    assert result["LR ratio"].iloc[2] == pytest.approx(10)
    assert result["LR pval"].iloc[2] == pytest.approx(np.exp(-5) * (1 + 5))


def test_lrt_has_no_p_value_for_the_reference_model():
    result = lrt(models([-8.00, -7.97], residual_df=[50, 48]), n_samples=100)

    assert result["LR ratio"].iloc[0] == 0
    assert np.isnan(result["LR pval"].iloc[0])


def test_lrt_does_not_reject_for_a_negligible_gain():
    """20 more parameters for a statistic of 2 x 100 x 0.01 = 2."""
    result = lrt(models([-8.00, -7.99], residual_df=[50, 30]), n_samples=100)

    assert result["LR pval"].iloc[1] > 0.99


def test_lrt_reports_the_relative_gain_in_log_likelihood():
    """'L2 reduction' = (LL of the reference - LL) / LL of the reference:
    (-8.00 - -7.60) / -8.00 = 0.05."""
    result = lrt(models([-8.00, -7.60], residual_df=[50, 48]), n_samples=100)

    assert result["L2 reduction"].iloc[1] == pytest.approx(0.05)


def test_lrt_reads_the_number_of_respondents_from_the_stored_labels():
    """Without `n_samples`, it is the length of `pred_clust` (here 100)."""
    fits = models([-8.00, -7.97], residual_df=[50, 48])
    fits["pred_clust"] = [np.zeros(100, dtype=int)] * 2

    assert lrt(fits)["LR ratio"].iloc[1] == pytest.approx(6)


def test_lrt_needs_the_number_of_respondents():
    with pytest.raises(ValueError, match="n_samples"):
        lrt(models([-8.00, -7.97], residual_df=[50, 48]))


def test_lrt_rejects_one_class_when_there_are_two_obvious_ones(lca_one_and_two_classes):
    """On real fits: two classes fit far better than one.

    The statistic is 2 x 120 x (LL2 - LL1), about 570, for 21 more
    parameters: a p-value of practically 0.
    """
    result = lrt(lca_one_and_two_classes)

    assert list(result["n clust"]) == [1, 2]
    assert result["LR ratio"].iloc[1] > 500
    assert result["LR pval"].iloc[1] < 0.001


def test_lrt_statistic_agrees_with_the_aic_of_the_fits(lca_one_and_two_classes):
    """An independent check of the factor n and of the degrees of freedom:
    AIC = 2 x parameters - 2 x log-likelihood, so
    AIC1 - AIC2 = statistic - 2 x (parameters added)."""
    fits = lca_one_and_two_classes
    parameters_added = fits["df"].iloc[0] - fits["df"].iloc[1]

    statistic = lrt(fits)["LR ratio"].iloc[1]

    assert fits["aic"].iloc[0] - fits["aic"].iloc[1] == pytest.approx(
        statistic - 2 * parameters_added
    )


# --------------------------------------------------------------------------
# Hopkins statistic
# --------------------------------------------------------------------------

# The statistic compares two nearest-neighbour distances: from data points to
# the rest of the data (x), and from points drawn uniformly in the bounding
# box of the data to the data (y). It returns x / (x + y): about 0.5 when the
# data fills its box evenly, close to 0 when the data leaves most of the box
# empty. (Many texts use y / (x + y), where clustered data is close to 1.)

def mean_hopkins(make_data, n_draws=20, sampling_size=50):
    """Average of the statistic over several datasets (one value is noisy:
    for 50 points sampled among 150 its standard deviation is about 0.02)."""
    rng = np.random.default_rng(0)
    return np.mean([hopkins(make_data(rng), sampling_size) for _ in range(n_draws)])


def test_hopkins_is_one_half_for_uniform_data():
    """Points spread evenly in a box. The average over 20 datasets is within
    0.03 of 0.5; counting the wrong neighbour on either side (the classic
    mistake with this statistic) gives 0.43 or 0.58."""
    uniform = lambda rng: rng.uniform(0, 1, size=(150, 3))

    assert mean_hopkins(uniform) == pytest.approx(0.5, abs=0.03)


def test_hopkins_uses_the_range_of_each_column():
    """Still 0.5 when the columns have different ranges: the uniform points
    are drawn in the box of the data, column by column."""
    ranges = np.array([1, 50, 1000])
    offsets = np.array([0, 100, -5000])
    uniform = lambda rng: offsets + ranges * rng.uniform(0, 1, size=(150, 3))

    assert mean_hopkins(uniform) == pytest.approx(0.5, abs=0.03)


def test_hopkins_is_close_to_0_for_clustered_data():
    """Three tight groups at three corners of a cube: most of the box is empty."""
    centres = np.array([[0, 0, 0], [10, 0, 10], [0, 10, 10]])
    clustered = lambda rng: np.vstack([rng.normal(c, 0.5, size=(50, 3)) for c in centres])

    assert mean_hopkins(clustered) < 0.1


def test_hopkins_is_also_close_to_0_without_clusters_when_the_box_is_empty():
    """What the statistic measures is how much of the bounding box is left
    empty, not the presence of groups: points spread evenly along a diagonal
    line (one continuous dimension, no cluster) score like clustered data."""

    def along_a_line(rng):
        position = rng.uniform(0, 20, size=(150, 1))
        return position + rng.normal(0, 0.5, size=(150, 3))

    assert mean_hopkins(along_a_line) < 0.15


def test_hopkins_cannot_sample_more_points_than_there_are():
    data = np.random.default_rng(0).uniform(0, 1, size=(20, 3))

    with pytest.raises(Exception, match="bigger"):
        hopkins(data, 21)
