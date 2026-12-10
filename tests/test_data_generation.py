"""The synthetic data generator (`src/data_gen.py`).

`generate_clusters` draws respondents in known classes, bins their answers
to a 1..5 Likert scale, and can degrade the data in two ways: random points
without a class (`noise_prop`) and answers replaced by another value
(`answer_noise`).
"""

import numpy as np
import pandas as pd
import pytest

from src.data_gen import SimConfig, generate_clusters


def scenario(**changes):
    """A small scenario: 600 respondents, 8 items, 3 classes, no label flip."""
    settings = dict(
        n_samples=600, n_features=8, n_informative=8, n_classes=3, flip_y=0.0
    )
    settings.update(changes)
    return SimConfig(**settings)


# --------------------------------------------------------------------------
# Shape and scale of the data
# --------------------------------------------------------------------------

def test_one_row_per_respondent_and_one_column_per_item():
    data, classes = generate_clusters(scenario())

    assert data.shape == (600, 8)
    assert list(data.columns) == ["V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8"]
    assert len(classes) == 600


def test_likert_answers_are_integers_from_1_to_5():
    data, _ = generate_clusters(scenario())

    assert set(np.unique(data)) == {1, 2, 3, 4, 5}
    assert all(pd.api.types.is_integer_dtype(dtype) for dtype in data.dtypes)


def test_every_item_uses_the_whole_scale():
    """Each item is rescaled on its own: its lowest answer is 1, its highest 5."""
    data, _ = generate_clusters(scenario())

    assert (data.min() == 1).all()
    assert (data.max() == 5).all()


def test_likert_answer_is_the_nearest_of_five_evenly_spaced_levels():
    """For each item, the levels 1 to 5 are spread evenly from its lowest to
    its highest continuous value; a respondent gets the nearest level."""
    continuous, _ = generate_clusters(scenario(likert=False))
    likert, _ = generate_clusters(scenario(likert=True))

    for item in continuous.columns:
        values = continuous[item].to_numpy()
        levels = np.linspace(values.min(), values.max(), 5)
        nearest = np.abs(values[:, None] - levels[None, :]).argmin(axis=1) + 1
        assert (likert[item].to_numpy() == nearest).all(), item


def test_without_likert_the_answers_stay_continuous():
    data, _ = generate_clusters(scenario(likert=False))

    assert not np.allclose(data, np.round(data))


def test_default_scenario_is_the_replication_baseline():
    """830 respondents, 23 Likert items all carrying the classes, 4 classes."""
    default = SimConfig()
    data, classes = generate_clusters(default)

    assert data.shape == (830, 23)
    assert set(classes) == {0, 1, 2, 3}
    assert (default.n_informative, default.n_redundant) == (23, 0)
    assert default.likert
    assert (default.noise_prop, default.answer_noise) == (0.0, 0.0)


# --------------------------------------------------------------------------
# Features that do not carry the classes
# --------------------------------------------------------------------------

def between_class_share(data, classes):
    """For each item, the share of its variance that lies between the classes."""
    class_means = data.groupby(classes).transform("mean")
    return class_means.var() / data.var()


def test_uninformative_features_do_not_separate_the_classes():
    """3 informative items out of 8: the 5 others are drawn at random,
    whatever the class (which columns they are is not fixed)."""
    data, classes = generate_clusters(scenario(n_informative=3, likert=False))
    share = between_class_share(data, classes)

    assert (share > 0.3).sum() == 3
    assert (share < 0.03).sum() == 5


def test_redundant_features_are_combinations_of_the_informative_ones():
    """5 informative items and 3 redundant ones: 8 columns, but only 5
    independent directions (the rank of the table)."""
    data, _ = generate_clusters(scenario(n_informative=5, n_redundant=3, likert=False))
    all_informative, _ = generate_clusters(scenario(likert=False))

    assert np.linalg.matrix_rank(data.to_numpy()) == 5
    assert np.linalg.matrix_rank(all_informative.to_numpy()) == 8


# --------------------------------------------------------------------------
# Classes
# --------------------------------------------------------------------------

def test_classes_have_equal_sizes_by_default():
    _, classes = generate_clusters(scenario())

    assert list(np.bincount(classes)) == [200, 200, 200]


def test_class_balance_sets_the_relative_sizes():
    _, classes = generate_clusters(scenario(class_balance=(0.5, 0.25, 0.25)))

    assert np.bincount(classes) == pytest.approx([300, 150, 150], abs=2)


def test_class_balance_given_as_counts_is_the_same_as_proportions():
    by_share = generate_clusters(scenario(class_balance=(0.5, 0.25, 0.25)))
    by_count = generate_clusters(scenario(class_balance=(400, 200, 200)))

    pd.testing.assert_frame_equal(by_share[0], by_count[0])
    assert (by_share[1] == by_count[1]).all()


def test_class_balance_must_have_one_entry_per_class():
    with pytest.raises(ValueError, match="class_balance"):
        generate_clusters(scenario(class_balance=(0.5, 0.5)))


def test_classes_are_easier_to_tell_apart_with_a_larger_separation():
    """Share of the variance of the answers that lies between the classes."""

    def between_class_share(class_sep):
        data, classes = generate_clusters(scenario(class_sep=class_sep, likert=False))
        class_means = data.groupby(classes).transform("mean")
        return class_means.var().sum() / data.var().sum()

    assert between_class_share(0.5) < between_class_share(2) < between_class_share(8)


def test_same_seed_gives_the_same_data():
    first = generate_clusters(scenario(random_state=3))
    second = generate_clusters(scenario(random_state=3))
    other_seed = generate_clusters(scenario(random_state=4))

    pd.testing.assert_frame_equal(first[0], second[0])
    assert not first[0].equals(other_seed[0])


# --------------------------------------------------------------------------
# Random points (noise_prop)
# --------------------------------------------------------------------------

def test_random_points_replace_a_share_of_the_respondents():
    """20% of 600: 120 points without a true class (-1), 480 with one."""
    data, classes = generate_clusters(scenario(noise_prop=0.2))

    assert len(data) == 600
    assert (classes == -1).sum() == 120
    assert list(np.bincount(classes[classes != -1])) == [160, 160, 160]


def test_random_points_are_spread_over_the_respondents():
    """They are shuffled in, not appended at the end."""
    _, classes = generate_clusters(scenario(noise_prop=0.2))
    in_first_half = (classes[:300] == -1).sum()

    assert 30 < in_first_half < 90


def test_no_random_point_by_default():
    _, classes = generate_clusters(scenario())

    assert (classes != -1).all()


def test_random_points_are_uniform_over_the_range_of_the_respondents():
    """Before the Likert binning, a random point is drawn evenly between the
    lowest and the highest value of each item among the respondents who have
    a class: each quarter of that range gets a quarter of the 120 x 8 values.
    """
    data, classes = generate_clusters(scenario(noise_prop=0.2, likert=False))
    with_class = data[classes != -1]
    random_points = data[classes == -1]

    position = (random_points - with_class.min()) / (with_class.max() - with_class.min())
    position = position.to_numpy().ravel()
    quarters = np.histogram(position, bins=[0, 0.25, 0.5, 0.75, 1])[0] / position.size

    assert position.min() >= 0 and position.max() <= 1
    assert quarters == pytest.approx(0.25, abs=0.05)


def test_random_points_have_no_structure():
    """The answers of the respondents go together, since they come from
    classes: some items are strongly correlated. Among the random points no
    two items are."""
    data, classes = generate_clusters(scenario(noise_prop=0.5, likert=False))

    def strongest_correlation(points):
        correlations = points.corr().to_numpy()
        return np.abs(correlations[~np.eye(8, dtype=bool)]).max()

    assert strongest_correlation(data[classes != -1]) > 0.5
    assert strongest_correlation(data[classes == -1]) < 0.2


# --------------------------------------------------------------------------
# Answer noise (answer_noise)
# --------------------------------------------------------------------------

@pytest.fixture
def clean():
    """The answers without any noise."""
    return generate_clusters(scenario())


def test_answer_noise_replaces_that_share_of_the_answers(clean):
    """20% of the 600 x 8 = 4800 answers, give or take the draw."""
    noisy, _ = generate_clusters(scenario(answer_noise=0.2))
    changed = (noisy != clean[0]).to_numpy().mean()

    assert changed == pytest.approx(0.2, abs=0.03)


def test_a_replaced_answer_is_always_another_value(clean):
    """With a probability of 1, not a single answer is left as it was."""
    noisy, _ = generate_clusters(scenario(answer_noise=1.0))

    assert (noisy != clean[0]).to_numpy().all()
    assert set(np.unique(noisy)) <= {1, 2, 3, 4, 5}


def test_the_four_other_values_are_equally_likely(clean):
    """Steps from the old answer to the new one, around the scale (5 -> 1):
    1, 2, 3 and 4 each come up a quarter of the time."""
    noisy, _ = generate_clusters(scenario(answer_noise=1.0))
    steps = (noisy.to_numpy() - clean[0].to_numpy()) % 5
    shares = np.bincount(steps.ravel(), minlength=5) / steps.size

    assert shares[0] == 0
    assert shares[1:] == pytest.approx(0.25, abs=0.03)


def test_answers_are_replaced_independently_of_each_other(clean):
    """Each answer has its own draw. With a probability of 0.5, the number
    of replaced answers of a respondent (out of 8) is then binomial: mean
    8 x 0.5 = 4 and variance 8 x 0.5 x 0.5 = 2. If the draw was made once
    per respondent, the variance would be 16."""
    noisy, _ = generate_clusters(scenario(answer_noise=0.5))
    replaced_per_respondent = (noisy != clean[0]).sum(axis=1)

    assert replaced_per_respondent.mean() == pytest.approx(4, abs=0.25)
    assert replaced_per_respondent.var() == pytest.approx(2, abs=0.5)


def test_replacement_values_are_drawn_independently_of_each_other(clean):
    """The new value of an answer does not depend on the other answers of
    the respondent: the 8 steps of a respondent are the same step for about
    4 x (1/4)^8 of them, that is practically none."""
    noisy, _ = generate_clusters(scenario(answer_noise=1.0))
    steps = (noisy.to_numpy() - clean[0].to_numpy()) % 5
    same_step_everywhere = (steps == steps[:, [0]]).all(axis=1)

    assert same_step_everywhere.mean() < 0.01


def test_answer_noise_leaves_the_classes_unchanged(clean):
    """Response error: every respondent keeps its true class."""
    _, classes = generate_clusters(scenario(answer_noise=0.5))

    assert (classes == clean[1]).all()


def test_answers_no_longer_depend_on_the_class_at_0_8():
    """An answer is kept with probability 0.2 and becomes each of the four
    other values with probability 0.8 / 4 = 0.2: whatever the class and the
    item, the five values are equally likely.

    Measured by the largest gap between two classes in the share of one
    answer to one item (3 classes of 1000 respondents). Without noise the
    classes answer very differently, so the test fails if the noise does
    nothing.
    """

    def largest_gap_between_classes(data, classes):
        gaps = []
        for item in data.columns:
            shares = pd.crosstab(classes, data[item], normalize="index")
            gaps.append((shares.max() - shares.min()).max())
        return max(gaps)

    clean_data, classes = generate_clusters(scenario(n_samples=3000))
    noisy_data, _ = generate_clusters(scenario(n_samples=3000, answer_noise=0.8))
    shares = np.bincount(noisy_data.to_numpy().ravel(), minlength=6)[1:] / noisy_data.size

    assert largest_gap_between_classes(clean_data, classes) > 0.4
    assert largest_gap_between_classes(noisy_data, classes) < 0.08
    assert shares == pytest.approx(0.2, abs=0.02)


def test_noise_levels_are_nested(clean):
    """An answer replaced at 0.2 is replaced by the same value at 0.5."""
    at_02, _ = generate_clusters(scenario(answer_noise=0.2))
    at_05, _ = generate_clusters(scenario(answer_noise=0.5))
    replaced_at_02 = (at_02 != clean[0]).to_numpy()

    assert replaced_at_02.any()
    assert (at_05.to_numpy()[replaced_at_02] == at_02.to_numpy()[replaced_at_02]).all()


def test_answer_noise_needs_likert_answers():
    with pytest.raises(ValueError, match="likert"):
        generate_clusters(scenario(answer_noise=0.1, likert=False))
