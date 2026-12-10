"""Fixtures shared by the tests (the data itself is described in `helpers.py`)."""

import numpy as np
import pytest

from helpers import TOY_LABELS, TOY_POINTS, make_blobs_data


@pytest.fixture(autouse=True)
def fixed_seed():
    """Same random draws at every run: the fits in `src/` are not seeded."""
    np.random.seed(0)


@pytest.fixture
def toy():
    """Six points in three clusters, as `(points, labels)`. See `helpers.py`."""
    return TOY_POINTS.copy(), TOY_LABELS.copy()


@pytest.fixture
def blobs():
    """90 points in 3 well separated classes of 30, as `(DataFrame, classes)`."""
    return make_blobs_data()
