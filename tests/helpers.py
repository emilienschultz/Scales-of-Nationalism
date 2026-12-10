"""Data and table builders shared by the tests.

Two kinds of data:

- the toy points: six points in the plane, small enough for every validity
  index to be computed by hand (`test_validity_indices.py`);
- the blobs: three well separated groups with known classes, for the tests
  that fit a model and check that it finds them.

The tables read by the selection functions (`all_models`, `candidate_models`,
`gap_values`) are written by hand with `fit_row`, `candidates_table` and
`gap_table`, so that each test shows the numbers its expected result comes
from, without fitting anything.
"""

import numpy as np
import pandas as pd

INDICES = ("silhouette", "calinski_harabasz", "davies_bouldin", "dunn")


# --------------------------------------------------------------------------
# Toy points
# --------------------------------------------------------------------------
#
#   y
#  16 |  C
#     |
#  10 |  C
#     |
#   4 |              B     B
#     |
#   0 |  A     A
#     +---------------------- x
#        0     2     5     7
#
#   cluster   points              centre     mean distance to the centre
#   A         (0, 0)  (2, 0)      (1, 0)     1
#   B         (5, 4)  (7, 4)      (6, 4)     1
#   C         (0, 10) (0, 16)     (0, 13)    3
#
# A and B are neither on the same row nor on the same column, so the Manhattan
# and the Euclidean distances between them differ (9 against sqrt(41) for the
# centres): the expected values tell which distance an index uses between
# clusters. Within a cluster the two distances are equal here (each cluster is
# a pair on one row or one column): `test_validity_indices.py` has a second
# set of points for that.

TOY_POINTS = np.array(
    [[0, 0], [2, 0],      # A
     [5, 4], [7, 4],      # B
     [0, 10], [0, 16]],   # C
    dtype=float,
)
TOY_LABELS = np.array([0, 0, 1, 1, 2, 2])


# --------------------------------------------------------------------------
# Blobs
# --------------------------------------------------------------------------

def make_blobs_data(n_per_class=30, n_features=4, n_classes=3, spread=0.5, seed=0):
    """Gaussian groups, 10 apart on every feature: `(DataFrame, classes)`."""
    rng = np.random.default_rng(seed)
    points = np.vstack(
        [
            rng.normal(10 * c, spread, size=(n_per_class, n_features))
            for c in range(n_classes)
        ]
    )
    classes = np.repeat(np.arange(n_classes), n_per_class)
    columns = [f"V{i + 1}" for i in range(n_features)]
    return pd.DataFrame(points, columns=columns), classes


# --------------------------------------------------------------------------
# Hand-made result tables
# --------------------------------------------------------------------------

# One parameter set per algorithm, as stored in the `params` column.
KMEANS = {"dist": "euclidean", "link": "mean"}
KMEANS_MANHATTAN = {"dist": "manhattan", "link": "median"}
AHC = {"dist": "euclidean", "link": "ward"}
LCA = {"msrt": "categorical", "covar": "without"}
LCA_CONTINUOUS = {"msrt": "continuous", "covar": "without"}
HDBSCAN = {"dist": "euclidean", "min_clust": 5, "min_smpl": 5}
HDBSCAN_LARGE = {"dist": "euclidean", "min_clust": 10, "min_smpl": 5}


def balanced_labels(n_clust, n_samples=120):
    """Labels of `n_clust` clusters of equal size (0, 1, 2, 0, 1, 2, ...)."""
    return np.arange(n_samples) % n_clust


def fit_row(model, params, labels, **values):
    """One row of `all_models`: a fit, its labels and its index values.

    The number of clusters and their sizes are read from `labels`, noise (-1)
    left out, as `get_metrics` does; an HDBSCAN row also gets its share of
    noise (%). The four indices default to 0.5; `values` overrides any column
    (`silhouette=0.8`, `noise=40`...).
    """
    labels = np.asarray(labels)
    sizes = pd.Series(labels[labels != -1]).value_counts()
    row = {
        "model": model,
        "params": params,
        "n_clust": len(sizes),
        "pred_clust": labels,
        "min_clust_size": sizes.min(),
        "max_clust_size": sizes.max(),
        **{index: 0.5 for index in INDICES},
    }
    if model == "HDBSCAN":
        row["noise"] = 100 * np.mean(labels == -1)
    row.update(values)
    return row


def models_table(*rows):
    """`all_models` from rows made with `fit_row`."""
    return pd.DataFrame(list(rows))


def candidates_table(*selections):
    """`candidate_models` from `(fit row, indices that selected it)` pairs.

    `candidates_table((row, ["silhouette", "dunn"]))` flags the fit as the
    gap-selected one of its configuration for these two indices. As in the
    pipeline, the table has the sizes and the index values of the fit but
    not its labels, which stay in `all_models`.
    """
    rows = []
    for row, selected_by in selections:
        flags = {
            f"{index}_gap": 1 if index in selected_by else np.nan for index in INDICES
        }
        rows.append({**row, **flags})
    columns = [
        "model", "params", "n_clust", "min_clust_size", "max_clust_size",
        *INDICES, *[f"{index}_gap" for index in INDICES],
    ]
    return pd.DataFrame(rows, columns=columns)


def gap_table(model, params, s=0.1, first_k=2, **gaps):
    """`gap_values` rows of one configuration.

    `gap_table("kmeans", KMEANS, silhouette=[0.5, 2.0, 0.7])` gives the gap
    of the silhouette for k = 2, 3, 4. `s` is the spread of the null, one
    value for every k or one per k. The indices that are not given get a gap
    of -1 at every k: they never beat the null.
    """
    n_k = len(next(iter(gaps.values())))
    spread = [s] * n_k if np.isscalar(s) else list(s)
    table = {
        "model": model,
        "params": [params] * n_k,
        "n_clust": range(first_k, first_k + n_k),
    }
    for index in INDICES:
        table[f"{index}_gs"] = gaps.get(index, [-1.0] * n_k)
        table[f"{index}_s"] = spread
    return pd.DataFrame(table)
