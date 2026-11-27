"""Dev-only: clustering quality metrics (decision P3).

Primary:    NMI  (normalized mutual information, 0 to 1)
Secondary:  purity, ARI (adjusted Rand index; about 0 for random, 1 for perfect)

Planned for Phase 4 and later, once a tree exists (not implemented yet):
    * tree shape stats: depth, branching factor, leaf size distribution, No Match fraction
    * hierarchical scoring (top-level super-topics vs leaf level), Phase 6
    * a rule for scoring items filed in several leaves (multi-match), Phase 3
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix

IntArray = npt.NDArray[np.int64]


def _check(labels_true: IntArray, labels_pred: IntArray) -> None:
    if labels_true.shape != labels_pred.shape or labels_true.ndim != 1:
        raise ValueError("labels_true and labels_pred must be 1-D arrays of the same length")
    if labels_true.size == 0:
        raise ValueError("no labels to score")


def purity(labels_true: IntArray, labels_pred: IntArray) -> float:
    """Share of items that carry the majority true label of their cluster.

    Easy to read, but it can be gamed: one cluster per item gives purity 1.0.
    """
    _check(labels_true, labels_pred)
    cm = contingency_matrix(labels_true, labels_pred)  # rows: true labels, cols: clusters
    return float(cm.max(axis=0).sum() / cm.sum())


def evaluate_clustering(labels_true: IntArray, labels_pred: IntArray) -> dict[str, float]:
    """Return NMI (primary), purity and ARI (secondary), plus the number of clusters."""
    _check(labels_true, labels_pred)
    return {
        "nmi": float(normalized_mutual_info_score(labels_true, labels_pred)),
        "purity": purity(labels_true, labels_pred),
        "ari": float(adjusted_rand_score(labels_true, labels_pred)),
        "n_clusters": float(len(np.unique(labels_pred))),
    }
