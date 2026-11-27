import numpy as np
import pytest
from dev.evaluate import (
    kmeans_baseline,
    make_synthetic,
    random_baseline,
    run_baselines,
    stack_vectors,
)
from dev.metrics import evaluate_clustering, purity


def test_perfect_clustering_scores_one():
    y = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    pred = np.array([5, 5, 7, 7, 9, 9], dtype=np.int64)  # same grouping, different ids
    m = evaluate_clustering(y, pred)
    assert m["nmi"] == pytest.approx(1.0)
    assert m["purity"] == pytest.approx(1.0)
    assert m["ari"] == pytest.approx(1.0)


def test_purity_can_be_gamed_by_singletons_but_ari_is_not():
    y = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    singletons = np.arange(6, dtype=np.int64)
    assert purity(y, singletons) == pytest.approx(1.0)
    assert evaluate_clustering(y, singletons)["ari"] == pytest.approx(0.0)


def test_purity_known_value():
    y = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    pred = np.array([0, 0, 1, 1, 1, 1], dtype=np.int64)  # cluster 0: 2/2 pure, cluster 1: 3/4
    assert purity(y, pred) == pytest.approx(5 / 6)


def test_mismatched_lengths_rejected():
    with pytest.raises(ValueError):
        evaluate_clustering(np.zeros(3, dtype=np.int64), np.zeros(4, dtype=np.int64))


def test_random_baseline_is_near_zero_and_deterministic():
    y = np.repeat(np.arange(20), 100).astype(np.int64)
    a = random_baseline(y.size, 20, seed=1)
    b = random_baseline(y.size, 20, seed=1)
    assert np.array_equal(a, b)
    m = evaluate_clustering(y, a)
    assert m["nmi"] < 0.05
    assert abs(m["ari"]) < 0.02


def test_kmeans_beats_random_on_separable_synthetic_data():
    items, labels = make_synthetic(n_classes=5, per_class=40, dim=32, noise=0.3, seed=2)
    res = run_baselines(items, labels, k=5, seed=0)
    assert res["kmeans"]["nmi"] > 0.9
    assert res["kmeans"]["nmi"] > res["random"]["nmi"] + 0.5


def test_baseline_vectors_are_unit_length():
    items, _ = make_synthetic(n_classes=3, per_class=10, dim=16, seed=3)
    v = stack_vectors(items)
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    assert kmeans_baseline(v, 3).shape == (30,)
