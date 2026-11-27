"""Dev-only: run the Phase 0 baselines and print the metrics (decision P3).

Baselines:
    random   uniformly random cluster ids, k clusters (the floor)
    kmeans   k-means with k clusters on the unit-normalized vectors (the trivial baseline)

Usage:
    python -m dev.evaluate                 # real 20 Newsgroups (needs network on first run)
    python -m dev.evaluate --synthetic     # offline smoke test on generated blobs
"""

from __future__ import annotations

import argparse

import numpy as np
import numpy.typing as npt
from sklearn.cluster import KMeans

from catengine import Item
from dev.metrics import IntArray, evaluate_clustering

Vectors = npt.NDArray[np.float32]


def stack_vectors(items: list[Item]) -> Vectors:
    """Stack the engine's (already normalized) item vectors into one matrix."""
    return np.vstack([it.vector for it in items]).astype(np.float32)


def random_baseline(n_items: int, k: int, seed: int = 0) -> IntArray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, k, size=n_items).astype(np.int64)


def kmeans_baseline(vectors: Vectors, k: int, seed: int = 0) -> IntArray:
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    return np.asarray(km.fit_predict(vectors), dtype=np.int64)


def make_synthetic(
    n_classes: int = 20, per_class: int = 100, dim: int = 384, noise: float = 0.5, seed: int = 0
) -> tuple[list[Item], IntArray]:
    """Gaussian blobs as items. Only for checking the pipeline works offline."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_classes, dim))
    labels = np.repeat(np.arange(n_classes), per_class).astype(np.int64)
    raw = centers[labels] + noise * rng.normal(size=(labels.size, dim))
    items = [Item(id=f"syn-{i}", vector=v) for i, v in enumerate(raw)]
    return items, labels


def run_baselines(
    items: list[Item], labels: IntArray, k: int, seed: int = 0
) -> dict[str, dict[str, float]]:
    vectors = stack_vectors(items)
    return {
        "random": evaluate_clustering(labels, random_baseline(len(items), k, seed)),
        "kmeans": evaluate_clustering(labels, kmeans_baseline(vectors, k, seed)),
    }


def format_table(results: dict[str, dict[str, float]]) -> str:
    lines = [f"{'baseline':<10}{'NMI':>8}{'purity':>8}{'ARI':>8}{'clusters':>10}"]
    for name, m in results.items():
        lines.append(
            f"{name:<10}{m['nmi']:>8.3f}{m['purity']:>8.3f}{m['ari']:>8.3f}{int(m['n_clusters']):>10}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", help="use generated blobs, no network")
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None, help="real data: embed only N docs")
    args = parser.parse_args()

    if args.synthetic:
        items, labels = make_synthetic(seed=args.seed)
        source = "synthetic blobs (NOT 20 Newsgroups)"
    else:
        from dev.embed_dataset import load_or_build

        ds = load_or_build(limit=args.limit)
        items, labels = ds.to_items(), ds.labels
        source = f"20 Newsgroups, model {ds.embedding_model_id}"

    print(f"data: {source}, {len(items)} items, dim {items[0].dim}, k={args.k}")
    print(format_table(run_baselines(items, labels, args.k, args.seed)))


if __name__ == "__main__":
    main()
