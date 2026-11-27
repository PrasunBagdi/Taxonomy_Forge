"""Dev-only: embed 20 Newsgroups once and cache the vectors on disk.

The cache is keyed by ``embedding_model_id`` (decision D5): vectors from different models are never
mixed. Run with ``python -m dev.embed_dataset``.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from catengine import Item
from dev.data import LabeledTexts, load_20newsgroups

DEFAULT_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
CACHE_ROOT = Path(".cache/embeddings")


@dataclass(frozen=True)
class EmbeddedDataset:
    embedding_model_id: str
    ids: list[str]
    vectors: npt.NDArray[np.float32]  # raw model output, normalization happens in Item
    labels: npt.NDArray[np.int64]
    label_names: list[str]

    def to_items(self) -> list[Item]:
        """Build engine items. Item normalizes each vector on arrival (P28)."""
        return [
            Item(id=i, vector=v, content_ref=f"20ng://{i}")
            for i, v in zip(self.ids, self.vectors, strict=True)
        ]


def _cache_path(model_id: str, subset: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", model_id)
    return CACHE_ROOT / safe / f"20ng-{subset}.npz"


def _embed(texts: list[str], model_id: str, batch_size: int) -> npt.NDArray[np.float32]:
    # Imported here so the rest of the dev tooling works without the embedding extra installed.
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_id.removeprefix("sentence-transformers/"))
    out = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )
    return np.asarray(out, dtype=np.float32)


def load_or_build(
    model_id: str = DEFAULT_MODEL_ID,
    subset: str = "all",
    batch_size: int = 64,
    limit: int | None = None,
) -> EmbeddedDataset:
    """Return the embedded dataset, computing and caching it on the first call.

    ``limit`` is for quick smoke tests; limited runs use their own cache file.
    """
    path = _cache_path(model_id, subset)
    if limit is not None:
        path = path.with_name(f"{path.stem}-limit{limit}.npz")

    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            if str(z["embedding_model_id"]) != model_id:
                raise RuntimeError(f"cache {path} was built with a different model id")
            return EmbeddedDataset(
                embedding_model_id=model_id,
                ids=[str(x) for x in z["ids"]],
                vectors=z["vectors"].astype(np.float32),
                labels=z["labels"].astype(np.int64),
                label_names=[str(x) for x in z["label_names"]],
            )

    data: LabeledTexts = load_20newsgroups(subset)
    texts, ids, labels = data.texts, data.ids, data.labels
    if limit is not None:
        # Stride sample so all 20 classes appear, instead of taking the first N (which are sorted
        # by arrival order, not label, but a stride is safer and deterministic).
        step = max(1, len(texts) // limit)
        idx = list(range(0, len(texts), step))[:limit]
        texts, ids, labels = [texts[i] for i in idx], [ids[i] for i in idx], labels[idx]

    vectors = _embed(texts, model_id, batch_size)

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        embedding_model_id=np.asarray(model_id),
        ids=np.asarray(ids),
        vectors=vectors,
        labels=labels,
        label_names=np.asarray(data.label_names),
    )
    return EmbeddedDataset(model_id, ids, vectors, labels, data.label_names)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--subset", default="all", choices=["train", "test", "all"])
    parser.add_argument("--limit", type=int, default=None, help="embed only N docs (smoke test)")
    args = parser.parse_args()

    ds = load_or_build(args.model_id, args.subset, limit=args.limit)
    items = ds.to_items()
    print(f"model:   {ds.embedding_model_id}")
    print(f"items:   {len(items)}")
    print(f"dim:     {items[0].dim}")
    print(f"classes: {len(ds.label_names)}")


if __name__ == "__main__":
    main()
