# catengine

A content-agnostic engine that takes a stream of items (vectors) and organizes them into a
dynamically formed tree of categories. Verticals sit on top and own the business logic; the engine
never sees raw content.

Status: **Phase 0 (Foundations)**. No engine code yet, only the item contract, a dev data loader
and embedder, and an evaluation script with baselines.

## Layout

```
src/catengine/     the engine package (item contract now; tree, routing, etc. in later phases)
dev/               dev-only tooling: dataset loader, embedder, evaluation script
tests/             pytest tests
.cache/            cached embeddings (git-ignored)
```

The engine package must not import anything from `dev/`, and must not depend on an embedding
library (decision D3).

## Setup

```bash
uv sync --extra dev-embed        # installs numpy, scikit-learn, sentence-transformers, and dev tools
```

## Usage

```bash
uv run pytest                                  # unit tests
uv run ruff check . && uv run ruff format .    # lint and format
uv run mypy                                    # type check

uv run python -m dev.embed_dataset             # load 20 Newsgroups, embed, cache to .cache/
uv run python -m dev.evaluate                  # run random and k-means baselines
```

## Phase 0 decisions

- P1: Python 3.12+, uv, pytest, ruff, mypy.
- P2: all-MiniLM-L6-v2 (dev only), embeddings cached with their `embedding_model_id`.
- P3: NMI (primary), purity and ARI (secondary); random and k-means (k=20) baselines.
- P28: float32 vectors, normalized on arrival, zero and wrong-dimension vectors rejected.
