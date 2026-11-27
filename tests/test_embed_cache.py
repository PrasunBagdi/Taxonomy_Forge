"""Offline test of the embedding cache logic, with the dataset and the model faked out."""

import dev.embed_dataset as ed
import numpy as np
from dev.data import LabeledTexts


def _fake_data() -> LabeledTexts:
    return LabeledTexts(
        ids=[f"d{i}" for i in range(6)],
        texts=[f"text {i}" for i in range(6)],
        labels=np.array([0, 0, 1, 1, 2, 2], dtype=np.int64),
        label_names=["a", "b", "c"],
    )


def test_cache_roundtrip_per_model_and_items(tmp_path, monkeypatch):
    calls = {"embed": 0}

    def fake_embed(texts, model_id, batch_size):
        calls["embed"] += 1
        rng = np.random.default_rng(0)
        return rng.normal(size=(len(texts), 8)).astype(np.float32)

    monkeypatch.setattr(ed, "CACHE_ROOT", tmp_path)
    monkeypatch.setattr(ed, "load_20newsgroups", lambda subset: _fake_data())
    monkeypatch.setattr(ed, "_embed", fake_embed)

    first = ed.load_or_build(model_id="test/model-a")
    second = ed.load_or_build(model_id="test/model-a")
    assert calls["embed"] == 1  # the second call was served from the cache
    assert np.array_equal(first.vectors, second.vectors)
    assert second.ids == first.ids
    assert second.embedding_model_id == "test/model-a"

    items = second.to_items()
    assert len(items) == 6
    assert items[0].dim == 8
    assert np.isclose(np.linalg.norm(items[0].vector), 1.0, atol=1e-6)

    # A different model id gets its own cache entry: vectors from two models are never mixed (D5).
    ed.load_or_build(model_id="test/model-b")
    assert calls["embed"] == 2

    # A limited smoke-test run has its own cache file too.
    limited = ed.load_or_build(model_id="test/model-a", limit=3)
    assert len(limited.ids) == 3
