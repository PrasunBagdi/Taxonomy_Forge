"""Dev-only: load the 20 Newsgroups dataset with metadata stripped.

Headers, footers and quotes are removed so a model cannot score well by reading email metadata.
Documents that become empty after stripping are dropped, because an empty string has no
meaningful embedding.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from sklearn.datasets import fetch_20newsgroups


@dataclass(frozen=True)
class LabeledTexts:
    ids: list[str]
    texts: list[str]
    labels: npt.NDArray[np.int64]
    label_names: list[str]


def load_20newsgroups(subset: str = "all", min_chars: int = 20) -> LabeledTexts:
    """Load 20 Newsgroups. Ids look like ``20ng-<subset>-<original index>``."""
    bunch = fetch_20newsgroups(
        subset=subset,
        remove=("headers", "footers", "quotes"),
        shuffle=False,
    )
    keep = [i for i, t in enumerate(bunch.data) if len(t.strip()) >= min_chars]
    return LabeledTexts(
        ids=[f"20ng-{subset}-{i}" for i in keep],
        texts=[bunch.data[i].strip() for i in keep],
        labels=np.asarray(bunch.target, dtype=np.int64)[keep],
        label_names=list(bunch.target_names),
    )
