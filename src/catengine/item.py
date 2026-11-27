"""The item contract (decision D2) with the vector rules from P28.

An item is what a vertical hands to the engine:

    id           unique item id, assigned by the vertical
    vector       fixed-dimension embedding, produced by the vertical
    descriptor   optional short human-readable text, used only for naming (D4)
    metadata     free-form and opaque to the engine, stored with the item (D13)
    content_ref  soft link to the real content, owned by the vertical

Vector rules (P28):
    * stored as float32
    * normalized to unit length on arrival, so cosine similarity is a plain dot product
    * zero vectors, non-finite values and wrong shapes are rejected
    * the expected dimension is fixed per engine instance, so it is checked with ``check_dim``
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

# Vectors with a norm below this are treated as zero vectors and rejected.
_MIN_NORM = 1e-12

Vector = npt.NDArray[np.float32]


class ItemContractError(ValueError):
    """Raised when an item does not satisfy the item contract."""


def normalize_vector(
    vector: Sequence[float] | npt.NDArray[Any],
    expected_dim: int | None = None,
) -> Vector:
    """Validate a raw vector and return a new unit-length float32 copy.

    Raises ItemContractError for wrong shape, wrong dimension, NaN/inf, or a zero vector.
    """
    try:
        arr = np.asarray(vector, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ItemContractError(f"vector is not numeric: {exc}") from exc

    if arr.ndim != 1:
        raise ItemContractError(f"vector must be 1-D, got shape {arr.shape}")
    if arr.size == 0:
        raise ItemContractError("vector is empty")
    if expected_dim is not None and arr.size != expected_dim:
        raise ItemContractError(f"vector has dimension {arr.size}, expected {expected_dim}")
    if not np.all(np.isfinite(arr)):
        raise ItemContractError("vector contains NaN or infinity")

    # Compute the norm in float64 for accuracy, then store as float32.
    norm = float(np.linalg.norm(arr))
    if norm < _MIN_NORM:
        raise ItemContractError("vector has (near-)zero length and cannot be normalized")

    unit = (arr / norm).astype(np.float32)
    unit.setflags(write=False)
    return unit


@dataclass(frozen=True, slots=True)
class Item:
    """One unit of content as the engine sees it. Immutable once created."""

    id: str
    vector: Vector
    descriptor: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    content_ref: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ItemContractError("item id must be a non-empty string")
        if self.descriptor is not None and not isinstance(self.descriptor, str):
            raise ItemContractError("descriptor must be a string or None")
        if not isinstance(self.metadata, Mapping):
            raise ItemContractError("metadata must be a mapping")
        if self.content_ref is not None and not isinstance(self.content_ref, str):
            raise ItemContractError("content_ref must be a string or None")
        # frozen dataclass: use object.__setattr__ to store the normalized copy.
        object.__setattr__(self, "vector", normalize_vector(self.vector))

    @property
    def dim(self) -> int:
        return int(self.vector.shape[0])

    def check_dim(self, expected_dim: int) -> None:
        """Raise ItemContractError if this item does not match the engine's fixed dimension."""
        if self.dim != expected_dim:
            raise ItemContractError(
                f"item {self.id!r} has dimension {self.dim}, engine expects {expected_dim}"
            )
