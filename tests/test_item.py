import numpy as np
import pytest

from catengine import Item, ItemContractError, normalize_vector


def test_vector_is_normalized_float32():
    item = Item(id="a", vector=[3.0, 4.0])
    assert item.vector.dtype == np.float32
    assert np.isclose(np.linalg.norm(item.vector), 1.0, atol=1e-6)
    assert np.allclose(item.vector, [0.6, 0.8], atol=1e-6)


def test_cosine_is_dot_product_after_normalization():
    a = Item(id="a", vector=[1.0, 2.0, 3.0])
    b = Item(id="b", vector=[2.0, 4.0, 6.0])  # same direction, different length
    assert np.isclose(float(a.vector @ b.vector), 1.0, atol=1e-6)


def test_input_is_copied_not_aliased():
    raw = np.array([1.0, 0.0], dtype=np.float32)
    item = Item(id="a", vector=raw)
    raw[0] = 99.0
    assert np.allclose(item.vector, [1.0, 0.0])


def test_stored_vector_is_read_only():
    item = Item(id="a", vector=[1.0, 1.0])
    with pytest.raises(ValueError):
        item.vector[0] = 5.0


def test_item_is_frozen():
    item = Item(id="a", vector=[1.0, 0.0])
    with pytest.raises(AttributeError):
        item.id = "b"  # type: ignore[misc]


def test_zero_vector_rejected():
    with pytest.raises(ItemContractError):
        Item(id="a", vector=[0.0, 0.0, 0.0])


def test_tiny_vector_rejected():
    with pytest.raises(ItemContractError):
        normalize_vector([1e-20, 0.0])


@pytest.mark.parametrize("bad", [[float("nan"), 1.0], [float("inf"), 1.0]])
def test_non_finite_rejected(bad):
    with pytest.raises(ItemContractError):
        normalize_vector(bad)


def test_wrong_shape_rejected():
    with pytest.raises(ItemContractError):
        normalize_vector([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ItemContractError):
        normalize_vector([])


def test_non_numeric_rejected():
    with pytest.raises(ItemContractError):
        normalize_vector(["a", "b"])  # type: ignore[list-item]


def test_wrong_dimension_rejected():
    with pytest.raises(ItemContractError):
        normalize_vector([1.0, 2.0, 3.0], expected_dim=4)
    item = Item(id="a", vector=[1.0, 2.0, 3.0])
    item.check_dim(3)
    with pytest.raises(ItemContractError):
        item.check_dim(4)


def test_empty_id_rejected():
    with pytest.raises(ItemContractError):
        Item(id="", vector=[1.0, 0.0])


def test_optional_fields_default():
    item = Item(id="a", vector=[1.0, 0.0])
    assert item.descriptor is None
    assert item.content_ref is None
    assert dict(item.metadata) == {}


def test_full_item():
    item = Item(
        id="doc-1",
        vector=[0.1, 0.2, 0.3],
        descriptor="a title",
        metadata={"uploader": "u1"},
        content_ref="vertical://docs/1",
    )
    assert item.descriptor == "a title"
    assert item.metadata["uploader"] == "u1"
    assert item.content_ref == "vertical://docs/1"
    assert item.dim == 3
