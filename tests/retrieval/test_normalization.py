import numpy as np
import pytest
from numpy.typing import NDArray
from src.retrieval.normalization import normalize_embeddings

def test_normalize_embeddings_returns_unit_vectors():
    embeddings = np.array(
        [
            [3.0, 4.0],
            [1.0, 0.0],
            [-3.0, 4.0],
        ],
        dtype=np.float32,
    )
    expected = np.array(
        [
            [0.6, 0.8],
            [1.0, 0.0],
            [-0.6, 0.8],
        ],
        dtype=np.float32,
    )
    original_embeddings = embeddings.copy()
    normalized_embeddings = normalize_embeddings(embeddings)
    np.testing.assert_allclose(normalized_embeddings, expected)
    np.testing.assert_allclose(
        np.linalg.norm(normalized_embeddings, axis=1),
        np.ones(embeddings.shape[0], dtype=np.float32),
    )
    assert normalized_embeddings.shape == embeddings.shape
    assert normalized_embeddings.dtype == np.float32
    assert np.all(original_embeddings == embeddings)


def test_normalize_embeddings_handles_zero_and_small_vectors():
    embeddings = np.array(
        [
            [0.0, 0.0],
            [1e-9, 0.0],
            [3.0, 4.0],
        ],
        dtype=np.float32,
    )

    expected = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.6, 0.8],
        ],
        dtype=np.float32,
    )

    with np.errstate(divide="raise", invalid="raise"):
        normalized_embeddings = normalize_embeddings(embeddings)

    np.testing.assert_allclose(normalized_embeddings, expected)
    assert np.isfinite(normalized_embeddings).all()

@pytest.mark.parametrize(
    "embeddings",
    [
        np.array([3.0, 4.0], dtype=np.float32),
        np.array([[[3.0, 4.0]]], dtype=np.float32),
    ],
)
def test_normalize_embeddings_rejects_invalid_dimensions(
    embeddings: NDArray[np.float32],
):
    with pytest.raises(ValueError, match="Embeddings must be a 2D array"):
        normalize_embeddings(embeddings)