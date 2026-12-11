from numpy.typing import NDArray
import numpy as np
import pytest


from src.retrieval.brute_force import brute_force_search_optimized, cosine_search
from src.retrieval.normalization import normalize_embeddings


@pytest.fixture
def document_embeddings() -> NDArray[np.float32]:
    return np.array(
        [
            [1.0, 0.0],
            [0.6, 0.8],
            [0.8, 0.6],
            [0.0, 1.0],
        ],
        dtype=np.float32
    )

@pytest.fixture
def query_embedding() -> NDArray[np.float32]:
    return np.array(
        [1.0, 0.0],
        dtype=np.float32
    )

def test_correct_ranking_and_scores(document_embeddings: NDArray[np.float32], query_embedding: NDArray[np.float32]) -> None:

    top_k_indices, top_k_scores = brute_force_search_optimized(
        document_embeddings,
        query_embedding,
        top_k=3,
    )

    np.testing.assert_array_equal(top_k_indices, np.array([0, 2, 1]))
    np.testing.assert_allclose(top_k_scores, np.array([1.0, 0.8, 0.6]))


def test_top_k_one(document_embeddings: NDArray[np.float32], query_embedding: NDArray[np.float32]) -> None:

    top_k_indices, top_k_scores = brute_force_search_optimized(
        document_embeddings,
        query_embedding,
        top_k=1,
    )


    np.testing.assert_array_equal(top_k_indices, np.array([0]))
    np.testing.assert_allclose(top_k_scores, np.array([1.0]))

@pytest.mark.parametrize("top_k", [0, -1])
def test_invalid_top_k(top_k: int, document_embeddings: NDArray[np.float32], query_embedding: NDArray[np.float32]) -> None:
    with pytest.raises(ValueError, match="top_k must be a positive integer"):
        brute_force_search_optimized(
            document_embeddings,
            query_embedding,
            top_k=top_k,
        )

def test_mismatched_embedding_dimensions(
    document_embeddings: NDArray[np.float32],
) -> None:
    query_embedding = np.array(
        [1.0, 0.0, 0.0],
        dtype=np.float32
    )
    with pytest.raises(ValueError, match="document_embeddings columns and query_embedding rows must have the same dimensionality"):
        brute_force_search_optimized(
            document_embeddings,
            query_embedding,
            top_k=3,
        )


def test_invalid_document_dimensionality(query_embedding: NDArray[np.float32]) -> None:
    document_embeddings = np.array(
        [1.0, 0.0],
        dtype=np.float32
    )
    with pytest.raises(ValueError, match="document_embeddings must be a 2D array"):
        brute_force_search_optimized(
            document_embeddings,
            query_embedding,
            top_k=3,
        )


def test_invalid_query_dimensionality(document_embeddings: NDArray[np.float32]) -> None:
    query_embedding = np.array(
        [[1.0, 0.0]],
        dtype=np.float32
    )

    with pytest.raises(ValueError, match="query_embedding must be a 1D array"):
        brute_force_search_optimized(
            document_embeddings,
            query_embedding,
            top_k=3,
        )


def test_oversized_top_k(
    document_embeddings: NDArray[np.float32],
    query_embedding: NDArray[np.float32],
) -> None:
    top_k_indices, top_k_scores = brute_force_search_optimized(
        document_embeddings,
        query_embedding,
        top_k=5,
    )

    np.testing.assert_array_equal(top_k_indices, np.array([0, 2, 1, 3]))
    np.testing.assert_allclose(top_k_scores, np.array([1.0, 0.8, 0.6, 0.0]))


def test_empty_document_collection(query_embedding: NDArray[np.float32]) -> None:
    document_embeddings = np.empty(
        (0, 2),
        dtype=np.float32
    )
    
    top_k_indices, top_k_scores = brute_force_search_optimized(
            document_embeddings,
            query_embedding,
            top_k=3,
        )

    assert top_k_indices.shape == (0,)
    assert top_k_scores.shape == (0,)

    assert top_k_indices.dtype == np.intp
    assert top_k_scores.dtype == np.float32


def test_cosine_search_returns_correct_ranking():
    document_embeddings = np.array(
        [
            [1.0, 0.0],
            [3.0, 4.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )

    query_embedding = np.array(
        [2.0, 0.0],
        dtype=np.float32,
    )

    top_k = 2

    normalized_embeddings = normalize_embeddings(document_embeddings)

    indices, scores = cosine_search(normalized_embeddings, query_embedding, top_k)

    expected_indices = np.array([0, 1], dtype=np.intp)
    expected_scores = np.array([1.0, 0.6], dtype=np.float32)

    np.testing.assert_array_equal(indices, expected_indices)
    np.testing.assert_allclose(scores, expected_scores)