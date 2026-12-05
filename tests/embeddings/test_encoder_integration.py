import numpy as np
import pytest

from src.embeddings.encoder import EmbeddingService


@pytest.fixture(scope="module")
def real_embedding_service() -> EmbeddingService:
    # Initialize and return the actual service
    return EmbeddingService(device="cpu")


def test_real_model_embeddings(
    real_embedding_service: EmbeddingService,
) -> None:
    texts = [
        "Hello, world!",
        "Machine learning is interesting.",
    ]

    # Verify embedding dimension
    assert real_embedding_service.embedding_dimension == 384
    # Generate embeddings
    embeddings = real_embedding_service.encode(texts)
    # Verify type, shape and dtype
    assert isinstance(embeddings, np.ndarray)
    assert embeddings.shape == (len(texts), 384)
    assert embeddings.dtype == np.float32
    # Verify all values are finite
    assert np.all(np.isfinite(embeddings))
    # Verify L2 normalization
    norms = np.linalg.norm(embeddings, axis=1)

    np.testing.assert_allclose(
        norms,
        np.ones(len(texts)),
        rtol=0,
        atol=1e-6,
    )


def test_semantic_similarity(
    real_embedding_service: EmbeddingService,
) -> None:
    texts = [
        "Employees receive 24 days of annual leave.",
        "Staff are entitled to paid vacation.",
        "Kubernetes manages containerized applications.",
    ]

    # Generate embeddings
    embeddings = real_embedding_service.encode(texts)

    # Calculate similarity between A and B
    similarity_ab = np.dot(embeddings[0], embeddings[1])

    # Calculate similarity between A and C
    similarity_ac = np.dot(embeddings[0], embeddings[2])
    # Verify relative semantic similarity
    assert similarity_ab > similarity_ac
    # Verify valid similarity ranges
    atol = 1e-6
    assert -1.0 - atol <= similarity_ab <= 1.0 + atol
    assert -1.0 - atol <= similarity_ac <= 1.0 + atol
