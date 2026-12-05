from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.embeddings.encoder import EmbeddingService


@pytest.fixture
def mock_transformer() -> Iterator[MagicMock]:
    with patch("src.embeddings.encoder.SentenceTransformer") as mock_transformer:
        mock_transformer.return_value.get_embedding_dimension.return_value = 384
        yield mock_transformer


@pytest.mark.parametrize(
    "mps_available, expected_device",
    [
        (True, "mps"),
        (False, "cpu"),
    ],
)
def test_automatic_device_selection(
    mps_available: bool, expected_device: str, mock_transformer: MagicMock
) -> None:
    with patch("torch.backends.mps.is_available", return_value=mps_available):
        service = EmbeddingService()
        assert service.device == expected_device
        mock_transformer.assert_called_once_with(
            "sentence-transformers/all-MiniLM-L6-v2", device=expected_device
        )


def test_explicit_device_and_model(mock_transformer: MagicMock) -> None:
    with patch("torch.backends.mps.is_available", return_value=True) as mock_mps:
        service = EmbeddingService(device="cpu", model_name="custom-embedding-model")
        assert service.device == "cpu"
        mock_transformer.assert_called_once_with("custom-embedding-model", device="cpu")
        mock_mps.assert_not_called()


@pytest.mark.parametrize("dimension", [384, 768, 1024])
def test_embedding_dimension(
    dimension: int,
    mock_transformer: MagicMock,
) -> None:
    # Override the mocked embedding dimension
    mock_transformer.return_value.get_embedding_dimension.return_value = dimension

    # Initialize the service with device="cpu"
    service = EmbeddingService(device="cpu", model_name="custom-embedding-model")
    # Verify the embedding dimension
    assert service.embedding_dimension == dimension

    # Verify the model method invocation
    mock_transformer.return_value.get_embedding_dimension.assert_called_once()


def test_unknown_embedding_dimension(
    mock_transformer: MagicMock,
) -> None:
    mock_transformer.return_value.get_embedding_dimension.return_value = None
    service = EmbeddingService(device="cpu", model_name="custom-embedding-model")
    with pytest.raises(ValueError, match="Unable to determine embedding dimension"):
        _ = service.embedding_dimension
    mock_transformer.return_value.get_embedding_dimension.assert_called_once()


def test_encode(mock_transformer: MagicMock) -> None:
    texts = ["Hello", "World"]
    batch_size = 8

    expected_embeddings = np.array(
        [
            [0.6, 0.8, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    # Configure the mock
    mock_transformer.return_value.get_embedding_dimension.return_value = (
        expected_embeddings.shape[1]
    )
    mock_transformer.return_value.encode.return_value = expected_embeddings
    # Initialize the service
    service = EmbeddingService(device="cpu", model_name="custom-embedding-model")
    # Generate embeddings
    embeddings = service.encode(texts, batch_size=batch_size)
    # Verify output type, shape, dtype and values
    assert isinstance(embeddings, np.ndarray)
    assert embeddings.shape == (len(texts), expected_embeddings.shape[1])
    assert embeddings.dtype == np.float32
    # Verify the underlying model's encode invocation
    np.testing.assert_allclose(embeddings, expected_embeddings, atol=1e-7, rtol=1e-6)
    mock_transformer.return_value.encode.assert_called_once_with(
        texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True
    )


@pytest.mark.parametrize("dimension", [384, 768])
def test_empty_input(
    dimension: int,
    mock_transformer: MagicMock,
) -> None:
    # Configure mock dimension
    mock_transformer.return_value.get_embedding_dimension.return_value = dimension
    # Initialize service
    service = EmbeddingService(device="cpu")
    # Encode empty input
    embeddings = service.encode([])
    # Verify type, shape and dtype
    assert isinstance(embeddings, np.ndarray)
    assert embeddings.shape == (0, dimension)
    assert embeddings.dtype == np.float32
    # Verify model.encode was never called
    mock_transformer.return_value.encode.assert_not_called()


@pytest.mark.parametrize("batch_size", [0, -1])
@pytest.mark.parametrize("texts", [["Hello", "World"], []])
def test_invalid_batch_size(
    batch_size: int,
    texts: list[str],
    mock_transformer: MagicMock,
) -> None:
    # Initialize the service
    service = EmbeddingService(device="cpu")
    # Verify the exception and its message
    with pytest.raises(ValueError, match="Batch size must be greater than 0"):
        service.encode(texts, batch_size=batch_size)
    # Verify model.encode was never called
    mock_transformer.return_value.encode.assert_not_called()
    # Verify get_embedding_dimension was never called
    mock_transformer.return_value.get_embedding_dimension.assert_not_called()
