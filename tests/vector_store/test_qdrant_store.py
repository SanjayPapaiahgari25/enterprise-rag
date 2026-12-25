import pytest
from qdrant_client import QdrantClient, models
import numpy as np
from src.vector_store.qdrant_store import QdrantVectorStore
from src.vector_store.identifiers import generate_point_id
from src.schemas import Chunk


@pytest.fixture
def client():
    client = QdrantClient(":memory:")
    yield client
    client.close()


@pytest.fixture
def base_chunk() -> Chunk:
    return Chunk(
        document_id="document1",
        chunk_id="chunk1",
        source="source1",
        page_number=1,
        chunk_index=0,
        text="Hello world",
        start_char=0,
        end_char=11,
    )


def test_creates_collection_when_missing(client: QdrantClient) -> None:
    assert not client.collection_exists("test_collection")
    QdrantVectorStore(client, "test_collection", 4)
    collection_info = client.get_collection("test_collection")
    vector_config = collection_info.config.params.vectors
    assert client.collection_exists("test_collection")
    assert isinstance(vector_config, models.VectorParams)
    assert vector_config.size == 4
    assert vector_config.distance == models.Distance.COSINE


def test_preserves_compatible_collection(client: QdrantClient) -> None:
    QdrantVectorStore(client, "test_collection", 4)
    client.upsert(
        collection_name="test_collection",
        points=[
            models.PointStruct(
                id=1, vector=[1.0, 0.0, 0.0, 0.0], payload={"text": "Hello world"}
            ),
        ],
    )
    QdrantVectorStore(client, "test_collection", 4)
    result = client.retrieve(
        collection_name="test_collection",
        ids=[1],
        with_vectors=True,
        with_payload=True,
    )

    assert len(result) == 1
    assert result[0].id == 1
    np.testing.assert_allclose(result[0].vector, [1.0, 0.0, 0.0, 0.0])
    assert result[0].payload == {"text": "Hello world"}


@pytest.mark.parametrize("dimension", [0, -1])
def test_rejects_invalid_embedding_dimension(
    client: QdrantClient,
    dimension: int,
) -> None:
    with pytest.raises(ValueError, match="Embedding dimension must be greater than 0"):
        QdrantVectorStore(client, "test_collection", dimension)
    assert client.get_collections().collections == []


@pytest.mark.parametrize("name", ["", "   "])
def test_rejects_invalid_collection_name(
    client: QdrantClient,
    name: str,
) -> None:
    with pytest.raises(ValueError, match="Collection name must be a non-empty string"):
        QdrantVectorStore(client, name, 4)
    assert client.get_collections().collections == []


def test_rejects_embedding_dimension_mismatch(
    client: QdrantClient,
) -> None:
    QdrantVectorStore(client, "test_collection", 4)
    with pytest.raises(
        ValueError, match="Embedding dimension mismatch. Expected 8, got 4"
    ):
        QdrantVectorStore(client, "test_collection", 8)
    assert client.get_collection("test_collection").config.params.vectors.size == 4


def test_rejects_distance_metric_mismatch(
    client: QdrantClient,
) -> None:
    client.create_collection(
        collection_name="test_collection",
        vectors_config=models.VectorParams(size=4, distance=models.Distance.DOT),
    )
    with pytest.raises(ValueError, match="Distance mismatch. Expected COSINE, got DOT"):
        QdrantVectorStore(client, "test_collection", 4)
    assert (
        client.get_collection("test_collection").config.params.vectors.distance
        == models.Distance.DOT
    )


def test_rejects_named_vector_configuration(
    client: QdrantClient,
) -> None:
    client.create_collection(
        collection_name="test_collection",
        vectors_config={
            "text": models.VectorParams(
                size=4,
                distance=models.Distance.COSINE,
            )
        },
    )
    with pytest.raises(
        ValueError, match="Expected a single unnamed dense vector configuration"
    ):
        QdrantVectorStore(client, "test_collection", 4)

    vector_config = client.get_collection("test_collection").config.params.vectors
    assert isinstance(vector_config, dict)
    assert "text" in vector_config
    assert vector_config["text"].size == 4
    assert vector_config["text"].distance == models.Distance.COSINE


def test_build_point_returns_correct_point(
    base_chunk: Chunk,
    client: QdrantClient,
) -> None:
    store = QdrantVectorStore(client, "test_collection", 4)
    embedding = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    point = store._build_point(
        chunk=base_chunk,
        embedding=embedding,
        tenant_id="tenant1",
        document_key="hr/handbook.pdf",
        document_version="v1",
    )

    payload = base_chunk.model_dump()
    payload["tenant_id"] = "tenant1"
    payload["document_key"] = "hr/handbook.pdf"
    payload["document_version"] = "v1"
    assert isinstance(point, models.PointStruct)
    assert point.id == generate_point_id(
        tenant_id="tenant1",
        document_key="hr/handbook.pdf",
        document_version="v1",
        page_number=1,
        chunk_index=0,
    )
    np.testing.assert_allclose(point.vector, embedding)
    assert point.payload == payload
    assert client.count(collection_name="test_collection", exact=True).count == 0


def test_build_point_rejects_invalid_dimensions(
    base_chunk: Chunk,
    client: QdrantClient,
) -> None:
    store = QdrantVectorStore(client, "test_collection", 4)
    embedding = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="Embedding must be a 1D array"):
        store._build_point(
            chunk=base_chunk,
            embedding=embedding,
            tenant_id="tenant1",
            document_key="document1",
            document_version="v1",
        )


def test_build_point_rejects_embedding_length_mismatch(
    base_chunk: Chunk,
    client: QdrantClient,
) -> None:
    store = QdrantVectorStore(client, "test_collection", 4)
    embedding = np.array([1.0, 0.0, 2.0], dtype=np.float32)
    with pytest.raises(
        ValueError, match="Embedding dimension mismatch. Expected 4, got 3"
    ):
        store._build_point(
            chunk=base_chunk,
            embedding=embedding,
            tenant_id="tenant1",
            document_key="document1",
            document_version="v1",
        )
