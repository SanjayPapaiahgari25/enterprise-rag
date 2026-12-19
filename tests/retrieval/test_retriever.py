import numpy as np
import pytest
from numpy.typing import NDArray
from src.schemas import Chunk
from src.retrieval.retriever import InMemoryRetriever, RetrievalResult

def test_search_returns_ranked_chunks_with_scores():
    chunks = [
        Chunk(chunk_id="1", document_id="1", source="source1", page_number=1, chunk_index=0, text="text1", start_char=0, end_char=5),
        Chunk(chunk_id="2", document_id="1", source="source1", page_number=1, chunk_index=1, text="text2", start_char=5, end_char=10),
        Chunk(chunk_id="3", document_id="1", source="source1", page_number=1, chunk_index=2, text="text3", start_char=10, end_char=15),
    ]
    chunk_embeddings = np.array([
        [0.0, 1.0],
        [3.0, 4.0],
        [1.0, 0.0],
    ],
    dtype=np.float32,
    )
    query_embedding = np.array([2.0, 0.0], dtype=np.float32)
    top_k = 2
    retriever = InMemoryRetriever(chunks, chunk_embeddings)
    results = retriever.search(query_embedding, top_k)

    assert len(results) == top_k
    assert all(isinstance(result, RetrievalResult) for result in results)
    assert results[0].chunk is chunks[2]
    assert results[1].chunk is chunks[1]
    np.testing.assert_allclose(results[0].score, 1.0)
    np.testing.assert_allclose(results[1].score, 0.6)
    assert all(isinstance(result.score, float) for result in results)


def test_retriever_rejects_mismatched_chunk_count():
    chunks = [
        Chunk(chunk_id="1", document_id="1", source="source1", page_number=1, chunk_index=0, text="text1", start_char=0, end_char=5),
        Chunk(chunk_id="2", document_id="1", source="source1", page_number=1, chunk_index=1, text="text2", start_char=5, end_char=10),
    ]
    chunk_embeddings = np.array([
        [0.0, 1.0],
        [3.0, 4.0],
        [1.0, 0.0]
    ],
    dtype=np.float32,
    )
    with pytest.raises(ValueError, match="Number of chunks must match number of embeddings"):
        InMemoryRetriever(chunks, chunk_embeddings)


@pytest.mark.parametrize(
    "chunk_embeddings",
    [
        np.array([3.0, 4.0], dtype=np.float32),
        np.array([[[3.0, 4.0]]], dtype=np.float32),
    ],
)
def test_retriever_rejects_invalid_embedding_dimensions(chunk_embeddings: NDArray[np.float32]):
    chunks = [
        Chunk(chunk_id="1", document_id="1", source="source1", page_number=1, chunk_index=0, text="text1", start_char=0, end_char=5),
    ]
    with pytest.raises(ValueError, match="chunk_embeddings must be a 2D array"):
        InMemoryRetriever(chunks, chunk_embeddings)

def test_search_returns_empty_list_for_empty_chunk_collection():
    chunks = []
    chunk_embeddings = np.empty((0, 2), dtype=np.float32)
    query_embedding = np.array([1.0, 0.0], dtype=np.float32)
    retriever = InMemoryRetriever(chunks, chunk_embeddings)
    results = retriever.search(query_embedding, top_k=3)
    assert results == []