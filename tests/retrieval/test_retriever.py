import numpy as np
import pytest
from numpy.typing import NDArray
from src.schemas import Document
from src.retrieval.retriever import InMemoryRetriever, RetrievalResult

def test_search_returns_ranked_documents_with_scores():
    documents = [
        Document(document_id="1", source="source1", page_number=1, text="text1"),
        Document(document_id="2", source="source2", page_number=2, text="text2"),
        Document(document_id="3", source="source3", page_number=3, text="text3"),
    ]
    document_embeddings = np.array([
        [0.0, 1.0],
        [3.0, 4.0],
        [1.0, 0.0],
    ],
    dtype=np.float32,
    )
    query_embedding = np.array([2.0, 0.0], dtype=np.float32)
    top_k = 2
    retriever = InMemoryRetriever(documents, document_embeddings)
    results = retriever.search(query_embedding, top_k)

    assert len(results) == top_k
    assert all(isinstance(result, RetrievalResult) for result in results)
    assert results[0].document is documents[2]
    assert results[1].document is documents[1]
    np.testing.assert_allclose(results[0].score, 1.0)
    np.testing.assert_allclose(results[1].score, 0.6)
    assert all(isinstance(result.score, float) for result in results)


def test_retriever_rejects_mismatched_document_count():
    documents = [
        Document(document_id="1", source="source1", page_number=1, text="text1"),
        Document(document_id="2", source="source2", page_number=2, text="text2"),
    ]
    document_embeddings = np.array([
        [0.0, 1.0],
        [3.0, 4.0],
        [1.0, 0.0],
    ],
    dtype=np.float32,
    )
    with pytest.raises(ValueError, match="Number of documents must match number of embeddings"):
        InMemoryRetriever(documents, document_embeddings)


@pytest.mark.parametrize(
    "document_embeddings",
    [
        np.array([3.0, 4.0], dtype=np.float32),
        np.array([[[3.0, 4.0]]], dtype=np.float32),
    ],
)
def test_retriever_rejects_invalid_embedding_dimensions(document_embeddings: NDArray[np.float32]):
    documents = [
        Document(document_id="1", source="source1", page_number=1, text="text1"),
    ]
    with pytest.raises(ValueError, match="document_embeddings must be a 2D array"):
        InMemoryRetriever(documents, document_embeddings)

def test_search_returns_empty_list_for_empty_document_collection():
    documents = []
    document_embeddings = np.empty((0, 2), dtype=np.float32)
    query_embedding = np.array([1.0, 0.0], dtype=np.float32)
    retriever = InMemoryRetriever(documents, document_embeddings)
    results = retriever.search(query_embedding, top_k=3)
    assert results == []