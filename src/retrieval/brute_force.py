import numpy as np
from numpy.typing import NDArray

from src.retrieval.normalization import normalize_embeddings


def brute_force_search(
    document_embeddings: NDArray[np.float32],
    query_embedding: NDArray[np.float32],
    top_k: int = 3,
) -> tuple[NDArray[np.intp], NDArray[np.float32]]:
    similarity_scores = document_embeddings @ query_embedding
    top_k_indices = np.argsort(similarity_scores,descending=True)[:top_k]
    top_k_scores = similarity_scores[top_k_indices]
    return top_k_indices, top_k_scores

def brute_force_search_optimized(
    document_embeddings: NDArray[np.float32],
    query_embedding: NDArray[np.float32],
    top_k: int = 3,
) -> tuple[NDArray[np.intp], NDArray[np.float32]]:

    if document_embeddings.ndim != 2:
        raise ValueError("document_embeddings must be a 2D array")
    if query_embedding.ndim != 1:
        raise ValueError("query_embedding must be a 1D array")
    if document_embeddings.shape[1] != query_embedding.shape[0]:
        raise ValueError("document_embeddings columns and query_embedding rows must have the same dimensionality")
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if top_k > document_embeddings.shape[0]:
        top_k = document_embeddings.shape[0]
    if document_embeddings.shape[0] == 0:
        return np.array([], dtype=np.intp), np.array([], dtype=np.float32)
    
    # Calculate all similarity scores
    similarity_scores = document_embeddings @ query_embedding

    # Identify top K candidates using np.argpartition()
    top_k_indices = np.argpartition(similarity_scores, -top_k)[-1:-top_k-1:-1]
    top_k_scores = similarity_scores[top_k_indices]
    sorted_indexes = np.argsort(top_k_scores, descending=True)
    top_k_indices = top_k_indices[sorted_indexes]
    top_k_scores = top_k_scores[sorted_indexes]
    return top_k_indices, top_k_scores


def cosine_search(
    normalized_document_embeddings: NDArray[np.float32],
    query_embedding: NDArray[np.float32],
    top_k: int = 3,
) -> tuple[NDArray[np.intp], NDArray[np.float32]]:
    if query_embedding.ndim != 1:
        raise ValueError("query_embedding must be a 1D array")
    
    normalized_query_embedding = normalize_embeddings(query_embedding.reshape(1, -1)).squeeze(axis=0)

    return brute_force_search_optimized(normalized_document_embeddings, normalized_query_embedding, top_k)

document_embeddings = np.array(
    [
        [1.0, 0.0],
        [0.6, 0.8],
        [0.8, 0.6],
        [0.0, 1.0],
    ],
    dtype=np.float32,
)

query_embedding = np.array(
    [1.0, 0.0],
    dtype=np.float32,
)

indices, scores = brute_force_search_optimized(
    document_embeddings,
    query_embedding,
    top_k=2,
)