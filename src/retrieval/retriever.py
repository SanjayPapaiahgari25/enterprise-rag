from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.schemas import Chunk
from src.retrieval.normalization import normalize_embeddings
from src.retrieval.brute_force import cosine_search

@dataclass
class RetrievalResult:
    chunk: Chunk
    score: float


class InMemoryRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        chunk_embeddings: NDArray[np.float32],
    ) -> None:
        if chunk_embeddings.ndim != 2:
            raise ValueError("chunk_embeddings must be a 2D array")
        if chunk_embeddings.shape[0] != len(chunks):
            raise ValueError("Number of chunks must match number of embeddings")
        
        self.chunks = chunks.copy()
        self.normalized_embeddings = normalize_embeddings(chunk_embeddings)

    def search(
        self,
        query_embedding: NDArray[np.float32],
        top_k: int = 3,
    ) -> list[RetrievalResult]:
        indices, scores = cosine_search(self.normalized_embeddings, query_embedding, top_k)
        
        return [RetrievalResult(chunk=self.chunks[i], score=float(s)) for i, s in zip(indices, scores)]