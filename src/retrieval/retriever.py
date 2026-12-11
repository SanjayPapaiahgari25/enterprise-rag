from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

# Import your existing Document model
from src.schemas import Document
from src.retrieval.normalization import normalize_embeddings
from src.retrieval.brute_force import cosine_search

@dataclass
class RetrievalResult:
    document: Document
    score: float


class InMemoryRetriever:
    def __init__(
        self,
        documents: list[Document],
        document_embeddings: NDArray[np.float32],
    ) -> None:
        if document_embeddings.ndim != 2:
            raise ValueError("document_embeddings must be a 2D array")
        if document_embeddings.shape[0] != len(documents):
            raise ValueError("Number of documents must match number of embeddings")
        
        self.documents = documents.copy()
        self.normalized_embeddings = normalize_embeddings(document_embeddings)

    def search(
        self,
        query_embedding: NDArray[np.float32],
        top_k: int = 3,
    ) -> list[RetrievalResult]:
        indices, scores = cosine_search(self.normalized_embeddings, query_embedding, top_k)
        
        return [RetrievalResult(document=self.documents[i], score=float(s)) for i, s in zip(indices, scores)]