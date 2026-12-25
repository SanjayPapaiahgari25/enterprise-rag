from qdrant_client import QdrantClient, models
from numpy.typing import NDArray
import numpy as np
from src.schemas import Chunk
from src.vector_store.identifiers import generate_point_id

class QdrantVectorStore:
    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        embedding_dimension: int,
    ) -> None:
        if not collection_name.strip():
            raise ValueError("Collection name must be a non-empty string")

        if embedding_dimension <= 0:
            raise ValueError("Embedding dimension must be greater than 0")

        self.client = client
        self.collection_name = collection_name
        self.embedding_dimension = embedding_dimension

        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection_name):
            collection_info = self.client.get_collection(
                collection_name=self.collection_name
            )
            vector_config = collection_info.config.params.vectors

            if not isinstance(vector_config, models.VectorParams):
                raise ValueError(
                    "Expected a single unnamed dense vector configuration"
                )

            if vector_config.size != self.embedding_dimension:
                raise ValueError(
                    "Embedding dimension mismatch. "
                    f"Expected {self.embedding_dimension}, got {vector_config.size}"
                )

            if vector_config.distance != models.Distance.COSINE:
                raise ValueError(
                    "Distance mismatch. "
                    f"Expected COSINE, got {vector_config.distance.name}"
                )

            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=self.embedding_dimension,
                distance=models.Distance.COSINE,
            ),
        )

    def _build_point(
        self,
        chunk: Chunk,
        embedding: NDArray[np.float32],
        tenant_id: str,
        document_key: str,
        document_version: str,
    ) -> models.PointStruct:
        if embedding.ndim != 1:
            raise ValueError("Embedding must be a 1D array")

        if embedding.shape[0] != self.embedding_dimension:
            raise ValueError(
                "Embedding dimension mismatch. "
                f"Expected {self.embedding_dimension}, got {embedding.shape[0]}"
            )

        point_id = generate_point_id(
            tenant_id=tenant_id,
            document_key=document_key,
            document_version=document_version,
            page_number=chunk.page_number,
            chunk_index=chunk.chunk_index,
        )

        embedding_list = embedding.tolist()
        payload = chunk.model_dump()
        payload["tenant_id"] = tenant_id
        payload["document_key"] = document_key
        payload["document_version"] = document_version
        return models.PointStruct(
            id=point_id,
            vector=embedding_list,
            payload=payload,
        )