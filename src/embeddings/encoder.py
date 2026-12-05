import numpy as np
import torch
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer


class EmbeddingService:
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str | None = None,
    ) -> None:
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = SentenceTransformer(model_name, device=device)
        self.device = device

    @property
    def embedding_dimension(self) -> int:
        dimension = self.model.get_embedding_dimension()

        if dimension is None:
            raise ValueError("Unable to determine embedding dimension")

        return dimension

    def encode(
        self,
        texts: list[str],
        batch_size: int = 32,
    ) -> NDArray[np.float32]:
        if batch_size <= 0:
            raise ValueError("Batch size must be greater than 0")
        if not texts:
            return np.empty(
                (0, self.embedding_dimension),
                dtype=np.float32,
            )
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        return np.asarray(embeddings, dtype=np.float32)
