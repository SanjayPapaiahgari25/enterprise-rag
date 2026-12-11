import numpy as np
from numpy.typing import NDArray


def normalize_embeddings(
    embeddings: NDArray[np.float32],
) -> NDArray[np.float32]:
    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a 2D array")

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    
    return embeddings / norms