import torch
from sentence_transformers import SentenceTransformer
import numpy as np
device = "mps" if torch.backends.mps.is_available() else "cpu"

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device=device,
)

sentences = [
    "Employees receive 24 days of annual leave.",
    "Staff are entitled to paid vacation.",
    "Kubernetes manages containerized applications.",
]

embeddings = model.encode(
    sentences,
    convert_to_numpy=True,
    normalize_embeddings=True,
)

print(model.device)
print(model.get_embedding_dimension())
print(model.max_seq_length)
print(type(embeddings))
print(embeddings.shape)
print(embeddings.dtype)
print(embeddings[0][:10])
print(np.linalg.norm(embeddings, axis=1))
print(np.dot(embeddings[0], embeddings[1]))
print(np.dot(embeddings[0], embeddings[2]))