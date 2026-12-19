from pathlib import Path
from src.retrieval.retriever import InMemoryRetriever
from src.embeddings.encoder import EmbeddingService
from src.ingestion.loader import load_pdf 
from src.chunking.fixed_size import chunk_document
from src.schemas import Chunk


def ingest_pdf(
    file_path: str | Path,
    embedding_service: EmbeddingService,
    chunk_size: int = 500,
    overlap: int = 50
) -> InMemoryRetriever:
    documents = load_pdf(file_path)

    if not documents:
        raise ValueError(f"No documents found in {file_path}")

    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(chunk_document(document, chunk_size, overlap))

    if not chunks:
        raise ValueError(f"No chunks found in {file_path}")
    
    chunk_embeddings = embedding_service.encode([chunk.text for chunk in chunks])

    return InMemoryRetriever(chunks, chunk_embeddings)