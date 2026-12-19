from pathlib import Path
from src.retrieval.retriever import InMemoryRetriever
from src.embeddings.encoder import EmbeddingService
from src.ingestion.loader import load_pdf 


def ingest_pdf(
    file_path: str | Path,
    embedding_service: EmbeddingService,
) -> InMemoryRetriever:
    documents = load_pdf(file_path)

    if not documents:
        raise ValueError(f"No documents found in {file_path}")

    document_embeddings = embedding_service.encode([document.text for document in documents])

    return InMemoryRetriever(documents, document_embeddings)