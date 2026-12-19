from pathlib import Path
from collections import Counter

import numpy as np
import pytest
import pymupdf

from src.schemas import Document
from src.retrieval.retriever import InMemoryRetriever
from src.embeddings.encoder import EmbeddingService
from src.ingestion.pipeline import ingest_pdf
from src.ingestion.loader import load_pdf

@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    """Fixture to provide a sample PDF file for testing."""
    pdf_path = tmp_path / "sample.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 72), "Python is a programming language.")
        page.insert_text((72, 100), "kubernetes is a container orchestration platform.")
        doc.new_page()  # Intentionally empty page
        page = doc.new_page()
        page.insert_text((72, 72), "database replication is a technique to replicate data from one database to another.")
        page.insert_text((72, 150), "The heart pumps blood throughout the body.")
        doc.save(pdf_path)

    return pdf_path

def test_ingest_pdf_success(mocker) -> None:
    document1 = Document(
        document_id="doc-1",
        source="test.pdf",
        page_number=1,
        text="ABCDEFGHIJ",
    )

    document2 = Document(
        document_id="doc-1",
        source="test.pdf",
        page_number=3,
        text="KLMNOPQRST",
    )
    
    pdf_loader = mocker.patch("src.ingestion.pipeline.load_pdf", return_value=[document1, document2])
    embeddings = mocker.Mock(spec=EmbeddingService)
    embeddings.encode.return_value = np.eye(4, dtype=np.float32)
    retriever = ingest_pdf("test.pdf", embeddings, chunk_size=5, overlap=0)
    
    pdf_loader.assert_called_once_with("test.pdf")
    embeddings.encode.assert_called_once_with(["ABCDE", "FGHIJ", "KLMNO", "PQRST"])

    assert len(retriever.chunks) == 4
    assert isinstance(retriever, InMemoryRetriever)
    assert [chunk.page_number for chunk in retriever.chunks] == [1, 1, 3, 3]
    np.testing.assert_allclose(
    retriever.normalized_embeddings,
    embeddings.encode.return_value,
    )

def test_end_to_end_ingestion_and_retrieval(
    sample_pdf: Path,
) -> None:
    """Test end-to-end ingestion and retrieval of a sample PDF file."""
    embeddings = EmbeddingService()
    retriever = ingest_pdf(sample_pdf, embeddings, chunk_size=60, overlap=20)
    assert isinstance(retriever, InMemoryRetriever)
    assert [chunk.page_number for chunk in retriever.chunks] == [1, 1, 3, 3, 3]
    assert Counter(chunk.page_number for chunk in retriever.chunks) == {1: 2, 3: 3}
    query_embedding = embeddings.encode(["Which organ pumps blood throughout the body?"])[0]
    retrieved_chunks = retriever.search(query_embedding, top_k=1)
    assert len({chunk.document_id for chunk in retriever.chunks}) == 1
    assert len(retrieved_chunks) == 1
    assert retrieved_chunks[0].chunk.document_id == retriever.chunks[2].document_id
    assert retrieved_chunks[0].chunk.page_number == 3
    assert "The heart pumps blood throughout the body." in retrieved_chunks[0].chunk.text
    assert retrieved_chunks[0].chunk.source == sample_pdf.name
    assert retrieved_chunks[0].chunk.start_char == 80
    assert retrieved_chunks[0].chunk.end_char == 127
    loaded_pdf = load_pdf(sample_pdf)
    assert retrieved_chunks[0].chunk.text == next(doc for doc in loaded_pdf if doc.page_number == 3).text[retrieved_chunks[0].chunk.start_char:retrieved_chunks[0].chunk.end_char]