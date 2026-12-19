from pathlib import Path

import numpy as np
import pytest
import pymupdf

from src.schemas import Document
from src.retrieval.retriever import InMemoryRetriever
from src.embeddings.encoder import EmbeddingService
from src.ingestion.pipeline import ingest_pdf

@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    """Fixture to provide a sample PDF file for testing."""
    pdf_path = tmp_path / "sample.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 72), "Python is a programming language.")
        doc.new_page()  # Intentionally empty page
        page = doc.new_page()
        page.insert_text((72, 72), "The heart pumps blood throughout the body.")
        doc.save(pdf_path)

    return pdf_path

def test_ingest_pdf_success(mocker) -> None:
    document1 = Document(
        document_id="doc-1",
        source="test.pdf",
        page_number=1,
        text="Hello, world!",
    )

    document2 = Document(
        document_id="doc-2",
        source="test.pdf",
        page_number=2,
        text="This is a test document.",
    )
    
    pdf_loader = mocker.patch("src.ingestion.pipeline.load_pdf", return_value=[document1, document2])
    embeddings = mocker.Mock(spec=EmbeddingService)
    embeddings.encode.return_value = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    retriever = ingest_pdf("test.pdf", embeddings)
    
    pdf_loader.assert_called_once_with("test.pdf")
    embeddings.encode.assert_called_once_with([document1.text, document2.text])

    assert isinstance(retriever, InMemoryRetriever)
    assert retriever.documents == [document1, document2]
    np.testing.assert_allclose(
    retriever.normalized_embeddings,
    embeddings.encode.return_value,
    )

def test_end_to_end_ingestion_and_retrieval(
    sample_pdf: Path,
) -> None:
    """Test end-to-end ingestion and retrieval of a sample PDF file."""
    embeddings = EmbeddingService()
    retriever = ingest_pdf(sample_pdf, embeddings)
    assert isinstance(retriever, InMemoryRetriever)
    assert [doc.page_number for doc in retriever.documents] == [1, 3]
    query_embedding = embeddings.encode(["Which organ pumps blood throughout the body?"])[0]
    retrieved_docs = retriever.search(query_embedding, top_k=1)
    assert len(retrieved_docs) == 1
    assert retrieved_docs[0].document.document_id == retriever.documents[1].document_id
    assert retrieved_docs[0].document.page_number == 3
    assert retrieved_docs[0].document.text.strip() == "The heart pumps blood throughout the body."
    assert retrieved_docs[0].document.source == sample_pdf.name