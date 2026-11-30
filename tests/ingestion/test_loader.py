from pathlib import Path
from uuid import UUID

import pymupdf
import pytest

from src.ingestion.loader import load_pdf
from src.schemas import Document

# Fixtures


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    pdf_path = tmp_path / "sample.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((50, 50), "Hello, world!")

        pdf.new_page()

        page = pdf.new_page()
        page.insert_text((50, 50), "This is a sample PDF file.")

        pdf.save(pdf_path)
    return pdf_path


@pytest.fixture
def blank_pdf(tmp_path: Path) -> Path:
    pdf_path = tmp_path / "blank.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(pdf_path)
    return pdf_path


@pytest.fixture
def uppercase_pdf(tmp_path: Path) -> Path:
    pdf_path = tmp_path / "sample.PDF"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((50, 50), "Hello, world!")

        pdf.new_page()

        page = pdf.new_page()
        page.insert_text((50, 50), "This is a sample PDF file.")

        pdf.save(pdf_path)
    return pdf_path


# Input validation tests
@pytest.mark.parametrize("input_type", [str, Path])
def test_supported_input_types(
    sample_pdf: Path, input_type: type[str] | type[Path]
) -> None:
    """Test that the loader can accept a string or Path input."""
    documents = load_pdf(input_type(sample_pdf))
    assert len(documents) == 2


def test_file_not_found(tmp_path: Path) -> None:
    """Test that loading a nonexistent PDF raises an error."""
    with pytest.raises(FileNotFoundError, match="File not found"):
        load_pdf(tmp_path / "nonexistent.pdf")


def test_directory_path(tmp_path: Path) -> None:
    """Test that the loader rejects directory paths."""
    with pytest.raises(ValueError, match="is not a regular file"):
        load_pdf(tmp_path)


def test_unsupported_extension(tmp_path: Path) -> None:
    """Test that the loader rejects non-PDF files."""
    file_path = tmp_path / "not_a_pdf.txt"
    file_path.write_text("This is a text file.")
    with pytest.raises(ValueError, match="is not a PDF file"):
        load_pdf(file_path)


def test_uppercase_extension(uppercase_pdf: Path) -> None:
    """Test that the loader can load PDF files with uppercase extensions."""
    documents = load_pdf(uppercase_pdf)
    assert len(documents) == 2


# Document extraction tests


def test_return_type(sample_pdf: Path) -> None:
    """Test that the loader returns a list of Document objects."""
    documents = load_pdf(sample_pdf)

    assert isinstance(documents, list)
    assert len(documents) == 2
    assert all(isinstance(doc, Document) for doc in documents)


def test_extracted_text(sample_pdf: Path) -> None:
    """Test that the loader extracts text from PDF files."""
    documents = load_pdf(sample_pdf)

    assert [doc.text.strip() for doc in documents] == [
        "Hello, world!",
        "This is a sample PDF file.",
    ]


def test_skip_empty_pages(sample_pdf: Path) -> None:
    """Test that the loader skips empty pages."""
    documents = load_pdf(sample_pdf)
    assert len(documents) == 2
    assert all(doc.text.strip() for doc in documents)
    assert 2 not in [doc.page_number for doc in documents]


def test_blank_pdf(blank_pdf: Path) -> None:
    """Test that the loader returns an empty list for blank PDF files."""
    documents = load_pdf(blank_pdf)
    assert documents == []


# Metadata tests


def test_preserve_page_numbers(sample_pdf: Path) -> None:
    """Test that the loader preserves original PDF page numbers."""
    documents = load_pdf(sample_pdf)
    assert [doc.page_number for doc in documents] == [1, 3]


def test_source_filename(sample_pdf: Path) -> None:
    """Test that the loader preserves the original source filename."""
    documents = load_pdf(sample_pdf)
    assert [doc.source for doc in documents] == [sample_pdf.name, sample_pdf.name]


def test_same_document_id(sample_pdf: Path) -> None:
    """Test that pages from the same PDF share a document ID."""
    documents = load_pdf(sample_pdf)
    assert len(documents) == 2
    assert all(doc.document_id for doc in documents)
    assert len({doc.document_id for doc in documents}) == 1


def test_valid_document_id(sample_pdf: Path) -> None:
    """Test that the loader generates valid version 4 UUIDs."""
    documents = load_pdf(sample_pdf)
    assert len(documents) == 2
    assert all(isinstance(doc.document_id, str) for doc in documents)
    parsed_uuids = [UUID(doc.document_id) for doc in documents]
    assert all(parsed_uuid.version == 4 for parsed_uuid in parsed_uuids)
