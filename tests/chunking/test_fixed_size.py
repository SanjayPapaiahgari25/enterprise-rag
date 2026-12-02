from uuid import UUID

import pytest

from src.chunking.fixed_size import chunk_document
from src.schemas import Chunk, Document


@pytest.fixture
def sample_document() -> Document:
    return Document(
        document_id="doc-001",
        source="sample.pdf",
        page_number=3,
        text="ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    )


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_invalid_chunk_size(chunk_size: int, sample_document: Document) -> None:
    with pytest.raises(ValueError, match="Chunk size must be greater than 0"):
        chunk_document(sample_document, chunk_size=chunk_size, overlap=0)


@pytest.mark.parametrize(
    "chunk_size,overlap, error_message",
    [
        (5, -1, "Overlap must be greater than or equal to 0"),
        (5, 5, "Overlap must be less than chunk size"),
        (5, 6, "Overlap must be less than chunk size"),
    ],
)
def test_invalid_overlap(
    chunk_size: int, overlap: int, error_message: str, sample_document: Document
) -> None:
    with pytest.raises(ValueError, match=error_message):
        chunk_document(sample_document, chunk_size=chunk_size, overlap=overlap)


@pytest.mark.parametrize(
    "chunk_size, overlap, expected_chunks",
    [
        # 1. No overlap, partial final chunk
        (5, 0, ["ABCDE", "FGHIJ", "KLMNO", "PQRST", "UVWXY", "Z"]),
        # 2. Overlapping chunks
        (10, 3, ["ABCDEFGHIJ", "HIJKLMNOPQ", "OPQRSTUVWX", "VWXYZ"]),
        # 3. Document smaller than chunk size
        (30, 0, ["ABCDEFGHIJKLMNOPQRSTUVWXYZ"]),
        # 4. Document equal to chunk size
        (26, 0, ["ABCDEFGHIJKLMNOPQRSTUVWXYZ"]),
        # 5. Exact multiple of chunk size
        (13, 0, ["ABCDEFGHIJKLM", "NOPQRSTUVWXYZ"]),
        # 6. Prevent redundant final chunk
        (10, 2, ["ABCDEFGHIJ", "IJKLMNOPQR", "QRSTUVWXYZ"]),
        # 7. Maximum valid overlap
        (25, 24, ["ABCDEFGHIJKLMNOPQRSTUVWXY", "BCDEFGHIJKLMNOPQRSTUVWXYZ"]),
    ],
)
def test_chunk_boundaries(
    chunk_size: int,
    overlap: int,
    expected_chunks: list[str],
    sample_document: Document,
) -> None:
    chunks = chunk_document(sample_document, chunk_size=chunk_size, overlap=overlap)
    assert len(chunks) == len(expected_chunks)
    assert [chunk.text for chunk in chunks] == expected_chunks


def test_default_parameters(sample_document: Document) -> None:
    sample_document.text = "A" * 450 + "B" * 450 + "C" * 100

    chunks = chunk_document(sample_document)
    assert len(chunks) == 3
    assert [chunk.text for chunk in chunks] == [
        "A" * 450 + "B" * 50,
        "B" * 450 + "C" * 50,
        "C" * 100,
    ]


@pytest.mark.parametrize("text", ["", "     ", "\n\t "])
def test_empty_document(
    text: str,
    sample_document: Document,
) -> None:
    sample_document.text = text
    chunks = chunk_document(sample_document, chunk_size=3, overlap=1)
    assert chunks == []


def test_skip_whitespace_only_chunks(
    sample_document: Document,
) -> None:
    sample_document.text = "ABCDE     FGHIJ"

    chunks = chunk_document(sample_document, chunk_size=5, overlap=0)

    assert len(chunks) == 2
    assert [chunk.text for chunk in chunks] == ["ABCDE", "FGHIJ"]
    assert [chunk.chunk_index for chunk in chunks] == [0, 1]
    assert [chunk.start_char for chunk in chunks] == [0, 10]
    assert [chunk.end_char for chunk in chunks] == [5, 15]


def test_preserve_original_whitespace(
    sample_document: Document,
) -> None:
    sample_document.text = " AB  CD "

    chunks = chunk_document(sample_document, chunk_size=4, overlap=0)
    assert len(chunks) == 2
    assert [chunk.text for chunk in chunks] == [" AB ", " CD "]
    assert [chunk.start_char for chunk in chunks] == [0, 4]
    assert [chunk.end_char for chunk in chunks] == [4, 8]


def test_metadata_preservation(sample_document: Document) -> None:
    chunks = chunk_document(
        sample_document,
        chunk_size=10,
        overlap=3,
    )

    assert isinstance(chunks, list)
    assert len(chunks) == 4
    assert all(isinstance(chunk, Chunk) for chunk in chunks)
    assert all(chunk.document_id == sample_document.document_id for chunk in chunks)
    assert all(chunk.source == sample_document.source for chunk in chunks)
    assert all(chunk.page_number == sample_document.page_number for chunk in chunks)


def test_unique_chunk_ids(sample_document: Document) -> None:
    chunks = chunk_document(
        sample_document,
        chunk_size=10,
        overlap=3,
    )

    assert len(chunks) == 4
    assert all(isinstance(chunk.chunk_id, str) for chunk in chunks)
    parsed_ids = [UUID(chunk.chunk_id) for chunk in chunks]
    assert all(parsed_uuid.version == 4 for parsed_uuid in parsed_ids)
    assert len(set(parsed_ids)) == len(chunks)


@pytest.mark.parametrize(
    "chunk_size, overlap",
    [
        (5, 0),
        (10, 3),
        (25, 24),
        (30, 0),
    ],
)
def test_chunk_invariants(
    chunk_size: int,
    overlap: int,
    sample_document: Document,
) -> None:
    chunks = chunk_document(
        sample_document,
        chunk_size=chunk_size,
        overlap=overlap,
    )

    # Verify nonempty output
    assert chunks
    # Verify all seven chunk-level invariants
    for index, chunk in enumerate(chunks):
        assert len(chunk.text) <= chunk_size
        assert len(chunk.text) == chunk.end_char - chunk.start_char
        assert chunk.text == sample_document.text[chunk.start_char : chunk.end_char]
        assert chunk.start_char >= 0
        assert chunk.end_char <= len(sample_document.text)
        assert chunk.text.strip()
        assert chunk.chunk_index == index
