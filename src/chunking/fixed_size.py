from uuid import uuid4

from src.schemas import Chunk, Document


def chunk_document(
    document: Document,
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[Chunk]:
    chunks: list[Chunk] = []

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than 0")

    if overlap < 0:
        raise ValueError("Overlap must be greater than or equal to 0")

    if overlap >= chunk_size:
        raise ValueError("Overlap must be less than chunk size")

    stride = chunk_size - overlap

    for i in range(0, len(document.text), stride):
        start_char = i
        end_char = min(start_char + chunk_size, len(document.text))
        text = document.text[start_char:end_char]
        if text.strip():
            chunk = Chunk(
                chunk_id=str(uuid4()),
                document_id=document.document_id,
                source=document.source,
                page_number=document.page_number,
                chunk_index=len(chunks),
                start_char=start_char,
                end_char=end_char,
                text=text,
            )
            chunks.append(chunk)
        if end_char == len(document.text):
            break
    return chunks
