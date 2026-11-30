import uuid
from pathlib import Path

import pymupdf

from src.schemas import Document


def load_pdf(file_path: str | Path) -> list[Document]:
    """
    Extract non-empty pages from a PDF as Document objects.

    Args:
        file_path: Path to the PDF file.

    Returns:
        A list of Document objects containing extracted text
        and page-level metadata.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the path is not a regular file or
            does not have a PDF extension.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    if not file_path.is_file():
        raise ValueError(f"File {file_path} is not a regular file")
    if file_path.suffix.lower() != ".pdf":
        raise ValueError(f"File {file_path} is not a PDF file")

    document_id = str(uuid.uuid4())
    filename = file_path.name

    with pymupdf.open(file_path) as pdf:
        documents: list[Document] = []
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text")
            if text.strip():
                document = Document(
                    document_id=document_id,
                    source=filename,
                    page_number=page_number,
                    text=text,
                )
                documents.append(document)
        return documents
