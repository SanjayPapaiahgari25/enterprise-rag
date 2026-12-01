import pytest
from pydantic import ValidationError

from src.schemas import Chunk


@pytest.fixture
def valid_chunk_data() -> dict[str, str | int]:
    return {
        "chunk_id": "1",
        "document_id": "1",
        "source": "1",
        "page_number": 1,
        "chunk_index": 0,
        "text": "Hello, world!",
        "start_char": 0,
        "end_char": 13,
    }


def test_valid_chunk(valid_chunk_data: dict[str, str | int]) -> None:
    chunk = Chunk.model_validate(valid_chunk_data)
    assert chunk.model_dump() == valid_chunk_data


def test_nonzero_start_offset(valid_chunk_data: dict[str, str | int]) -> None:
    valid_chunk_data["start_char"] = 100
    valid_chunk_data["end_char"] = 113

    chunk = Chunk.model_validate(valid_chunk_data)
    assert chunk.model_dump() == valid_chunk_data


def test_preserve_original_text(valid_chunk_data: dict[str, str | int]) -> None:
    text = "  Hello, world!  "
    valid_chunk_data["text"] = text
    valid_chunk_data["end_char"] = len(text)
    chunk = Chunk.model_validate(valid_chunk_data)
    assert chunk.text == valid_chunk_data["text"]


@pytest.mark.parametrize("page_number", [0, -1])
def test_invalid_page_number(
    page_number: int, valid_chunk_data: dict[str, str | int]
) -> None:
    valid_chunk_data["page_number"] = page_number
    with pytest.raises(ValidationError) as exc_info:
        Chunk.model_validate(valid_chunk_data)

    errors = exc_info.value.errors()

    assert len(errors) == 1
    assert errors[0]["loc"] == ("page_number",)
    assert errors[0]["type"] == "greater_than_equal"


def test_invalid_chunk_index(valid_chunk_data: dict[str, str | int]) -> None:
    valid_chunk_data["chunk_index"] = -1
    with pytest.raises(ValidationError) as exc_info:
        Chunk.model_validate(valid_chunk_data)

    errors = exc_info.value.errors()
    assert len(errors) == 1
    assert errors[0]["loc"] == ("chunk_index",)
    assert errors[0]["type"] == "greater_than_equal"


def test_negative_start_char(valid_chunk_data: dict[str, str | int]) -> None:
    valid_chunk_data["start_char"] = -1
    with pytest.raises(ValidationError) as exc_info:
        Chunk.model_validate(valid_chunk_data)

    errors = exc_info.value.errors()
    assert len(errors) == 1
    assert errors[0]["loc"] == ("start_char",)
    assert errors[0]["type"] == "greater_than_equal"


@pytest.mark.parametrize("end_char", [-1, 0])
def test_nonpositive_end_char(
    end_char: int, valid_chunk_data: dict[str, str | int]
) -> None:
    valid_chunk_data["end_char"] = end_char
    with pytest.raises(ValidationError) as exc_info:
        Chunk.model_validate(valid_chunk_data)

    errors = exc_info.value.errors()
    assert len(errors) == 1
    assert errors[0]["loc"] == ("end_char",)
    assert errors[0]["type"] == "greater_than"


def test_empty_text(valid_chunk_data: dict[str, str | int]) -> None:
    valid_chunk_data["text"] = ""
    with pytest.raises(ValidationError) as exc_info:
        Chunk.model_validate(valid_chunk_data)

    errors = exc_info.value.errors()
    assert len(errors) == 1
    assert errors[0]["loc"] == ("text",)
    assert errors[0]["type"] == "string_too_short"


@pytest.mark.parametrize("text", [" ", "   ", "\n", "\t", " \n\t "])
def test_whitespace_only_text(
    text: str, valid_chunk_data: dict[str, str | int]
) -> None:
    valid_chunk_data["text"] = text
    with pytest.raises(ValidationError) as exc_info:
        Chunk.model_validate(valid_chunk_data)

    errors = exc_info.value.errors()
    assert len(errors) == 1
    assert errors[0]["loc"] == ("text",)
    assert errors[0]["type"] == "value_error"
    assert "Text cannot be empty or whitespace-only" in errors[0]["msg"]


def test_equal_offsets(valid_chunk_data: dict[str, str | int]) -> None:
    valid_chunk_data["start_char"] = 10
    valid_chunk_data["end_char"] = 10
    with pytest.raises(ValidationError) as exc_info:
        Chunk.model_validate(valid_chunk_data)

    errors = exc_info.value.errors()
    assert len(errors) == 1
    assert errors[0]["loc"] == ()
    assert errors[0]["type"] == "value_error"
    assert "End character must be greater than start character" in errors[0]["msg"]


def test_reversed_offsets(valid_chunk_data: dict[str, str | int]) -> None:
    valid_chunk_data["start_char"] = 10
    valid_chunk_data["end_char"] = 5
    with pytest.raises(ValidationError) as exc_info:
        Chunk.model_validate(valid_chunk_data)

    errors = exc_info.value.errors()
    assert len(errors) == 1
    assert errors[0]["loc"] == ()
    assert errors[0]["type"] == "value_error"
    assert "End character must be greater than start character" in errors[0]["msg"]


@pytest.mark.parametrize("end_char", [10, 17])
def test_text_length_mismatch(
    end_char: int, valid_chunk_data: dict[str, str | int]
) -> None:
    valid_chunk_data["end_char"] = end_char
    with pytest.raises(ValidationError) as exc_info:
        Chunk.model_validate(valid_chunk_data)

    errors = exc_info.value.errors()
    assert len(errors) == 1
    assert errors[0]["loc"] == ()
    assert errors[0]["type"] == "value_error"
    assert "Text length must equal end_char - start_char" in errors[0]["msg"]
