from uuid import UUID
import pytest
from src.vector_store.identifiers import generate_point_id


@pytest.fixture
def base_input() -> dict[str, str | int]:
    return {
        "tenant_id": "tenant1",
        "document_key": "handbook.pdf",
        "document_version": "v1",
        "page_number": 1,
        "chunk_index": 0,
    }


def test_generate_point_id_is_deterministic() -> None:
    identifier1 = generate_point_id(
        tenant_id="123",
        document_key="456",
        document_version="789",
        page_number=1,
        chunk_index=0,
    )
    identifier2 = generate_point_id(
        tenant_id="123",
        document_key="456",
        document_version="789",
        page_number=1,
        chunk_index=0,
    )
    assert identifier1 == identifier2


def test_generate_point_id_returns_valid_uuid5() -> None:
    identifier1 = generate_point_id(
        tenant_id="123",
        document_key="456",
        document_version="789",
        page_number=1,
        chunk_index=0,
    )

    assert isinstance(identifier1, str)
    parsed_uuid = UUID(identifier1)
    assert parsed_uuid.version == 5



def test_generate_point_id_handles_ambiguous_delimiters() -> None:
    identifier1 = generate_point_id(
        tenant_id="a/b",
        document_key="c",
        document_version="v1",
        page_number=1,
        chunk_index=0,
    )
    identifier2 = generate_point_id(
        tenant_id="a",
        document_key="b/c",
        document_version="v1",
        page_number=1,
        chunk_index=0,
    )
    assert identifier1 != identifier2

@pytest.mark.parametrize(
    "field, new_value",
    [
        ("tenant_id", "tenant2"),
        ("document_key", "policy.pdf"),
        ("document_version", "v2"),
        ("page_number", 2),
        ("chunk_index", 1),
    ],
)
def test_generate_point_id_changes_when_field_changes(
    field: str,
    new_value: str | int,
    base_input: dict[str, str | int],
) -> None:
    base_identifier = generate_point_id(**base_input)
    modified_input = base_input.copy()
    modified_input[field] = new_value
    modified_identifier = generate_point_id(**modified_input)
    assert base_identifier != modified_identifier


@pytest.mark.parametrize(
    "field, invalid_value, expected_message",
    [
        ("tenant_id", None, "Tenant ID is required"),
        ("tenant_id", "", "Tenant ID is required"),
        ("tenant_id", " ", "Tenant ID is required"),
        ("document_key", None, "Document key is required"),
        ("document_key", "", "Document key is required"),
        ("document_key", " ", "Document key is required"),
        ("document_version", None, "Document version is required"),
        ("document_version", "", "Document version is required"),
        ("document_version", " ", "Document version is required"),
        ("page_number", 0, "Page number must be greater than 0"),
        ("page_number", -1, "Page number must be greater than 0"),
        ("chunk_index", -1, "Chunk index must be greater than or equal to 0"),
    ],
)
def test_generate_point_id_rejects_invalid_inputs(
    field: str,
    invalid_value: str | int | None,
    expected_message: str,
    base_input: dict[str, str | int],
) -> None:
    modified_input = base_input | {field: invalid_value}
    with pytest.raises(ValueError, match=expected_message):
        generate_point_id(**modified_input)