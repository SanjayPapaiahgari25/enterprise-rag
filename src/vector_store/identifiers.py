from uuid import uuid5, NAMESPACE_URL
import json

def generate_point_id(
    tenant_id: str,
    document_key: str,
    document_version: str,
    page_number: int,
    chunk_index: int,
) -> str:
    if not isinstance(tenant_id, str) or not tenant_id.strip():
        raise ValueError("Tenant ID is required")
    if not isinstance(document_key, str) or not document_key.strip():
        raise ValueError("Document key is required")
    if not isinstance(document_version, str) or not document_version.strip():
        raise ValueError("Document version is required")
    if page_number<1:
        raise ValueError("Page number must be greater than 0")
    if chunk_index<0:
        raise ValueError("Chunk index must be greater than or equal to 0")
    identifier = json.dumps([
        tenant_id,
        document_key,
        document_version,
        page_number,
        chunk_index,
    ])
    return str(uuid5(NAMESPACE_URL, identifier))