from pydantic import BaseModel, Field


class Document(BaseModel):
    document_id: str
    source: str
    page_number: int = Field(ge=1)
    text: str
