from typing import Self

from pydantic import BaseModel, Field, field_validator, model_validator


class Document(BaseModel):
    document_id: str
    source: str
    page_number: int = Field(ge=1)
    text: str


class Chunk(BaseModel):
    chunk_id: str
    document_id: str
    source: str
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)

    @field_validator("text")
    @classmethod
    def validate_text(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Text cannot be empty or whitespace-only")
        return v

    @model_validator(mode="after")
    def validate_offsets(self) -> Self:
        if self.end_char <= self.start_char:
            raise ValueError("End character must be greater than start character")
        if self.end_char - self.start_char != len(self.text):
            raise ValueError("Text length must equal end_char - start_char")
        return self
