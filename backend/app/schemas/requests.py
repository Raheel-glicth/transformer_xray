from pydantic import BaseModel, Field


class ForwardRequest(BaseModel):
    text: str = Field(..., min_length=1)
    temperature: float = Field(1.0, ge=0.05, le=5.0)
    top_k: int = Field(0, ge=0, le=100)
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    head_masks: list[list[float]] | None = None


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1)
    head_masks: list[list[float]] | None = None
