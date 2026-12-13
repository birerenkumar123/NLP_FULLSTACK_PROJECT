"""Request models validated by FastAPI/Pydantic."""
from pydantic import BaseModel, Field


class TextIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=20000)


class SummarizeIn(TextIn):
    n_sentences: int = Field(3, ge=1, le=10)


class KeywordsIn(TextIn):
    top_k: int = Field(10, ge=1, le=50)


class TopicsIn(BaseModel):
    texts: list[str] = Field(..., min_length=2, max_length=50)
    n_topics: int = Field(2, ge=1, le=10)
    n_words: int = Field(5, ge=1, le=20)


class SimilarityIn(BaseModel):
    text_a: str = Field(..., min_length=1, max_length=20000)
    text_b: str = Field(..., min_length=1, max_length=20000)
