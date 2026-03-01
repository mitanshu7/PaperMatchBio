import os
import re
from datetime import datetime

from pydantic import BaseModel, Field, HttpUrl, field_validator

SEARCH_LIMIT = int(os.getenv("SEARCH_LIMIT"))


# Create a request model
class TextRequest(BaseModel):
    text: str
    filter: str = ""
    search_limit: int = Field(default=SEARCH_LIMIT)


class Entity(BaseModel):
    url: str
    title: str
    abstract: str
    authors: str
    category: str
    month: str
    year: int
    doi: str


class SearchResult(BaseModel):
    doi: str
    distance: int
    entity: Entity


arxiv_url_regex = re.compile(r".+arxiv\.org.+")
current_year = datetime.now().year


# Response model for arxiv papers
class Paper(BaseModel):
    doi: str = Field(min_length=1)
    abstract: str = Field(min_length=1)
