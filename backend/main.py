# Import required libraries
import os
from datetime import datetime
from functools import cache

import numpy as np
import pydantic_core
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from mixedbread import Mixedbread
from mixedbread.types.rerank_response import Data
from pymilvus import MilvusClient
from backend.schemas import Paper, SearchResult, TextRequest
from backend.utils import call_crossref, extract_doi_from_text

################################################################################
# Configuration

app = FastAPI()

# TODO: MAKE IT SECURE
# Allow frontend to talk to backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or ["http://localhost:5500"] if serving static files
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Get current year
current_year = str(datetime.now().year)

# Import secrets
load_dotenv()

# Connect to Zilliz via Milvus client
ENDPOINT = os.getenv("ENDPOINT")
TOKEN = os.getenv("TOKEN")
milvus_client = MilvusClient(uri=ENDPOINT, token=TOKEN)

# Setup search parameters
COLLECTION_NAME = os.getenv("COLLECTION_NAME")
SEARCH_LIMIT = int(os.getenv("SEARCH_LIMIT"))
RERANK_INPUT_SEARCH_LIMIT = int(os.getenv("RERANK_INPUT_SEARCH_LIMIT"))

# Setup mxbai client
mxbai_api_key = os.getenv("MXBAI_API_KEY")
mxbai = Mixedbread(api_key=mxbai_api_key)

################################################################################


# Function to search paper by DOI
def fetch_paper_by_doi(doi: str) -> Paper:

    # Search for the paper using the Crossref API
    paper_json = call_crossref(doi).get("message")

    # Create the result model (create an instance instead of assigning to the class)
    paper = Paper(doi=paper_json.get("DOI"), abstract=paper_json.get("abstract"))

    return paper


################################################################################


# Function to embed text using https://huggingface.co/mixedbread-ai/mxbai-embed-large-v1
@cache
def embed_text(text: str) -> bytes:
    # Call the MixedBread.ai API to generate the embedding
    result = mxbai.embed(
        model="mixedbread-ai/mxbai-embed-large-v1",
        input=text,
        normalized=True,
        encoding_format="ubinary",
        dimensions=1024,
    )

    # Extract the embedding from the response
    embedding = result.data[0].embedding

    # Convert the embedding to a numpy array of uint8 encoding and then to bytes
    vector_bytes = np.array(embedding, dtype=np.uint8).tobytes()

    return vector_bytes


################################################################################
# Single vector search
def search_by_vector(
    vector: bytes,
    filter: str = "",
    search_limit: int = SEARCH_LIMIT,
) -> list[SearchResult]:
    # Request zilliz for the vector search
    results = milvus_client.search(
        collection_name=COLLECTION_NAME,  # Collection to search in
        data=[vector],  # Vector to search for
        limit=search_limit,  # Max. number of search results to return
        output_fields=[
            "doi",
            "title",
            "abstract",
            "authors",
            "category",
            "month",
            "year",
            "url",
        ],  # Output fields to return
        filter=filter,  # Filter to apply to the search
    )

    search_results = [
        SearchResult.model_validate(search_result) for search_result in results[0]
    ]

    # returns a list of dictionaries with id and distance as keys
    return search_results


################################################################################


# Search the collection using text
@app.post("/search_by_text")
def search_by_text(request: TextRequest) -> list[SearchResult]:
    # Extract objects?
    text = request.text
    filter = request.filter
    search_limit = request.search_limit

    # Embed the text
    embedding = embed_text(text)

    # Send vector for search
    results = search_by_vector(
        vector=embedding,
        filter=filter,
        search_limit=search_limit,
    )

    return results


################################################################################


# Search by known id
# The onus is on the user to make sure the id exists
# Use with similar results feature
@app.get("/search_by_known_id")
def search_by_known_id(
    doi: str,
    filter: str = "",
    search_limit: int = SEARCH_LIMIT,
) -> list[SearchResult]:
    # Get the id which is already in database
    id_in_db = milvus_client.get(collection_name=COLLECTION_NAME, ids=[doi])

    # Get the bytes of a binary vector
    embedding = id_in_db[0]["vector"][0]

    # Run similarity search
    results = search_by_vector(
        vector=embedding,
        filter=filter,
        search_limit=search_limit,
    )

    return results


################################################################################


# Search by id. this will first hit the db to get vector
# else use abstract from site to arxiv
@app.get("/search_by_id")
def search_by_id(
    doi: str,
    filter: str = "",
    search_limit: int = SEARCH_LIMIT,
) -> list[SearchResult]:
    # Search if id is already in database
    id_in_db = milvus_client.get(collection_name=COLLECTION_NAME, ids=[doi])

    # If the id is already in database
    if bool(id_in_db):
        # Get the bytes of a binary vector
        embedding = id_in_db[0]["vector"][0]

    # If the id is not already in database
    else:
        try:
            # Search crossref for paper details
            paper = fetch_paper_by_doi(doi)

        # Return error for missing information in crossref
        # Abstract key was missing in response, and returned None
        except pydantic_core._pydantic_core.ValidationError:
            raise HTTPException(
                status_code=404, detail="Abstract not found in Crossref"
            )

        # Crossref does not have the doi, and hence requests raises for status
        except requests.exceptions.HTTPError:
            raise HTTPException(status_code=404, detail="DOI not found in Crossref")

        # Embed abstract
        embedding = embed_text(paper.abstract)

    results = search_by_vector(
        vector=embedding,
        filter=filter,
        search_limit=search_limit,
    )

    return results


################################################################################


# Simulate a search point which automatically figures out if the search is using
# id or text
@app.post("/search")
def search(request: TextRequest) -> list[SearchResult]:
    text = request.text
    filter = request.filter
    search_limit = request.search_limit

    id_in_text = extract_doi_from_text(text)

    if id_in_text:
        results = search_by_id(
            id_in_text,
            filter,
            search_limit,
        )

    else:
        results = search_by_text(request)

    return results


################################################################################


def prettify_rerank_search_results(rerank_results: list[Data]):
    """
    The reranker has extra fields in response, we only need the data we originally
    inputted. Hence we extract the `input` attribute from the results.
    """
    pretty_data = [search_result.input for search_result in rerank_results]
    return pretty_data


@app.post("/rerank_search_results")
def rerank_search_results(
    query: str,
    documents: list[dict],
    rank_fields: list[str] = ["entity.abstract"],
    top_k: int = SEARCH_LIMIT,
) -> list[SearchResult]:
    """
    Rerank search results using mixedbread's reranker
    """
    response = mxbai.rerank(
        model="mixedbread-ai/mxbai-rerank-large-v2",
        query=query,
        input=documents,
        top_k=top_k,
        rank_fields=rank_fields,
        return_input=True,
    )

    rerank_results = response.data

    return prettify_rerank_search_results(rerank_results)


################################################################################


def serialise_for_reranker(search_results: list[SearchResult]) -> list[dict]:
    """
    Function to create a list of dicts from the search results as sending the
    Pydantic model alone results in loss of information from Mixedbread's side.
    """
    serialised_search_results = [
        search_result.model_dump() for search_result in search_results
    ]
    return serialised_search_results


def compose_reranking_query(text: str) -> str:
    id_in_text = extract_doi_from_text(text)

    if id_in_text:
        # Search if id is already in database
        id_in_db = milvus_client.get(collection_name=COLLECTION_NAME, ids=[id_in_text])
        print("Printing id_in_db:")
        print(id_in_db)

        # If the id is already in database
        if bool(id_in_db):
            # Get the abstract from db itself
            abstract = id_in_db[0]["abstract"]

            return abstract
        # If the id is not already in database
        else:
            try:
                # Search crossref for paper details
                paper = fetch_paper_by_doi(id_in_text)

            # Return error for missing information in crossref
            # Abstract key was missing in response, and returned None
            except pydantic_core._pydantic_core.ValidationError:
                raise HTTPException(
                    status_code=404, detail="Abstract not found in Crossref"
                )

            # Crossref does not have the doi, and hence requests raises for status
            except requests.exceptions.HTTPError:
                raise HTTPException(status_code=404, detail="DOI not found in Crossref")

            # And then return the fetched abstract
            return paper.abstract
    # If no arxiv id is found in text, simply return that to the reranker
    else:
        return text


# Rerank the search
@app.post("/reranked_search")
def reranked_search(request: TextRequest) -> list[SearchResult]:
    """
    Function to wrap all the above functions and behave (in request and response)
    same as the search endpoint.
    """

    # Increase the search limit for semantic search
    request.search_limit = RERANK_INPUT_SEARCH_LIMIT

    print(f"Printing request: {request}")

    # Perform regular semantic search
    search_results = search(request)

    # Extract user query from request
    # We can't return plain text, as the user can also
    # search using the arXiv ID.
    query = compose_reranking_query(request.text)
    print(f"Printing query: {query}")

    # Rerank the search results
    reranked_search_results = rerank_search_results(
        query,
        serialise_for_reranker(search_results),
    )

    return reranked_search_results
