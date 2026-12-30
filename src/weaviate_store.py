"""
The same hybrid search, but done by a real vector database (Weaviate).

Why? To check my own search against a tool people really use.
Weaviate gets the same chunks, the same vectors and the same K1 and B,
so any difference comes from the search engine and not from the data.

What it does differently
- It uses HNSW, an index that skips most chunks. Fast with millions of chunks,
  but it can miss a good one. My semantic.py compares with every chunk, so it never does.
- "ranked" works like my RRF. "relative" scales both scores to 0-1 and adds them.

I use Weaviate collection in two ways:
1) Locally by first starting the server with: docker compose up -d:
    uv run python -m src.weaviate_store
2) In the cloud, with WEAVIATE_URL and WEAVIATE_API_KEY in .env:
    uv run --env-file .env python -m src.weaviate_store

The connection first checks for WEAVIATE_URL, and if it's not there, it uses the local server.
"""

import atexit
import os
from functools import cache

import weaviate
from weaviate.classes.config import Configure, DataType, Property, StopwordsPreset
from weaviate.classes.data import DataObject
from weaviate.classes.init import Auth
from weaviate.classes.query import HybridFusion, MetadataQuery
from weaviate.classes.tenants import Tenant

from src import bm25, semantic
from src.encode import encode_question
from src.load import load_chunks
from src.log import get_logger
from src.types import Hit

logger = get_logger(__name__)

NAME = "Chunks"
TENANT = "rag-under-the-hood"  # a room in the collection, so other projects can use the same collection without interfering with us
ALPHA = 0.5  # like my BETA: 0 is only keywords, 1 is only vectors


def connect() -> weaviate.WeaviateClient:
    """Use the cloud if WEAVIATE_URL is set, otherwise the local server."""
    url = os.environ.get("WEAVIATE_URL")
    if url:
        logger.info("using Weaviate in the cloud")
        return weaviate.connect_to_weaviate_cloud(
            cluster_url=url,
            auth_credentials=Auth.api_key(os.environ["WEAVIATE_API_KEY"]),
        )
    logger.info("using the local Weaviate")
    return weaviate.connect_to_local()


def create_collection(client: weaviate.WeaviateClient) -> None:
    """Create the collection that all my projects share. Each project gets its own tenant (room)."""
    client.collections.create(
        NAME,
        properties=[
            Property(name="text", data_type=DataType.TEXT),
            Property(name="chunk_id", data_type=DataType.TEXT, index_searchable=False),  # not for keyword search
        ],
        multi_tenancy_config=Configure.multi_tenancy(enabled=True),
        vector_config=Configure.Vectors.self_provided(),  # we bring our own vectors
        inverted_index_config=Configure.inverted_index(
            bm25_k1=bm25.K1, bm25_b=bm25.B, stopwords_preset=StopwordsPreset.NONE
        ),
    )


@cache  # connect and fill only once per run, it takes a few seconds
def load_collection():
    """Put all chunks into our tenant and return it, ready to search in.

    Why a tenant and not a filter? With a filter, BM25 would also count the words
    of other projects, and that changes the IDF. A tenant has its own word counts."""
    client = connect()
    atexit.register(client.close)  # hang up when the program ends

    if not client.collections.exists(NAME):
        create_collection(client)
    shared = client.collections.get(NAME)

    # Start fresh, so no duplicates. This only empties our own tenant, not the other projects
    shared.tenants.remove([TENANT])
    shared.tenants.create([Tenant(name=TENANT)])
    collection = shared.with_tenant(TENANT)

    ids, vectors = semantic.load_index()
    objects = []
    for chunk, chunk_id, vector in zip(load_chunks(), ids, vectors):
        objects.append(DataObject(properties={"text": chunk.text, "chunk_id": chunk_id}, vector=vector.tolist()))
    result = collection.data.insert_many(objects)
    if result.has_errors:
        raise RuntimeError(f"Weaviate refused {len(result.errors)} chunks")
    logger.info("put %d chunks into tenant %s", len(objects), TENANT)
    return collection


def hybrid_search(query: str, k: int, fusion: HybridFusion) -> list[Hit]:
    response = load_collection().query.hybrid(
        query=query,
        vector=encode_question(query).tolist(),
        alpha=ALPHA,
        fusion_type=fusion,
        limit=k,
        return_metadata=MetadataQuery(score=True),
    )
    hits = []
    for rank, item in enumerate(response.objects, start=1):
        hits.append(Hit(id=item.properties["chunk_id"], score=item.metadata.score, rank=rank))
    return hits


def search_ranked(query: str, k: int) -> list[Hit]:
    return hybrid_search(query, k, HybridFusion.RANKED)


def search_relative(query: str, k: int) -> list[Hit]:
    return hybrid_search(query, k, HybridFusion.RELATIVE_SCORE)


def compare_bm25() -> None:
    """Compare my BM25 with Weaviate's BM25."""
    question = "What is the deadline for submitting the MATB1 certificate?"
    for item in load_collection().query.bm25(query=question, limit=5).objects:
        print("weaviate", item.properties["chunk_id"])
    for hit in bm25.search(question, 5):
        print("mine    ", hit.id)


if __name__ == "__main__":
    question = "What is the deadline for submitting the MATB1 certificate?"
    print(question)
    for hit in search_ranked(question, k=5):
        print(f"{hit.rank}: {hit.id} (score {hit.score:.4f})")
    print("\n\n")    
    compare_bm25()
