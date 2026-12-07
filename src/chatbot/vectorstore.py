"""Qdrant vector store setup (embedded local mode by default, server mode via QDRANT_URL)."""

import atexit
from functools import lru_cache

from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PayloadSchemaType,
    VectorParams,
)

from chatbot.config import Settings, get_settings
from chatbot.models import get_embeddings

SOURCE_KEY = "metadata.source"


@lru_cache
def get_client() -> QdrantClient:
    s = get_settings()
    if s.qdrant_url:
        return QdrantClient(url=s.qdrant_url, api_key=s.qdrant_api_key)
    # Embedded mode: only one process can open this folder at a time.
    s.qdrant_path.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(s.qdrant_path))
    atexit.register(client.close)  # release the folder lock cleanly before interpreter teardown
    return client


def ensure_collection(client: QdrantClient, s: Settings, dim: int) -> None:
    if client.collection_exists(s.collection_name):
        return
    client.create_collection(
        s.collection_name, vectors_config=VectorParams(size=dim, distance=Distance.COSINE)
    )
    if s.qdrant_url:  # payload indexes only matter (and are only supported) on a server
        client.create_payload_index(s.collection_name, SOURCE_KEY, PayloadSchemaType.KEYWORD)


def get_vector_store(create: bool = False) -> QdrantVectorStore:
    s = get_settings()
    client = get_client()
    embeddings = get_embeddings(s)
    if create:
        ensure_collection(client, s, len(embeddings.embed_query("dimension probe")))
    elif not client.collection_exists(s.collection_name):
        raise RuntimeError(
            f"Collection '{s.collection_name}' not found. Run `uv run ingest` first."
        )
    return QdrantVectorStore(client=client, collection_name=s.collection_name, embedding=embeddings)


def delete_source(client: QdrantClient, collection: str, source: str) -> None:
    client.delete(
        collection,
        points_selector=FilterSelector(
            filter=Filter(must=[FieldCondition(key=SOURCE_KEY, match=MatchValue(value=source))])
        ),
    )
