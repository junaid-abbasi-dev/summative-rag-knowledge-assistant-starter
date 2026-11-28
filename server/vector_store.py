from typing import Any, List

import chromadb
import requests

from config import Config
from documents import DocumentChunk


def get_chroma_client():
    return chromadb.PersistentClient(path=Config.CHROMA_PATH)


def get_or_create_collection():
    client = get_chroma_client()
    return client.get_or_create_collection(name=Config.COLLECTION_NAME)


def get_embedding(text: str) -> list[float]:
    """Create an embedding for a piece of text using the local model service."""
    response = requests.post(
        f"{Config.OLLAMA_BASE_URL}/api/embed",
        json={
            "model": Config.EMBEDDING_MODEL,
            "input": text,
        },
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["embeddings"][0]


def seed_vector_store(chunks: List[DocumentChunk]) -> int:
    """Add document chunks to the Chroma collection and return how many were stored."""
    if not chunks:
        return 0

    collection = get_or_create_collection()
    ids = []
    documents = []
    metadatas = []
    embeddings = []

    for chunk in chunks:
        ids.append(chunk.id)
        documents.append(chunk.text)
        metadatas.append(
            {
                "source": chunk.source,
                "title": chunk.title,
                "chunk_index": chunk.chunk_index,
            }
        )
        embeddings.append(get_embedding(chunk.text))

    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings,
    )
    return len(chunks)


def retrieve_relevant_chunks(question: str, top_k: int | None = None) -> list[dict[str, Any]]:
    """Return the knowledge-base chunks closest to the user's question."""
    collection = get_or_create_collection()
    limit = top_k if top_k is not None else Config.TOP_K
    query_embedding = get_embedding(question)

    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=limit,
        include=["documents", "metadatas", "distances"],
    )

    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]

    chunks = []
    for text, metadata, distance in zip(documents, metadatas, distances):
        metadata = metadata or {}
        chunks.append(
            {
                "text": text or "",
                "source": metadata.get("source", "unknown"),
                "title": metadata.get("title", "Unknown Source"),
                "chunk_index": metadata.get("chunk_index"),
                "distance": float(distance) if distance is not None else None,
            }
        )

    return chunks
