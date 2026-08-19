"""Retrieve top-k relevant chunks for a query, with a simple lexical
reranking pass on top of vector similarity (cheap, no extra API call)."""
import logging

import chromadb
from openai import OpenAI

from .ingest import embed_texts

logger = logging.getLogger("rag_support.retriever")


class Retriever:
    def __init__(
        self,
        client: OpenAI,
        embedding_model: str,
        persist_dir: str = "chroma_db",
        collection_name: str = "support_kb",
    ):
        self.client = client
        self.embedding_model = embedding_model
        self.chroma_client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.chroma_client.get_or_create_collection(collection_name)

        if self.collection.count() == 0:
            logger.warning(
                "Collection %r is empty — run `python -m src.ingest` before querying.",
                collection_name,
            )

    def retrieve(self, query: str, k: int = 4) -> list[dict]:
        if not query or not query.strip():
            raise ValueError("query must be a non-empty string")

        query_embedding = embed_texts(self.client, [query], self.embedding_model)[0]
        results = self.collection.query(query_embeddings=[query_embedding], n_results=k)

        hits = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]
        for doc, meta, dist in zip(docs, metas, dists):
            # Chroma returns L2 distance; convert to a rough 0-1 similarity score.
            similarity = 1 / (1 + dist)
            hits.append({"text": doc, "source": meta.get("source", "unknown"), "score": similarity})

        # Lightweight rerank: boost chunks that lexically overlap with the query.
        query_terms = set(query.lower().split())
        for h in hits:
            overlap = len(query_terms & set(h["text"].lower().split()))
            h["score"] += 0.02 * overlap
        hits.sort(key=lambda h: h["score"], reverse=True)

        logger.debug("Retrieved %d hit(s) for query %r (top score=%.3f)",
                     len(hits), query, hits[0]["score"] if hits else 0.0)
        return hits
