"""Load markdown/text docs, chunk them, embed with OpenAI, and store in a
persistent Chroma collection."""
import glob
import logging
import os

import chromadb
from openai import APIError, OpenAI
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger("rag_support.ingest")


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    """Split text into overlapping chunks. overlap must be < chunk_size."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return [c.strip() for c in chunks if c.strip()]


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(APIError),
    reraise=True,
)
def embed_texts(client: OpenAI, texts: list[str], model: str) -> list[list[float]]:
    if not texts:
        return []
    resp = client.embeddings.create(model=model, input=texts)
    return [d.embedding for d in resp.data]


def ingest_docs(
    client: OpenAI,
    embedding_model: str,
    docs_dir: str = "docs",
    persist_dir: str = "chroma_db",
    collection_name: str = "support_kb",
):
    if not os.path.isdir(docs_dir):
        raise FileNotFoundError(f"docs_dir {docs_dir!r} does not exist")

    chroma_client = chromadb.PersistentClient(path=persist_dir)
    collection = chroma_client.get_or_create_collection(collection_name)

    files = sorted(
        glob.glob(os.path.join(docs_dir, "**/*.md"), recursive=True)
        + glob.glob(os.path.join(docs_dir, "**/*.txt"), recursive=True)
    )
    if not files:
        logger.warning("No .md or .txt files found under %s", docs_dir)

    total_chunks = 0
    for path in files:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        chunks = chunk_text(text)
        if not chunks:
            continue
        embeddings = embed_texts(client, chunks, embedding_model)
        ids = [f"{os.path.basename(path)}-{i}" for i in range(len(chunks))]
        metadatas = [{"source": path} for _ in chunks]
        collection.upsert(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
        total_chunks += len(chunks)
        logger.info("Indexed %d chunk(s) from %s", len(chunks), path)

    logger.info("Ingested %d total chunks from %d file(s) into %r", total_chunks, len(files), collection_name)
    return collection


if __name__ == "__main__":
    import sys

    from dotenv import load_dotenv

    from .config import Config, ConfigError
    from .logging_config import setup_logging

    load_dotenv()
    setup_logging()
    try:
        config = Config.load()
    except ConfigError as exc:
        print(f"Configuration error: {exc}")
        sys.exit(1)

    ingest_docs(
        client=OpenAI(api_key=config.openai_api_key),
        embedding_model=config.embedding_model,
        persist_dir=config.persist_dir,
        collection_name=config.collection_name,
    )
