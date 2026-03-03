"""
Ingest pipeline: load docs → chunk → embed → store in OpenSearch kNN index.
"""
from __future__ import annotations

import hashlib
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredMarkdownLoader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from opensearchpy import OpenSearch, helpers

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    INDEX_NAME,
    OPENSEARCH_HOST,
    OPENAI_API_KEY,
)

# ---------------------------------------------------------------------------
# OpenSearch client & index setup
# ---------------------------------------------------------------------------

def get_client() -> OpenSearch:
    return OpenSearch(hosts=[OPENSEARCH_HOST], use_ssl=False, verify_certs=False)


def ensure_index(client: OpenSearch) -> None:
    """Create the kNN index if it does not already exist."""
    if client.indices.exists(index=INDEX_NAME):
        return

    body = {
        "settings": {
            "index": {
                "knn": True,
                "knn.algo_param.ef_search": 100,
            }
        },
        "mappings": {
            "properties": {
                "embedding": {
                    "type": "knn_vector",
                    "dimension": EMBEDDING_DIMENSIONS,
                    "method": {
                        "name": "hnsw",
                        "space_type": "cosinesimil",
                        "engine": "nmslib",
                    },
                },
                "text": {"type": "text"},
                "source": {"type": "keyword"},
                "filetype": {"type": "keyword"},
                "tags": {"type": "keyword"},
                "ingested_at": {"type": "date"},
            }
        },
    }
    client.indices.create(index=INDEX_NAME, body=body)
    print(f"Created index '{INDEX_NAME}'.")


# ---------------------------------------------------------------------------
# Document loading
# ---------------------------------------------------------------------------

def _tags_from_filename(filename: str) -> list[str]:
    """Derive tags from the filename slug (underscore / hyphen separated words)."""
    stem = Path(filename).stem
    return [w.lower() for w in re.split(r"[_\-\s]+", stem) if w]


def load_documents(docs_dir: str | Path) -> Iterator[Document]:
    """Yield LangChain Documents for every supported file under docs_dir."""
    docs_path = Path(docs_dir)
    supported = {".pdf", ".md", ".txt"}

    for filepath in sorted(docs_path.rglob("*")):
        if filepath.suffix.lower() not in supported:
            continue

        try:
            if filepath.suffix.lower() == ".pdf":
                loader = PyPDFLoader(str(filepath))
            elif filepath.suffix.lower() == ".md":
                loader = UnstructuredMarkdownLoader(str(filepath))
            else:
                loader = TextLoader(str(filepath), encoding="utf-8")

            docs = loader.load()
            for doc in docs:
                doc.metadata["source"] = filepath.name
                doc.metadata["filetype"] = filepath.suffix.lstrip(".")
                doc.metadata["tags"] = _tags_from_filename(filepath.name)
                yield doc
        except Exception as exc:
            print(f"  [warn] Could not load {filepath.name}: {exc}")


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )
    return splitter.split_documents(documents)


# ---------------------------------------------------------------------------
# Embedding & indexing
# ---------------------------------------------------------------------------

def _chunk_id(chunk: Document) -> str:
    """Stable ID based on source + start index so re-ingesting is idempotent."""
    key = f"{chunk.metadata.get('source', '')}:{chunk.metadata.get('start_index', 0)}"
    return hashlib.md5(key.encode()).hexdigest()


def embed_and_index(chunks: list[Document], client: OpenSearch) -> int:
    embedder = OpenAIEmbeddings(model=EMBEDDING_MODEL, openai_api_key=OPENAI_API_KEY)

    # Embed in one batch call for efficiency
    texts = [c.page_content for c in chunks]
    vectors = embedder.embed_documents(texts)

    now = datetime.now(timezone.utc).isoformat()

    actions = []
    for chunk, vector in zip(chunks, vectors):
        actions.append(
            {
                "_index": INDEX_NAME,
                "_id": _chunk_id(chunk),
                "_source": {
                    "text": chunk.page_content,
                    "embedding": vector,
                    "source": chunk.metadata.get("source", "unknown"),
                    "filetype": chunk.metadata.get("filetype", ""),
                    "tags": chunk.metadata.get("tags", []),
                    "ingested_at": now,
                },
            }
        )

    success, failed = helpers.bulk(client, actions, raise_on_error=False)
    return success


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_ingest(docs_dir: str | Path = "docs") -> None:
    client = get_client()
    ensure_index(client)

    print(f"Loading documents from '{docs_dir}' …")
    raw_docs = list(load_documents(docs_dir))
    if not raw_docs:
        print("No supported documents found (.pdf, .md, .txt).")
        return

    sources = {d.metadata["source"] for d in raw_docs}
    print(f"  Loaded {len(raw_docs)} page(s) from {len(sources)} file(s).")

    print("Chunking …")
    chunks = chunk_documents(raw_docs)
    print(f"  Created {len(chunks)} chunks.")

    print("Embedding & indexing …")
    indexed = embed_and_index(chunks, client)
    print(f"  Indexed {indexed} chunks into OpenSearch (index: '{INDEX_NAME}').")
    print("Done.")
