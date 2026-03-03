"""
Query pipeline: embed question → kNN search → LLM answer + citations.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage
from opensearchpy import OpenSearch

from src.config import (
    CHAT_MODEL,
    EMBEDDING_MODEL,
    INDEX_NAME,
    OPENSEARCH_HOST,
    OPENAI_API_KEY,
    TOP_K,
)

# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class Source:
    file: str
    score: float
    preview: str  # first ~200 chars of the chunk


@dataclass
class QueryResult:
    answer: str
    sources: list[Source] = field(default_factory=list)


# ---------------------------------------------------------------------------
# OpenSearch helpers
# ---------------------------------------------------------------------------

def get_client() -> OpenSearch:
    return OpenSearch(hosts=[OPENSEARCH_HOST], use_ssl=False, verify_certs=False)


def _build_knn_query(
    vector: list[float],
    k: int,
    filter_source: str | None,
    filter_tag: str | None,
) -> dict:
    knn_clause: dict = {"vector": vector, "k": k}

    filters = []
    if filter_source:
        filters.append({"term": {"source": filter_source}})
    if filter_tag:
        filters.append({"term": {"tags": filter_tag.lower()}})

    query: dict = {"knn": {"embedding": knn_clause}}

    if filters:
        query = {
            "bool": {
                "must": [{"knn": {"embedding": knn_clause}}],
                "filter": filters,
            }
        }

    return {"size": k, "query": query}


def vector_search(
    vector: list[float],
    client: OpenSearch,
    k: int = TOP_K,
    filter_source: str | None = None,
    filter_tag: str | None = None,
) -> list[dict]:
    body = _build_knn_query(vector, k, filter_source, filter_tag)
    response = client.search(index=INDEX_NAME, body=body)
    hits = response["hits"]["hits"]
    return hits


# ---------------------------------------------------------------------------
# LLM answer generation
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a helpful assistant answering questions from a personal knowledge base.
Use ONLY the context chunks provided. If the answer is not in the context, say so.
Always cite the source file name when referencing information.
"""


def _build_context_block(hits: list[dict]) -> str:
    parts = []
    for i, hit in enumerate(hits, 1):
        src = hit["_source"]
        score = round(hit["_score"], 4)
        parts.append(
            f"[{i}] Source: {src['source']} (score: {score})\n{src['text']}"
        )
    return "\n\n---\n\n".join(parts)


def generate_answer(question: str, hits: list[dict]) -> str:
    context = _build_context_block(hits)
    llm = ChatOpenAI(model=CHAT_MODEL, openai_api_key=OPENAI_API_KEY, temperature=0)
    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(
            content=f"Context:\n\n{context}\n\nQuestion: {question}"
        ),
    ]
    response = llm.invoke(messages)
    return response.content


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_query(
    question: str,
    k: int = TOP_K,
    filter_source: str | None = None,
    filter_tag: str | None = None,
) -> QueryResult:
    client = get_client()
    embedder = OpenAIEmbeddings(model=EMBEDDING_MODEL, openai_api_key=OPENAI_API_KEY)

    vector = embedder.embed_query(question)
    hits = vector_search(vector, client, k=k, filter_source=filter_source, filter_tag=filter_tag)

    if not hits:
        return QueryResult(
            answer="No relevant documents found. Have you run `python cli.py ingest` first?",
            sources=[],
        )

    answer = generate_answer(question, hits)

    sources = [
        Source(
            file=h["_source"]["source"],
            score=round(h["_score"], 4),
            preview=h["_source"]["text"][:200].replace("\n", " "),
        )
        for h in hits
    ]

    return QueryResult(answer=answer, sources=sources)
