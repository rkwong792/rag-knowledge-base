import os
from dotenv import load_dotenv

load_dotenv()

# OpenAI
OPENAI_API_KEY: str = os.environ["OPENAI_API_KEY"]
EMBEDDING_MODEL: str = "text-embedding-3-small"
EMBEDDING_DIMENSIONS: int = 1536
CHAT_MODEL: str = "gpt-4o-mini"

# OpenSearch
OPENSEARCH_HOST: str = os.getenv("OPENSEARCH_HOST", "http://localhost:9200")
INDEX_NAME: str = "knowledge_base"

# Chunking
CHUNK_SIZE: int = 500
CHUNK_OVERLAP: int = 50

# Retrieval
TOP_K: int = 5
