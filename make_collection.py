from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

client = QdrantClient(
    url="https://1496a69c-9ea2-4fca-aaf4-7f09f6cb2e71.us-west-2-0.aws.cloud.qdrant.io:6333",
    api_key="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.JqO8TmilPc9S_SZiABjmZm3xNQH9FIY9EYaI_YIem9o",
)


def ensure_collection(name: str, size: int = 1536):
    try:
        client.get_collection(name)
        return
    except Exception:
        pass
    client.create_collection(
        collection_name=name,
        vectors_config=VectorParams(size=size, distance=Distance.COSINE),
    )


ensure_collection("definition_embeddings", 1536)
ensure_collection("example_embeddings", 1536)
