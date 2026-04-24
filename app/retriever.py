import json
from google.cloud import storage
import vertexai
from vertexai.language_models import TextEmbeddingModel
from config import PROJECT_ID, REGION, BUCKET_NAME, EMBEDDING_MODEL, TOP_K

vertexai.init(project=PROJECT_ID, location=REGION)

def load_all_chunks() -> dict[str, str]:
    """Load all chunk text maps from GCS into memory."""
    client = storage.Client(project=PROJECT_ID)
    bucket = client.bucket(BUCKET_NAME)
    chunks = {}
    for blob in bucket.list_blobs(prefix="chunks/"):
        content = blob.download_as_text()
        chunks.update(json.loads(content))
    return chunks

def load_all_embeddings() -> list[dict]:
    """Load all embeddings from GCS into memory."""
    client = storage.Client(project=PROJECT_ID)
    bucket = client.bucket(BUCKET_NAME)
    records = []
    for blob in bucket.list_blobs(prefix="embeddings/"):
        for line in blob.download_as_text().strip().split("\n"):
            if line:
                records.append(json.loads(line))
    return records

def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x ** 2 for x in a) ** 0.5
    norm_b = sum(x ** 2 for x in b) ** 0.5
    return dot / (norm_a * norm_b + 1e-9)

def retrieve(query: str, chunks: dict, embeddings: list[dict]) -> list[str]:
    model = TextEmbeddingModel.from_pretrained(EMBEDDING_MODEL)
    query_embedding = model.get_embeddings([query])[0].values
    scored = [
        (cosine_similarity(query_embedding, r["embedding"]), r["id"])
        for r in embeddings
    ]
    scored.sort(reverse=True)
    top_ids = [id_ for _, id_ in scored[:TOP_K]]
    return [chunks[id_] for id_ in top_ids if id_ in chunks]