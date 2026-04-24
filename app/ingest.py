import os
import json
import uuid
from pypdf import PdfReader
from google.cloud import storage
import vertexai
from vertexai.language_models import TextEmbeddingModel
from config import (
    PROJECT_ID, REGION, BUCKET_NAME,
    EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP
)

vertexai.init(project=PROJECT_ID, location=REGION)

def extract_text_from_pdf(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def embed_chunks(chunks: list[str]) -> list[dict]:
    model = TextEmbeddingModel.from_pretrained(EMBEDDING_MODEL)
    records = []
    # Vertex AI allows up to 250 texts per request
    batch_size = 50
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        embeddings = model.get_embeddings(batch)
        for j, emb in enumerate(embeddings):
            records.append({
                "id": str(uuid.uuid4()),
                "embedding": emb.values,
                "text": batch[j]
            })
        print(f"Embedded chunks {i} to {i+len(batch)}")
    return records

def upload_to_gcs(records: list[dict], source_filename: str):
    client = storage.Client(project=PROJECT_ID)
    bucket = client.bucket(BUCKET_NAME)
    # Upload embeddings JSONL for Vector Search
    jsonl_blob_name = f"embeddings/{source_filename}.jsonl"
    jsonl_content = "\n".join(
        json.dumps({"id": r["id"], "embedding": r["embedding"]})
        for r in records
    )
    bucket.blob(jsonl_blob_name).upload_from_string(jsonl_content)
    print(f"Uploaded embeddings to gs://{BUCKET_NAME}/{jsonl_blob_name}")
    # Upload chunk texts for retrieval
    chunks_blob_name = f"chunks/{source_filename}.json"
    chunks_content = json.dumps(
        {r["id"]: r["text"] for r in records}
    )
    bucket.blob(chunks_blob_name).upload_from_string(chunks_content)
    print(f"Uploaded chunks to gs://{BUCKET_NAME}/{chunks_blob_name}")

def ingest_pdf(pdf_path: str):
    filename = os.path.basename(pdf_path).replace(".pdf", "")
    print(f"Extracting text from {filename}...")
    text = extract_text_from_pdf(pdf_path)
    print(f"Extracted {len(text)} characters. Chunking...")
    chunks = chunk_text(text)
    print(f"Created {len(chunks)} chunks. Embedding...")
    records = embed_chunks(chunks)
    print(f"Uploading to GCS...")
    upload_to_gcs(records, filename)
    print(f"Done ingesting {filename}")

if __name__ == "__main__":
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data/docs"
    for fname in os.listdir(data_dir):
        if fname.endswith(".pdf"):
            ingest_pdf(os.path.join(data_dir, fname))