# sec-rag

A production-grade Retrieval-Augmented Generation (RAG) pipeline for querying SEC filings using Google Cloud Platform. Ask natural language questions about financial documents and get grounded, context-aware answers powered by Gemini.

## Architecture

```
PDF Documents (10-K, 10-Q)
        │
        ▼
   [ingest.py]
   Extract → Chunk → Embed (Vertex AI text-embedding-005)
        │
        ▼
Google Cloud Storage
   ├── embeddings/   # JSONL embedding vectors
   └── chunks/       # Raw text chunks (JSON)
        │
        ▼
   [retriever.py]
   Embed query → Cosine similarity → Top-K chunks
        │
        ▼
   [generator.py]
   Context stuffing → Gemini 2.5 Flash → Answer
        │
        ▼
   [main.py]
   FastAPI /query endpoint
```

## Stack

- **Embeddings**: Vertex AI `text-embedding-005`
- **Generation**: Gemini 2.5 Flash via Google Generative AI SDK
- **Storage**: Google Cloud Storage (GCS)
- **API**: FastAPI + Uvicorn
- **PDF Parsing**: pypdf

## Example Queries

**NVIDIA Data Center Revenue**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What were NVIDIAs data center revenues?"}'
```
```json
{
  "question": "What were NVIDIAs data center revenues?",
  "answer": "NVIDIA's data center revenues were:\n* $193,737 million for the year ended Jan 25, 2026\n* $115,186 million for the year ended Jan 26, 2025\n* $47,525 million for the year ended Jan 28, 2024"
}
```

**Apple Q1 2026 Revenue**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What was Apple total revenue in Q1 2026?"}'
```
```json
{
  "question": "What was Apple total revenue in Q1 2026?",
  "answer": "Apple's total net sales for Q1 2026 (three months ended December 27, 2025) were $143,756 million."
}
```

## Setup

### Prerequisites

- Python 3.10+
- Google Cloud project with billing enabled
- Vertex AI API and Cloud Storage API enabled
- Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)

### GCP Setup

```bash
# Authenticate
gcloud auth login
gcloud config set project YOUR_PROJECT_ID
gcloud auth application-default login

# Enable APIs
gcloud services enable aiplatform.googleapis.com
gcloud services enable storage.googleapis.com

# Create GCS bucket
gcloud storage buckets create gs://YOUR_BUCKET_NAME --location=us-central1
```

### Installation

```bash
git clone https://github.com/anujamin01/sec-rag.git
cd sec-rag
pip install -r requirements.txt
```

### Configuration

Update `config.py` with your GCP project details:

```python
PROJECT_ID = "your-gcp-project-id"
REGION = "us-central1"
BUCKET_NAME = "your-bucket-name"
```

Set your Gemini API key:

```bash
export GEMINI_API_KEY="your-api-key"
```

### Ingest Documents

Drop SEC filing PDFs into `data/docs/` then run:

```bash
python -m app.ingest data/docs
```

This will:
1. Extract text from each PDF
2. Chunk into 800-character segments with 100-character overlap
3. Generate embeddings via Vertex AI
4. Upload embeddings and chunks to GCS

### Run the API

```bash
uvicorn app.main:app --reload --port 8000
```

The API loads all embeddings and chunks from GCS into memory at startup.

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/query` | Ask a question about the ingested documents |
| GET | `/health` | Check API status and chunks loaded |

**Query request:**
```json
{
  "question": "What was NVIDIA gross margin in fiscal year 2026?"
}
```

**Query response:**
```json
{
  "question": "What was NVIDIA gross margin in fiscal year 2026?",
  "answer": "...",
  "context_chunks": ["..."]
}
```

## Project Structure

```
sec-rag/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI app and /query endpoint
│   ├── ingest.py        # PDF extraction, chunking, embedding, GCS upload
│   ├── retriever.py     # Query embedding and cosine similarity search
│   └── generator.py     # Gemini prompt construction and generation
├── data/
│   └── docs/            # Place SEC filing PDFs here
├── config.py            # GCP project settings and model config
├── requirements.txt
└── .env.example
```

## Current Corpus

- NVIDIA 10-K (FY2026, ended Jan 25, 2026) — 506 chunks
- Apple 10-Q (Q1 FY2026, ended Dec 27, 2025) — 87 chunks

## Prompt Engineering

The generator uses a **context stuffing** strategy — the top-5 most semantically similar chunks are retrieved and injected into the prompt. The model is instructed to answer only from provided context and explicitly say when information is unavailable, reducing hallucination.