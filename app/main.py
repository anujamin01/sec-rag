from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from app.retriever import load_all_chunks, load_all_embeddings, retrieve
from app.generator import generate_answer

# Load chunks and embeddings once at startup
chunks = {}
embeddings = []

@asynccontextmanager
async def lifespan(app: FastAPI):
    global chunks, embeddings
    print("Loading chunks and embeddings from GCS...")
    chunks = load_all_chunks()
    embeddings = load_all_embeddings()
    print(f"Loaded {len(chunks)} chunks and {len(embeddings)} embeddings.")
    yield

app = FastAPI(title="SEC Filing RAG API", lifespan=lifespan)

class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    question: str
    answer: str
    context_chunks: list[str]

@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    context = retrieve(request.question, chunks, embeddings)
    answer = generate_answer(request.question, context)
    return QueryResponse(
        question=request.question,
        answer=answer,
        context_chunks=context
    )

@app.get("/health")
def health():
    return {"status": "ok", "chunks_loaded": len(chunks)}