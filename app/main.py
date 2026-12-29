import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .chunking import chunk_text
from .embeddings import default_embedder
from .store import InMemoryStore

app = FastAPI(title="RAG Retrieval Service")
store = InMemoryStore(default_embedder())


class IngestRequest(BaseModel):
    doc_id: str
    text: str


class SearchRequest(BaseModel):
    query: str
    k: int = 5
    min_score: float = 0.0
    doc_id: str | None = None


class ContextRequest(SearchRequest):
    max_chars: int = 2000


class MmrSearchRequest(SearchRequest):
    lambda_mult: float = 0.5


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(store.rows)}


@app.post("/ingest")
def ingest(req: IngestRequest):
    n = store.add(req.doc_id, chunk_text(req.text))
    return {"doc_id": req.doc_id, "chunks_added": n}


@app.post("/search")
def search(req: SearchRequest):
    return {"results": store.search(req.query, req.k, req.min_score, req.doc_id)}


@app.post("/search/mmr")
def search_mmr(req: MmrSearchRequest):
    try:
        results = store.search_mmr(req.query, req.k, req.lambda_mult,
                                   req.min_score, req.doc_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"results": results}


@app.post("/context")
def context(req: ContextRequest):
    try:
        return store.build_context(req.query, req.k, req.min_score,
                                   req.doc_id, req.max_chars)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/stats")
def stats():
    return store.stats()


@app.get("/documents")
def list_documents():
    return {"documents": store.list_documents()}


@app.get("/documents/{doc_id}/chunks")
def document_chunks(doc_id: str):
    chunks = store.chunks_for(doc_id)
    if not chunks:
        raise HTTPException(status_code=404, detail="document not found")
    return {"doc_id": doc_id, "total_chunks": len(chunks), "chunks": chunks}


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str):
    removed = store.delete(doc_id)
    return {"doc_id": doc_id, "chunks_removed": removed}


@app.post("/ingest-samples")
def ingest_samples():
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data", "sample_docs")
    total = 0
    for name in sorted(os.listdir(data_dir)):
        with open(os.path.join(data_dir, name)) as f:
            total += store.add(name, chunk_text(f.read()))
    return {"chunks_added": total}
