# RAG Retrieval Service

A retrieval-augmented generation (RAG) building block: ingest documents,
chunk and embed them, and query them by semantic similarity.

## Features

- **Ingestion + chunking** with configurable size/overlap (`app/chunking.py`)
- **Embeddings** — deterministic local hashing embedder as an offline fallback;
  OpenAI embeddings when `OPENAI_API_KEY` is set (`app/embeddings.py`)
- **Vector search API** — `/ingest`, `/search`, `/ingest-samples`, `/health`
- **Document management** — `GET /documents` lists ingested docs with chunk
  counts, `DELETE /documents/{doc_id}` removes a doc's chunks, and `/search`
  accepts an optional `min_score` to filter out weak matches
- **Filtered search & stats** — `/search` accepts an optional `doc_id` to
  search within a single document, and `GET /stats` returns total documents,
  total chunks, and average chunks per document
- **Chunk inspection** — `GET /documents/{doc_id}/chunks` returns a document's
  chunks in ingest order with indexes (404 for an unknown document), so you
  can verify how a document was split before debugging retrieval results
- **Context assembly** — `POST /context` turns the top search hits into a
  cited context block ready to drop into an LLM prompt: each chunk is marked
  `[n] (doc_id)`, only whole chunks fitting the `max_chars` budget are kept,
  and the response lists the matching sources plus a `truncated` flag
- **Diverse retrieval (MMR)** — `POST /search/mmr` ranks by Maximal Marginal
  Relevance, trading relevance against similarity to chunks already chosen,
  so near-duplicate passages don't crowd out different ones
  (`lambda_mult=1` is pure relevance, `0` maximises diversity)
- **pgvector-ready design** — the store interface maps directly to PostgreSQL +
  pgvector (`embedding <=> query` cosine search; see `app/store.py`)
- **Recall@k evaluation** — `python -m scripts.evaluate_recall`

## Tech stack
Python, FastAPI, Pydantic; optional OpenAI API, PostgreSQL/pgvector.

## Run

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
curl -X POST localhost:8000/ingest-samples
curl -X POST localhost:8000/search -H 'Content-Type: application/json' \
  -d '{"query": "storing vectors in postgres", "k": 3, "min_score": 0.1}'
curl -X POST localhost:8000/context -H 'Content-Type: application/json' \
  -d '{"query": "storing vectors in postgres", "k": 3, "max_chars": 1200}'
curl -X POST localhost:8000/search/mmr -H 'Content-Type: application/json' \
  -d '{"query": "storing vectors in postgres", "k": 3, "lambda_mult": 0.5}'
curl localhost:8000/documents
curl localhost:8000/documents/my-doc/chunks
curl localhost:8000/stats
curl -X POST localhost:8000/search -H 'Content-Type: application/json' \
  -d '{"query": "vectors", "k": 3, "doc_id": "my-doc"}'
curl -X DELETE localhost:8000/documents/my-doc
python -m scripts.evaluate_recall
```

## Tests

```bash
python -m pytest   # fully offline with the local embedder
```

## Project structure

```
app/ (embeddings, chunking, store, main) · data/sample_docs/ · scripts/evaluate_recall.py · tests/test_rag.py
```

MIT License — see LICENSE.
