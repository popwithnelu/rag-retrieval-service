import os

from fastapi.testclient import TestClient

from app.chunking import chunk_text
from app.embeddings import HashingEmbedder
from app.main import app
from app.store import InMemoryStore
from scripts.evaluate_recall import QUERIES, recall_at_k


def test_chunking_overlap_and_empty():
    chunks = chunk_text(" ".join(f"w{i}" for i in range(50)), chunk_size=20, overlap=5)
    assert len(chunks) > 1 and all(len(c.split()) <= 20 for c in chunks)
    assert chunk_text("") == []


def test_embedder_deterministic_and_normalized():
    e = HashingEmbedder(dim=64)
    v1, v2 = e.embed("vector search"), e.embed("vector search")
    assert v1 == v2 and abs(sum(x * x for x in v1) - 1.0) < 1e-6


def test_store_search_ranks_relevant_doc_first():
    store = InMemoryStore(HashingEmbedder())
    store.add("cats", chunk_text("Cats are small domestic animals that sleep a lot."))
    store.add("stocks", chunk_text("Stocks and bonds are financial instruments traded on markets."))
    top = store.search("domestic animals that sleep", k=1)
    assert top[0]["doc_id"] == "cats"


def test_recall_at_k_on_samples():
    store = InMemoryStore(HashingEmbedder())
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data", "sample_docs")
    for name in sorted(os.listdir(data_dir)):
        with open(os.path.join(data_dir, name)) as f:
            store.add(name, chunk_text(f.read()))
    assert recall_at_k(store, QUERIES, 3) == 1.0


def test_store_list_delete_and_min_score():
    store = InMemoryStore(HashingEmbedder())
    store.add("cats", chunk_text("Cats are small domestic animals that sleep a lot."))
    store.add("cats", chunk_text("Cats groom themselves and purr when content."))
    store.add("stocks", chunk_text("Stocks and bonds are financial instruments traded on markets."))
    docs = store.list_documents()
    assert docs == [{"doc_id": "cats", "chunks": 2}, {"doc_id": "stocks", "chunks": 1}]
    # A very high min_score filters out weak/irrelevant matches.
    assert store.search("domestic animals that sleep", k=5, min_score=0.99) == []
    assert store.search("domestic animals that sleep", k=5, min_score=0.0)
    assert store.delete("cats") == 2
    assert store.delete("cats") == 0
    assert store.list_documents() == [{"doc_id": "stocks", "chunks": 1}]


def test_api_documents_list_and_delete():
    client = TestClient(app)
    client.post("/ingest", json={"doc_id": "tmp-doc", "text": "Temporary document about vector databases and embeddings."})
    docs = client.get("/documents").json()["documents"]
    assert any(d["doc_id"] == "tmp-doc" for d in docs)
    removed = client.delete("/documents/tmp-doc").json()
    assert removed["chunks_removed"] >= 1
    docs = client.get("/documents").json()["documents"]
    assert not any(d["doc_id"] == "tmp-doc" for d in docs)


def test_store_doc_filter_and_stats():
    store = InMemoryStore(HashingEmbedder())
    store.add("cats", chunk_text("Cats are small domestic animals that sleep a lot."))
    store.add("stocks", chunk_text("Stocks and bonds are financial instruments traded on markets."))
    # doc_id filter restricts search to a single document.
    filtered = store.search("animals markets instruments", k=5, doc_id="stocks")
    assert filtered and all(r["doc_id"] == "stocks" for r in filtered)
    assert store.search("anything", k=5, doc_id="missing") == []
    stats = store.stats()
    assert stats["total_documents"] == 2
    assert stats["total_chunks"] == 2
    assert stats["avg_chunks_per_document"] == 1.0
    empty = InMemoryStore(HashingEmbedder()).stats()
    assert empty == {"total_documents": 0, "total_chunks": 0,
                     "avg_chunks_per_document": 0.0, "documents": []}


def test_api_stats_and_filtered_search():
    client = TestClient(app)
    client.post("/ingest", json={"doc_id": "stats-doc", "text": "Embeddings turn text into vectors for search."})
    try:
        stats = client.get("/stats").json()
        assert stats["total_documents"] >= 1 and stats["total_chunks"] >= 1
        results = client.post("/search", json={"query": "vectors", "k": 3, "doc_id": "stats-doc"}).json()["results"]
        assert results and all(r["doc_id"] == "stats-doc" for r in results)
    finally:
        client.delete("/documents/stats-doc")


def test_document_chunks_store_and_api():
    store = InMemoryStore(HashingEmbedder())
    store.add("cats", chunk_text("Cats are small domestic animals that sleep a lot."))
    store.add("cats", chunk_text("Cats groom themselves and purr when content."))
    store.add("stocks", chunk_text("Stocks and bonds are financial instruments."))
    chunks = store.chunks_for("cats")
    assert [c["index"] for c in chunks] == [0, 1]
    assert "domestic animals" in chunks[0]["text"]
    assert store.chunks_for("missing") == []
    client = TestClient(app)
    client.post("/ingest", json={"doc_id": "chunks-doc", "text": "Embeddings turn text into vectors for search."})
    try:
        body = client.get("/documents/chunks-doc/chunks").json()
        assert body["doc_id"] == "chunks-doc" and body["total_chunks"] >= 1
        assert body["chunks"][0]["index"] == 0 and "Embeddings" in body["chunks"][0]["text"]
        assert client.get("/documents/no-such-doc/chunks").status_code == 404
    finally:
        client.delete("/documents/chunks-doc")


def test_api_ingest_and_search():
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/ingest", json={"doc_id": "d1", "text": "FastAPI is a Python web framework for building APIs."})
    assert r.json()["chunks_added"] >= 1
    results = client.post("/search", json={"query": "python web framework", "k": 3}).json()["results"]
    assert results and results[0]["doc_id"] == "d1"


def test_build_context_citations_budget_and_api():
    import pytest
    store = InMemoryStore(HashingEmbedder())
    store.add("cats", chunk_text("Cats are small domestic animals that sleep a lot."))
    store.add("stocks", chunk_text("Stocks and bonds are financial instruments traded on markets."))
    built = store.build_context("domestic animals that sleep", k=2)
    assert built["chunks_used"] == 2 and built["truncated"] is False
    assert built["context"].startswith("[1] (cats) ")
    assert [s["citation"] for s in built["sources"]] == [1, 2]
    assert built["sources"][0]["doc_id"] == "cats"
    # A tight budget drops whole chunks rather than cutting text mid-chunk.
    tight = store.build_context("domestic animals", k=2, max_chars=10)
    assert tight == {"query": "domestic animals", "context": "", "sources": [],
                     "chunks_used": 0, "truncated": True}
    with pytest.raises(ValueError):
        store.build_context("cats", max_chars=0)
    client = TestClient(app)
    client.post("/ingest", json={"doc_id": "ctx-doc", "text": "Vector search finds relevant passages for prompts."})
    try:
        body = client.post("/context", json={"query": "relevant passages", "k": 1, "doc_id": "ctx-doc"}).json()
        assert body["chunks_used"] == 1 and body["context"].startswith("[1] (ctx-doc) ")
        assert client.post("/context", json={"query": "x", "max_chars": 0}).status_code == 400
    finally:
        client.delete("/documents/ctx-doc")


def test_search_mmr_diversity_and_api():
    import pytest
    store = InMemoryStore(HashingEmbedder())
    store.add("cats-a", chunk_text("Cats are small domestic animals that sleep a lot."))
    store.add("cats-b", chunk_text("Cats are small domestic animals that sleep all day."))
    store.add("stocks", chunk_text("Stocks and bonds are financial instruments traded on markets."))
    # Pure relevance: the two near-duplicate cat chunks come first.
    relevant = store.search_mmr("domestic animals that sleep", k=3, lambda_mult=1.0)
    assert [r["doc_id"] for r in relevant[:2]] == ["cats-a", "cats-b"]
    assert all("mmr_score" in r for r in relevant)
    # Pure diversity: after the top hit, the dissimilar chunk wins second place.
    diverse = store.search_mmr("domestic animals that sleep", k=3, lambda_mult=0.0)
    assert diverse[0]["doc_id"] == "cats-a"
    assert diverse[1]["doc_id"] == "stocks"
    with pytest.raises(ValueError):
        store.search_mmr("cats", lambda_mult=1.5)
    with pytest.raises(ValueError):
        store.search_mmr("cats", k=0)
    client = TestClient(app)
    client.post("/ingest", json={"doc_id": "mmr-doc", "text": "Diverse retrieval avoids duplicate passages."})
    try:
        body = client.post("/search/mmr", json={"query": "diverse retrieval", "k": 1, "doc_id": "mmr-doc"}).json()
        assert body["results"][0]["doc_id"] == "mmr-doc"
        assert client.post("/search/mmr", json={"query": "x", "lambda_mult": 2}).status_code == 400
    finally:
        client.delete("/documents/mmr-doc")
