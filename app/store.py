"""Vector store.

InMemoryStore is the offline default. In production the same interface maps
to PostgreSQL + pgvector, e.g.:

    CREATE EXTENSION IF NOT EXISTS vector;
    CREATE TABLE chunks (id serial PRIMARY KEY, doc_id text, text text,
                         embedding vector(256));
    -- query: SELECT text FROM chunks ORDER BY embedding <=> $1 LIMIT $2;
"""
import math


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # vectors are L2-normalized


class InMemoryStore:
    def __init__(self, embedder):
        self.embedder = embedder
        self.rows: list[dict] = []

    def add(self, doc_id: str, chunks: list[str]) -> int:
        for ch in chunks:
            self.rows.append({"doc_id": doc_id, "text": ch,
                              "embedding": self.embedder.embed(ch)})
        return len(chunks)

    def search(self, query: str, k: int = 5, min_score: float = 0.0,
               doc_id: str | None = None) -> list[dict]:
        q = self.embedder.embed(query)
        rows = [r for r in self.rows if doc_id is None or r["doc_id"] == doc_id]
        scored = sorted(rows, key=lambda r: -_cosine(q, r["embedding"]))
        results = []
        for r in scored:
            score = _cosine(q, r["embedding"])
            if score < min_score:
                continue
            results.append({"doc_id": r["doc_id"], "text": r["text"],
                            "score": round(score, 4)})
            if len(results) >= k:
                break
        return results

    def search_mmr(self, query: str, k: int = 5, lambda_mult: float = 0.5,
                   min_score: float = 0.0,
                   doc_id: str | None = None) -> list[dict]:
        """Maximal Marginal Relevance search: relevant *and* diverse hits.

        Plain top-k search often returns near-duplicate chunks of the same
        passage. MMR picks each next chunk by trading relevance to the query
        against similarity to chunks already chosen:

            score = lambda_mult * relevance
                    - (1 - lambda_mult) * max_similarity_to_selected

        ``lambda_mult=1`` is pure relevance (same order as ``search``);
        ``lambda_mult=0`` maximises diversity after the first pick. Each
        result carries its ``mmr_score`` alongside the cosine ``score``.
        """
        if k < 1:
            raise ValueError("k must be at least 1")
        if not 0.0 <= lambda_mult <= 1.0:
            raise ValueError("lambda_mult must be between 0 and 1")
        q = self.embedder.embed(query)
        candidates = []
        for r in self.rows:
            if doc_id is not None and r["doc_id"] != doc_id:
                continue
            relevance = _cosine(q, r["embedding"])
            if relevance >= min_score:
                candidates.append((relevance, r))
        selected: list[tuple[float, float, dict]] = []
        while candidates and len(selected) < k:
            best = None
            for relevance, r in candidates:
                redundancy = max((_cosine(r["embedding"], s[2]["embedding"])
                                  for s in selected), default=0.0)
                mmr = lambda_mult * relevance - (1 - lambda_mult) * redundancy
                if best is None or mmr > best[0]:
                    best = (mmr, relevance, r)
            selected.append(best)
            candidates = [(rel, r) for rel, r in candidates if r is not best[2]]
        return [{"doc_id": r["doc_id"], "text": r["text"],
                 "score": round(relevance, 4), "mmr_score": round(mmr, 4)}
                for mmr, relevance, r in selected]

    def build_context(self, query: str, k: int = 5, min_score: float = 0.0,
                      doc_id: str | None = None, max_chars: int = 2000) -> dict:
        """Assemble search hits into a cited context block for an LLM prompt.

        Only whole chunks that fit within ``max_chars`` are included, in
        relevance order, so the prompt never ends mid-sentence. Each chunk
        gets a ``[n]`` citation marker matching the returned sources list.
        """
        if max_chars < 1:
            raise ValueError("max_chars must be at least 1")
        blocks, sources, truncated = [], [], False
        for hit in self.search(query, k, min_score, doc_id):
            marker = len(sources) + 1
            block = f"[{marker}] ({hit['doc_id']}) {hit['text']}"
            joined = "\n\n".join(blocks + [block])
            if len(joined) > max_chars:
                truncated = True
                continue
            blocks.append(block)
            sources.append({"citation": marker, "doc_id": hit["doc_id"],
                            "score": hit["score"]})
        return {"query": query, "context": "\n\n".join(blocks),
                "sources": sources, "chunks_used": len(sources),
                "truncated": truncated}

    def stats(self) -> dict:
        docs = self.list_documents()
        total_chunks = len(self.rows)
        total_docs = len(docs)
        return {
            "total_documents": total_docs,
            "total_chunks": total_chunks,
            "avg_chunks_per_document": round(total_chunks / total_docs, 2) if total_docs else 0.0,
            "documents": docs,
        }

    def chunks_for(self, doc_id: str) -> list[dict]:
        return [{"index": i, "text": r["text"]}
                for i, r in enumerate(r for r in self.rows if r["doc_id"] == doc_id)]

    def list_documents(self) -> list[dict]:
        counts: dict[str, int] = {}
        for r in self.rows:
            counts[r["doc_id"]] = counts.get(r["doc_id"], 0) + 1
        return [{"doc_id": doc_id, "chunks": n}
                for doc_id, n in sorted(counts.items())]

    def delete(self, doc_id: str) -> int:
        before = len(self.rows)
        self.rows = [r for r in self.rows if r["doc_id"] != doc_id]
        return before - len(self.rows)
