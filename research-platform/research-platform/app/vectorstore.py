"""ChromaDB wrapper with local Hugging Face embeddings."""
import chromadb
from sentence_transformers import SentenceTransformer

from app import config

# BGE models work best with this prefix on *queries* (not on documents).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class VectorStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        self.col = self.client.get_or_create_collection(
            "documents", metadata={"hnsw:space": "cosine"}
        )
        self._embedder = None
        self.version = 0  # bumped on every write; used to invalidate the BM25 cache

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(config.EMBEDDING_MODEL)
        return self._embedder

    def _embed(self, texts: list[str], query: bool = False) -> list[list[float]]:
        if query:
            texts = [QUERY_PREFIX + t for t in texts]
        return self.embedder.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        ).tolist()

    @staticmethod
    def _where(doc_ids: list[str] | None):
        return {"doc_id": {"$in": doc_ids}} if doc_ids else None

    def add_chunks(self, chunks: list[dict]) -> None:
        if not chunks:
            return
        for i in range(0, len(chunks), 64):
            batch = chunks[i:i + 64]
            self.col.upsert(
                ids=[c["id"] for c in batch],
                documents=[c["text"] for c in batch],
                embeddings=self._embed([c["text"] for c in batch]),
                metadatas=[c["metadata"] for c in batch],
            )
        self.version += 1

    def delete_document(self, doc_id: str) -> None:
        self.col.delete(where={"doc_id": doc_id})
        self.version += 1

    def get_all(self, doc_ids: list[str] | None = None) -> list[dict]:
        res = self.col.get(where=self._where(doc_ids), include=["documents", "metadatas"])
        chunks = [
            {"id": i, "text": t, "metadata": m}
            for i, t, m in zip(res["ids"], res["documents"], res["metadatas"])
        ]
        chunks.sort(key=lambda c: (c["metadata"]["doc_id"], c["metadata"]["chunk_index"]))
        return chunks

    def list_documents(self) -> list[dict]:
        docs: dict[str, dict] = {}
        for c in self.get_all():
            m = c["metadata"]
            d = docs.setdefault(
                m["doc_id"], {"doc_id": m["doc_id"], "filename": m["filename"],
                              "chunks": 0, "pages": 0}
            )
            d["chunks"] += 1
            d["pages"] = max(d["pages"], m["page"])
        return list(docs.values())

    def semantic_search(self, query: str, k: int, doc_ids: list[str] | None = None) -> list[dict]:
        total = self.col.count()
        if total == 0:
            return []
        res = self.col.query(
            query_embeddings=self._embed([query], query=True),
            n_results=min(k, total),
            where=self._where(doc_ids),
            include=["documents", "metadatas", "distances"],
        )
        return [
            {"id": i, "text": t, "metadata": m, "score": 1 - d}
            for i, t, m, d in zip(
                res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
            )
        ]
