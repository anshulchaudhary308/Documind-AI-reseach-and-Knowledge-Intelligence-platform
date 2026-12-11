"""Hybrid retrieval: BM25 + dense vectors -> RRF fusion -> cross-encoder rerank,
with optional LLM query expansion."""
import re

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from app import config
from app.llm import LLM
from app.vectorstore import VectorStore

_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def rrf(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


class HybridRetriever:
    def __init__(self, store: VectorStore, llm: LLM | None = None):
        self.store = store
        self.llm = llm
        self._reranker: CrossEncoder | None = None
        self._bm25_cache: dict = {}

    # ---- individual retrievers -------------------------------------------------
    def semantic_search(self, query, k=20, doc_ids=None):
        return self.store.semantic_search(query, k, doc_ids)

    def _bm25(self, doc_ids):
        key = (self.store.version, tuple(sorted(doc_ids or [])))
        if key not in self._bm25_cache:
            self._bm25_cache = {}  # keep only the latest index
            chunks = self.store.get_all(doc_ids)
            index = BM25Okapi([tokenize(c["text"]) for c in chunks]) if chunks else None
            self._bm25_cache[key] = (index, chunks)
        return self._bm25_cache[key]

    def keyword_search(self, query, k=20, doc_ids=None):
        index, chunks = self._bm25(doc_ids)
        if index is None:
            return []
        scores = index.get_scores(tokenize(query))
        ranked = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:k]
        return [{**chunks[i], "score": float(scores[i])} for i in ranked if scores[i] > 0]

    # ---- query expansion -------------------------------------------------------
    def expand_query(self, query: str, n: int = 3) -> list[str]:
        if not self.llm:
            return []
        try:
            out = self.llm.generate_json(
                f"Rewrite this search query into {n} alternative queries that use "
                f"different wording, synonyms or related technical terms, to improve "
                f"document retrieval.\nQuery: {query}\n"
                'Return JSON: {"queries": ["...", "..."]}'
            )
            return [q for q in out.get("queries", []) if isinstance(q, str)][:n]
        except Exception:
            return []  # expansion is best-effort; never break retrieval

    # ---- reranker --------------------------------------------------------------
    @property
    def reranker(self) -> CrossEncoder:
        if self._reranker is None:
            self._reranker = CrossEncoder(config.RERANK_MODEL)
        return self._reranker

    # ---- main entry point ------------------------------------------------------
    def retrieve(self, query: str, k: int = 6, doc_ids: list[str] | None = None,
                 expand: bool = True, rerank: bool = True, fetch_k: int = 20,
                 rerank_pool: int = 25) -> list[dict]:
        queries = [query] + (self.expand_query(query) if expand else [])
        rankings, pool = [], {}
        for q in queries:
            for results in (self.semantic_search(q, fetch_k, doc_ids),
                            self.keyword_search(q, fetch_k, doc_ids)):
                rankings.append([r["id"] for r in results])
                pool.update({r["id"]: r for r in results})

        fused = rrf(rankings)
        ordered = sorted(fused, key=fused.get, reverse=True)[:rerank_pool]
        candidates = [{**pool[i], "score": fused[i]} for i in ordered]

        if rerank and candidates:
            scores = self.reranker.predict([(query, c["text"]) for c in candidates])
            for c, s in zip(candidates, scores):
                c["score"] = float(s)
            candidates.sort(key=lambda c: c["score"], reverse=True)
        return candidates[:k]
