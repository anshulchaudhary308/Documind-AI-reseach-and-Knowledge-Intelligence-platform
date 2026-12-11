"""Retrieval ablation: keyword vs semantic vs hybrid vs hybrid+rerank+expansion.

Index your documents first (via the UI/API), then fill evaluation/dataset.json:
[{"question": "...", "answer_contains": "a phrase that must appear in a relevant chunk"}]
Run:  python -m evaluation.retrieval_ablation
"""
import json
from pathlib import Path

from app.llm import LLM
from app.retrieval import HybridRetriever
from app.vectorstore import VectorStore

K = 5


def score(results_fn, dataset):
    hits, rr = 0, 0.0
    for item in dataset:
        results = results_fn(item["question"])[:K]
        needle = item["answer_contains"].lower()
        rank = next((i for i, r in enumerate(results, 1) if needle in r["text"].lower()), None)
        if rank:
            hits += 1
            rr += 1 / rank
    n = len(dataset)
    return hits / n, rr / n


if __name__ == "__main__":
    dataset = json.loads(Path("evaluation/dataset.json").read_text())
    store = VectorStore()
    r = HybridRetriever(store, LLM())
    modes = {
        "Keyword (BM25)": lambda q: r.keyword_search(q, K),
        "Semantic (dense)": lambda q: r.semantic_search(q, K),
        "Hybrid (RRF)": lambda q: r.retrieve(q, K, expand=False, rerank=False),
        "Hybrid + rerank": lambda q: r.retrieve(q, K, expand=False, rerank=True),
        "Hybrid + rerank + expansion": lambda q: r.retrieve(q, K, expand=True, rerank=True),
    }
    print(f"{'Mode':32s} Hit@{K}   MRR")
    for name, fn in modes.items():
        hit, mrr = score(fn, dataset)
        print(f"{name:32s} {hit:.3f}   {mrr:.3f}")
