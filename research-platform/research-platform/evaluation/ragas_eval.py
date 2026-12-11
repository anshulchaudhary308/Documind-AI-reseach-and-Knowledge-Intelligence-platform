"""End-to-end RAG evaluation with RAGAS (faithfulness, relevancy, context precision/recall).

Dataset: evaluation/dataset.json with {"question", "ground_truth", "answer_contains"}.
Run:  pip install -r requirements-eval.txt && python -m evaluation.ragas_eval
"""
import json
from pathlib import Path

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import EvaluationDataset, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (Faithfulness, LLMContextPrecisionWithReference,
                           LLMContextRecall, ResponseRelevancy)

from app import config
from app.llm import LLM
from app.rag import RAGService
from app.vectorstore import VectorStore

if __name__ == "__main__":
    data = json.loads(Path("evaluation/dataset.json").read_text())
    store = VectorStore()
    rag = RAGService(store, LLM())

    rows = []
    for item in data:
        chunks = rag.retriever.retrieve(item["question"], k=5)
        res = rag.ask(item["question"], k=5)
        rows.append({
            "user_input": item["question"],
            "retrieved_contexts": [c["text"] for c in chunks],
            "response": res["answer"],
            "reference": item["ground_truth"],
        })

    judge = LangchainLLMWrapper(ChatGroq(model=config.GROQ_MODEL, api_key=config.GROQ_API_KEY))
    emb = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL))
    result = evaluate(
        EvaluationDataset.from_list(rows),
        metrics=[Faithfulness(), ResponseRelevancy(),
                 LLMContextPrecisionWithReference(), LLMContextRecall()],
        llm=judge, embeddings=emb,
    )
    print(result)
    result.to_pandas().to_csv("evaluation/ragas_results.csv", index=False)
