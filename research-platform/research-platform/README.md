# AI Research & Knowledge Intelligence Platform

Upload PDFs, DOCX and text files, then ask complex questions and get **cited answers with page numbers**.
Goes beyond a "PDF chatbot": hybrid retrieval, reranking, query expansion, cross-document comparison,
report generation, and an agent that identifies gaps and suggests further research.

## Architecture

```
Upload → parse (pypdf / python-docx) → page-aware chunking → BGE embeddings → ChromaDB
                                                                        │
Question → query expansion (LLM) ─┬─ dense search (Chroma, cosine)      │
                                  └─ keyword search (BM25)  ◄───────────┘
                                         │  Reciprocal Rank Fusion
                                         ▼
                               cross-encoder reranker → top-k
                                         ▼
                  LLM (Groq / Gemini) → answer with [n] citations → filename + page
```

| Layer | Tech |
|---|---|
| Backend API | FastAPI |
| Frontend | Streamlit |
| Vector DB | ChromaDB (persistent) |
| Embeddings | `BAAI/bge-small-en-v1.5` (Hugging Face, runs locally) |
| Sparse retrieval | BM25 (`rank-bm25`) |
| Fusion / rerank | Reciprocal Rank Fusion + `ms-marco-MiniLM` cross-encoder |
| LLM | Groq (Llama 3.3 70B) or Gemini, switchable via `.env` |
| Chunking | LangChain text splitters |
| Evaluation | RAGAS + custom retrieval ablation (Hit@k, MRR) |
| Deployment | Docker / docker-compose |

## Features
- Multi-file upload (PDF, DOCX, TXT, MD) with content-hash de-duplication
- Semantic + keyword hybrid search, RRF fusion, cross-encoder reranking, LLM query expansion (each toggleable in the UI)
- RAG Q&A with inline citations `[1]` mapped to filename, page number and snippet
- Map-reduce summarization of long papers (Objective / Method / Findings / Limitations / Conclusion)
- Multi-document comparison (table, agreements, contradictions)
- Auto-planned research reports with per-section sources
- Research-gap agent: draft → self-critique → targeted re-retrieval → revise → list remaining gaps + next research steps

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # add GROQ_API_KEY (free at console.groq.com) or GEMINI_API_KEY
uvicorn app.main:app --reload                         # terminal 1 → http://localhost:8000/docs
streamlit run frontend/streamlit_app.py               # terminal 2 → http://localhost:8501
pytest                                                # unit tests
```

Docker: `docker compose up --build` (UI on :8501, API on :8000).

## Evaluation (do this before putting numbers on your CV)
1. Index 3–5 documents you know well.
2. Write 20–30 questions in `evaluation/dataset.json` (`question`, `answer_contains`, `ground_truth`).
3. `python -m evaluation.retrieval_ablation` → compares BM25 vs dense vs hybrid vs hybrid+rerank+expansion.
4. `pip install -r requirements-eval.txt && python -m evaluation.ragas_eval` → faithfulness, answer relevancy, context precision/recall.

Record **your own measured results** in the table below.

| Retrieval mode | Hit@5 | MRR |
|---|---|---|
| Keyword (BM25) | | |
| Semantic | | |
| Hybrid (RRF) | | |
| Hybrid + rerank | | |
| Hybrid + rerank + expansion | | |

## Known limitations / future work
- Scanned PDFs need OCR (e.g. Tesseract) — currently rejected with a clear error
- DOCX/TXT have no real pages, so "page" means a ~3000-character section
- BM25 index is in-memory and rebuilt after uploads (fine for thousands of chunks, not millions → move to Qdrant/Elasticsearch)
- No auth / multi-user isolation yet
