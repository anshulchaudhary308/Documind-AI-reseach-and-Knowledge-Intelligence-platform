"""FastAPI backend."""
import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app import config
from app.ingestion import SUPPORTED_EXTENSIONS, chunk_document, file_hash
from app.llm import LLM
from app.rag import RAGService
from app.vectorstore import VectorStore

app = FastAPI(title="Research & Knowledge Intelligence Platform", version="1.0.0")
store = VectorStore()
rag = RAGService(store, LLM())


class AskRequest(BaseModel):
    question: str
    doc_ids: list[str] | None = None
    top_k: int = Field(6, ge=1, le=20)
    use_expansion: bool = True
    use_rerank: bool = True


class SummarizeRequest(BaseModel):
    doc_id: str


class CompareRequest(BaseModel):
    question: str
    doc_ids: list[str] = Field(..., min_length=2)


class ReportRequest(BaseModel):
    topic: str
    doc_ids: list[str] | None = None


class GapRequest(BaseModel):
    question: str
    doc_ids: list[str] | None = None


@app.get("/health")
def health():
    return {"status": "ok", "documents": len(store.list_documents())}


@app.post("/documents")
async def upload_documents(files: list[UploadFile] = File(...)):
    results = []
    for f in files:
        ext = Path(f.filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            results.append({"filename": f.filename, "status": "error",
                            "detail": f"Unsupported type {ext}"})
            continue
        tmp = config.UPLOAD_DIR / f"_tmp_{Path(f.filename).name}"
        with tmp.open("wb") as out:
            shutil.copyfileobj(f.file, out)
        try:
            doc_id = file_hash(tmp)
            dest = config.UPLOAD_DIR / f"{doc_id}{ext}"
            tmp.replace(dest)
            chunks = chunk_document(dest, doc_id, Path(f.filename).name)
            if not chunks:
                results.append({"filename": f.filename, "status": "error",
                                "detail": "No extractable text (scanned PDF? OCR needed)."})
                continue
            store.add_chunks(chunks)
            results.append({"filename": f.filename, "status": "indexed",
                            "doc_id": doc_id, "chunks": len(chunks)})
        except Exception as e:  # noqa: BLE001
            tmp.unlink(missing_ok=True)
            results.append({"filename": f.filename, "status": "error", "detail": str(e)})
    return {"results": results}


@app.get("/documents")
def list_documents():
    return {"documents": store.list_documents()}


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str):
    store.delete_document(doc_id)
    for p in config.UPLOAD_DIR.glob(f"{doc_id}.*"):
        p.unlink(missing_ok=True)
    return {"deleted": doc_id}


def _run(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except ValueError as e:
        raise HTTPException(404, str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"{type(e).__name__}: {e}")


@app.post("/ask")
def ask(req: AskRequest):
    return _run(rag.ask, req.question, req.doc_ids, req.top_k,
                req.use_expansion, req.use_rerank)


@app.post("/summarize")
def summarize(req: SummarizeRequest):
    return _run(rag.summarize, req.doc_id)


@app.post("/compare")
def compare(req: CompareRequest):
    return _run(rag.compare, req.question, req.doc_ids)


@app.post("/report")
def report(req: ReportRequest):
    return _run(rag.report, req.topic, req.doc_ids)


@app.post("/research-gaps")
def research_gaps(req: GapRequest):
    return _run(rag.research_gaps, req.question, req.doc_ids)
