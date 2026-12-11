"""Document parsing and page-aware chunking."""
import hashlib
from pathlib import Path

from docx import Document as DocxDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app import config

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


def file_hash(path: Path) -> str:
    """Stable document id: identical files are de-duplicated automatically."""
    return hashlib.sha1(path.read_bytes()).hexdigest()[:12]


def _paginate(text: str, size: int = 3000) -> list[dict]:
    """DOCX/TXT have no real pages, so we create ~3000-char 'sections'."""
    return [
        {"page": i + 1, "text": text[start:start + size]}
        for i, start in enumerate(range(0, len(text), size))
    ]


def extract_pages(path: Path) -> list[dict]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(str(path))
        return [
            {"page": i + 1, "text": (page.extract_text() or "").strip()}
            for i, page in enumerate(reader.pages)
        ]
    if ext == ".docx":
        doc = DocxDocument(str(path))
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        for table in doc.tables:
            for row in table.rows:
                text += "\n" + " | ".join(c.text.strip() for c in row.cells)
        return _paginate(text)
    if ext in {".txt", ".md"}:
        return _paginate(path.read_text(errors="ignore"))
    raise ValueError(f"Unsupported file type: {ext}")


def chunk_document(path: Path, doc_id: str, filename: str) -> list[dict]:
    """Split each page separately so every chunk keeps its page number."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks, idx = [], 0
    for page in extract_pages(path):
        if not page["text"].strip():
            continue
        for piece in splitter.split_text(page["text"]):
            chunks.append({
                "id": f"{doc_id}-{idx}",
                "text": piece,
                "metadata": {
                    "doc_id": doc_id,
                    "filename": filename,
                    "page": page["page"],
                    "chunk_index": idx,
                },
            })
            idx += 1
    return chunks
