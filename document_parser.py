from __future__ import annotations
from pathlib import Path
import pdfplumber

def read_text_file(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")

def parse_pdf_text(path: str | Path) -> list[dict]:
    outputs = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            tables = page.extract_tables() or []
            table_summaries = []
            for ti, table in enumerate(tables, start=1):
                rows = [r for r in table if r]
                if rows:
                    header = rows[0]
                    table_summaries.append(f"Table {ti} columns: {', '.join([str(x) for x in header if x])}")
            outputs.append({"page": i, "text": text.strip(), "table_summary": " | ".join(table_summaries).strip()})
    return outputs

def chunk_text(text: str, chunk_size: int = 350, overlap: int = 60) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks, start = [], 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end == len(words):
            break
        start = max(0, end - overlap)
    return chunks

def parse_document(path: str | Path, chunk_size: int = 350, overlap: int = 60) -> list[dict]:
    path = Path(path)
    docs = []
    if path.suffix.lower() in {".md", ".txt"}:
        text = read_text_file(path)
        for i, chunk in enumerate(chunk_text(text, chunk_size, overlap)):
            docs.append({
                "chunk_id": f"{path.name}::chunk{i}",
                "doc_id": path.name,
                "modality": "document",
                "text": chunk,
                "source_type": path.suffix.lower().replace(".", "")
            })
    elif path.suffix.lower() == ".pdf":
        pages = parse_pdf_text(path)
        idx = 0
        for page_obj in pages:
            combined = page_obj["text"]
            if page_obj["table_summary"]:
                combined += f"\n\nExtracted table info: {page_obj['table_summary']}"
            for chunk in chunk_text(combined, chunk_size, overlap):
                docs.append({
                    "chunk_id": f"{path.name}::chunk{idx}",
                    "doc_id": path.name,
                    "modality": "document",
                    "text": chunk,
                    "source_type": "pdf",
                    "page": page_obj["page"]
                })
                idx += 1
    return docs
