from pathlib import Path
from typing import Dict, List
from pypdf import PdfReader


def load_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def load_pdf_file(path: Path) -> str:
    reader = PdfReader(str(path))
    parts = []
    for page in reader.pages:
        parts.append(page.extract_text() or "")
    return "\n".join(parts)


def load_documents(doc_dir: str) -> List[Dict]:
    root = Path(doc_dir)
    docs: List[Dict] = []

    for p in root.rglob("*"):
        if p.is_dir():
            continue

        suffix = p.suffix.lower()
        if suffix in {".txt", ".md"}:
            text = load_text_file(p)
        elif suffix == ".pdf":
            text = load_pdf_file(p)
        else:
            continue

        docs.append(
            {
                "doc_id": str(p.relative_to(root)),
                "path": str(p),
                "text": text,
            }
        )

    return docs