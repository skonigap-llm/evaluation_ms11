from typing import Dict, List


def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    text = text.strip()
    if not text:
        return []

    chunks: List[str] = []
    start = 0

    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(text[start:end])

        if end >= len(text):
            break

        start = max(0, end - overlap)

    return chunks


def make_chunks(doc: Dict, chunk_size: int, overlap: int) -> List[Dict]:
    chunks = chunk_text(doc["text"], chunk_size, overlap)
    out: List[Dict] = []

    for idx, ch in enumerate(chunks):
        out.append(
            {
                "chunk_id": f"{doc['doc_id']}::chunk{idx}",
                "doc_id": doc["doc_id"],
                "text": ch,
            }
        )

    return out