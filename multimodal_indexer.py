from __future__ import annotations
import argparse
from pathlib import Path
from multimodal_config import MultimodalConfig
from document_parser import parse_document
from image_understanding import describe_image
from multimodal_store import MultimodalFaissStore
from project_embeddings import OpenAIEmbedder, LocalEmbedder

def build_embedder(cfg: MultimodalConfig):
    if cfg.embedding_backend == "openai":
        return OpenAIEmbedder(cfg.openai_embed_model)
    return LocalEmbedder(cfg.local_embed_model)

def index_documents(docs_dir: Path, cfg: MultimodalConfig) -> list[dict]:
    items = []
    for path in sorted(docs_dir.glob("*")):
        if path.suffix.lower() not in {".pdf", ".md", ".txt"}:
            continue
        items.extend(parse_document(path, chunk_size=cfg.chunk_size, overlap=cfg.chunk_overlap))
    return items

def index_images(images_dir: Path, cfg: MultimodalConfig) -> list[dict]:
    items, idx = [], 0
    for path in sorted(images_dir.glob("*")):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            continue
        desc = describe_image(path, backend=cfg.vision_backend, model=cfg.vision_model)
        items.append({
            "chunk_id": f"{path.name}::chunk{idx}",
            "doc_id": path.name,
            "modality": "image",
            "text": desc,
            "source_type": "image"
        })
        idx += 1
    return items

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs-dir", default="docs")
    ap.add_argument("--images-dir", default="images")
    ap.add_argument("--out-dir", default="multimodal_vector_db")
    args = ap.parse_args()

    cfg = MultimodalConfig()
    embedder = build_embedder(cfg)

    items = []
    docs_dir = Path(args.docs_dir)
    images_dir = Path(args.images_dir)

    if docs_dir.exists():
        items.extend(index_documents(docs_dir, cfg))
    if images_dir.exists():
        items.extend(index_images(images_dir, cfg))

    if not items:
        raise RuntimeError("No multimodal items found. Add docs and/or images.")

    vectors = embedder.embed([x["text"] for x in items])
    store = MultimodalFaissStore(vectors.shape[1])
    store.add(vectors, items)
    store.save(args.out_dir)

    print(f"Indexed {len(items)} multimodal items into {args.out_dir}")

if __name__ == "__main__":
    main()
