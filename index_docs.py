import argparse
from rag_config import RAGConfig
from doc_loader import load_documents
from chunker import make_chunks
from project_embeddings import LocalEmbedder, OpenAIEmbedder
from vector_store import FaissVectorStore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc-dir", required=True)
    ap.add_argument("--out-dir", default="vector_db")
    args = ap.parse_args()

    cfg = RAGConfig()

    docs = load_documents(args.doc_dir)
    print(f"Loaded {len(docs)} documents from {args.doc_dir}")

    if not docs:
        print("No supported documents found. Add .txt, .md, or .pdf files to the docs folder.")
        return

    chunks = []
    for doc in docs:
        doc_chunks = make_chunks(doc, cfg.chunk_size, cfg.chunk_overlap)
        print(f"{doc['doc_id']}: {len(doc_chunks)} chunks")
        chunks.extend(doc_chunks)

    print(f"Total chunks: {len(chunks)}")

    if not chunks:
        print("No chunks were created. Check that your documents contain readable text.")
        return

    # Choose embedding backend
    if cfg.embedding_backend == "openai":
        embedder = OpenAIEmbedder(cfg.openai_embed_model)
        print(f"Using OpenAI embeddings: {cfg.openai_embed_model}")
    else:
        embedder = LocalEmbedder(cfg.local_embed_model)
        print(f"Using local embeddings: {cfg.local_embed_model}")

    vectors = embedder.embed([c["text"] for c in chunks])

    print(f"Embedding shape: {vectors.shape}")

    if len(vectors.shape) != 2:
        print("Embeddings are not 2D. Expected shape (num_chunks, embedding_dim).")
        return

    store = FaissVectorStore(vectors.shape[1])
    store.add(vectors, chunks)
    store.save(args.out_dir)

    print(f"Indexed {len(docs)} docs into {len(chunks)} chunks. Saved to {args.out_dir}")


if __name__ == "__main__":
    main()