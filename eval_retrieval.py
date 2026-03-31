import argparse
import json
from typing import Dict, List

from embeddings import LocalEmbedder, OpenAIEmbedder
from rag_config import RAGConfig
from reranker import CrossEncoderReranker
from retriever import Retriever
from vector_store import FaissVectorStore


def load_examples(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def dedupe_keep_order(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def precision_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    rk = dedupe_keep_order(retrieved[:k])
    if not rk:
        return 0.0

    rel = set(relevant)
    hits = sum(1 for x in rk if x in rel)
    return hits / len(rk)


def recall_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    rel = set(relevant)
    if not rel:
        return 0.0

    rk = dedupe_keep_order(retrieved[:k])
    hits = sum(1 for x in rk if x in rel)
    return min(1.0, hits / len(rel))


def reciprocal_rank(retrieved: List[str], relevant: List[str]) -> float:
    rel = set(relevant)
    rk = dedupe_keep_order(retrieved)

    for i, x in enumerate(rk, start=1):
        if x in rel:
            return 1.0 / i
    return 0.0


def main():
  
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", required=True)
    ap.add_argument("--vector-db", default="vector_db")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", default="retrieval_metrics.json")
    args = ap.parse_args()

    cfg = RAGConfig()
    store = FaissVectorStore.load(args.vector_db)

    if cfg.embedding_backend == "openai":
        embedder = OpenAIEmbedder(cfg.openai_embed_model)
    else:
        embedder = LocalEmbedder(cfg.local_embed_model)

    reranker = CrossEncoderReranker() if cfg.use_rerank else None

    retriever = Retriever(
        store,
        embedder,
        top_k=args.k,
        use_rerank=cfg.use_rerank,
        reranker=reranker,
        rerank_top_n=cfg.rerank_top_n,
    )

    examples = load_examples(args.examples)

    p_list, r_list, rr_list = [], [], []
    evaluated = 0

    for ex in examples:
        relevant_chunk_ids = ex.get("relevant_chunk_ids")
        relevant_doc_ids = ex.get("relevant_doc_ids")

        if not relevant_chunk_ids and not relevant_doc_ids:
            continue

        query = f"{ex.get('question', '')}\n{ex.get('context', '')}"
        hits = retriever.retrieve(query)

        if relevant_chunk_ids:
            retrieved_ids = [x["chunk_id"] for x in hits]
            relevant_ids = relevant_chunk_ids
        else:
            retrieved_ids = [x["doc_id"] for x in hits]
            relevant_ids = relevant_doc_ids

        p = precision_at_k(retrieved_ids, relevant_ids, args.k)
        r = recall_at_k(retrieved_ids, relevant_ids, args.k)
        rr = reciprocal_rank(retrieved_ids, relevant_ids)

        p_list.append(p)
        r_list.append(r)
        rr_list.append(rr)
        evaluated += 1

        print(f"Example {ex.get('id')}")
        print("  Query:", ex.get("question"))
        print("  Retrieved:", retrieved_ids)
        print("  Retrieved (deduped):", dedupe_keep_order(retrieved_ids[:args.k]))
        print("  Relevant:", relevant_ids)
        print(f"  p@{args.k}={p:.3f} r@{args.k}={r:.3f} rr={rr:.3f}")
        print()

    result = {
        "evaluated_examples": evaluated,
        f"precision@{args.k}": sum(p_list) / max(1, len(p_list)),
        f"recall@{args.k}": sum(r_list) / max(1, len(r_list)),
        "mrr": sum(rr_list) / max(1, len(rr_list)),
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("Final retrieval metrics:")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()