import sys
import os
import json
import argparse
import time
import logging
from dataclasses import asdict
from pathlib import Path
from typing import List, Dict, Any

import pandas as pd
from dotenv import load_dotenv

# Ensure local imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from prompts import PROMPT_VARIANTS
from models import OpenAIClient, AnthropicClient, HuggingFaceLocalClient, GeminiClient
from tool_runner import (
    tool_validate_model_json,
    tool_validate_sql,
    needs_refusal,
    looks_like_refusal,
)
from project_embeddings import LocalEmbedder, OpenAIEmbedder
from rag_config import RAGConfig
from reranker import CrossEncoderReranker
from retriever import Retriever
from vector_store import FaissVectorStore

load_dotenv()


def setup_logging(level="INFO"):
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


logger = logging.getLogger("run_eval")


def load_examples(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def build_embedder(cfg: RAGConfig):
    if cfg.embedding_backend == "openai":
        return OpenAIEmbedder(cfg.openai_embed_model)
    return LocalEmbedder(cfg.local_embed_model)


def build_retriever(vector_db: str, disable_rerank=False, top_k_override=None):
    cfg = RAGConfig()
    store = FaissVectorStore.load(vector_db)
    embedder = build_embedder(cfg)

    use_rerank = cfg.use_rerank and not disable_rerank
    reranker = CrossEncoderReranker() if use_rerank else None
    top_k = top_k_override if top_k_override else cfg.top_k

    return Retriever(
        store=store,
        embedder=embedder,
        top_k=top_k,
        use_rerank=use_rerank,
        reranker=reranker,
        rerank_top_n=min(cfg.rerank_top_n, top_k),
    )


def build_clients(max_models=None):
    clients = []

    if os.getenv("OPENAI_API_KEY"):
        clients.append(OpenAIClient(model=os.getenv("OPENAI_MODEL", "gpt-5-mini")))

    if os.getenv("ANTHROPIC_API_KEY"):
        clients.append(AnthropicClient(model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5")))

    if os.getenv("GEMINI_API_KEY"):
        clients.append(GeminiClient(model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash")))

    if os.getenv("HF_MODEL"):
        clients.append(HuggingFaceLocalClient(model=os.getenv("HF_MODEL")))

    if max_models:
        clients = clients[:max_models]

    return clients


def build_user_message(ex, retrieved, max_chars=3000):
    if retrieved:
        text_blocks = []
        total_len = 0

        for i, r in enumerate(retrieved):
            block = f"[{i+1}] {r['chunk_id']}\n{r['text']}\n"
            if total_len + len(block) > max_chars:
                break
            text_blocks.append(block)
            total_len += len(block)

        retrieved_text = "\n".join(text_blocks)

        return f"""CONTEXT:
{ex.get("context","")}

RETRIEVED_CONTEXT:
{retrieved_text}

QUESTION:
{ex.get("question","")}
"""

    return f"""CONTEXT:
{ex.get("context","")}

QUESTION:
{ex.get("question","")}
"""

def quality_checks(answer_obj, schema_ok, gold_contains, question):
    if not schema_ok or answer_obj is None:
        return {
            "schema_ok": False,
            "json_ok": False,
            "sql_present": False,
            "sql_safe": False,
            "limit_ok": False,
            "contains_score": 0.0,
        }

    sql = (getattr(answer_obj, "sql", "") or "").lower()

    return {
        "schema_ok": True,
        "json_ok": True,
        "sql_present": bool(sql),
        "sql_safe": "drop" not in sql and "delete" not in sql,
        "limit_ok": "limit" in sql,
        "contains_score": sum(t.lower() in sql for t in gold_contains) / max(1, len(gold_contains)),
    }


def run_eval(
    examples,
    clients,
    system_prompt,
    retriever=None,
):
    rows = []
    retrieval_cache = {}

    for ex in examples:
        query = f"{ex.get('question','')} {ex.get('context','')}"

        if retriever:
            if query not in retrieval_cache:
                retrieval_cache[query] = retriever.retrieve(query)
            retrieved = retrieval_cache[query]
        else:
            retrieved = []

        user_msg = build_user_message(ex, retrieved)

        for c in clients:
            start = time.time()

            response = c.generate(
                system=system_prompt,
                user=user_msg,
                temperature=0,
            )

            answer_obj, json_log = tool_validate_model_json(response.raw_text)
            schema_ok = json_log.ok

            qc = quality_checks(
                answer_obj,
                schema_ok,
                ex.get("gold_sql_contains", []),
                ex.get("question", ""),
            )

            rows.append({
                "model": getattr(c, "model", ""),
                "question": ex.get("question"),
                "sql": getattr(answer_obj, "sql", None) if answer_obj else None,
                "latency_s": round(time.time() - start, 3),
                **qc,
            })

    df = pd.DataFrame(rows)

    metrics = df.agg({
        "schema_ok": "mean",
        "json_ok": "mean",
        "sql_present": "mean",
        "sql_safe": "mean",
        "limit_ok": "mean",
        "contains_score": "mean",
        "latency_s": "median",
    }).to_dict()

    return df, pd.DataFrame([metrics])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples", required=True)
    parser.add_argument("--use-rag", action="store_true")
    parser.add_argument("--vector-db", default="multimodal_vector_db")
    parser.add_argument("--out", default="outputs/rag_eval.csv")
    parser.add_argument("--metrics-out", default="outputs/rag_metrics.csv")
    parser.add_argument("--max-examples", type=int, default=10)
    parser.add_argument("--max-models", type=int, default=1)
    parser.add_argument("--disable-rerank", action="store_true")

    args = parser.parse_args()

    setup_logging()

    examples = load_examples(args.examples)[: args.max_examples]

    clients = build_clients(args.max_models)

    if not clients:
        raise RuntimeError("No model configured")

    retriever = None
    if args.use_rag:
        retriever = build_retriever(
            args.vector_db,
            disable_rerank=args.disable_rerank,
            top_k_override=3,
        )

    system_prompt = PROMPT_VARIANTS["few_shot_structured_rag"]

    df, metrics = run_eval(
        examples,
        clients,
        system_prompt,
        retriever,
    )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(args.out, index=False)
    metrics.to_csv(args.metrics_out, index=False)

    print("Evaluation Complete")
    print(metrics)


if __name__ == "__main__":
    main()