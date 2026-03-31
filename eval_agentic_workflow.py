import os
import sys
import json
import time
import uuid
import argparse
from pathlib import Path
from typing import List, Dict, Any

from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from prompts import PROMPT_VARIANTS
from models import OpenAIClient, AnthropicClient, HuggingFaceLocalClient, GeminiClient
from tool_runner import tool_validate_model_json, tool_validate_sql
from project_embeddings import LocalEmbedder, OpenAIEmbedder
from rag_config import RAGConfig
from reranker import CrossEncoderReranker
from retriever import Retriever
from vector_store import FaissVectorStore

from planner_agent import PlannerAgent
from executor_agent import ExecutorAgent
from verifier_agent import VerifierAgent
from agent_memory import AgentMemory
from multi_agent_orchestrator import MultiAgentOrchestrator

load_dotenv()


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


def build_retriever(vector_db: str):
    cfg = RAGConfig()
    store = FaissVectorStore.load(vector_db)
    embedder = build_embedder(cfg)
    reranker = CrossEncoderReranker() if cfg.use_rerank else None
    return Retriever(
        store=store,
        embedder=embedder,
        top_k=cfg.top_k,
        use_rerank=cfg.use_rerank,
        reranker=reranker,
        rerank_top_n=cfg.rerank_top_n,
    )


def build_client():
    if os.getenv("OPENAI_API_KEY"):
        return OpenAIClient(model=os.getenv("OPENAI_MODEL", "gpt-5-mini"))
    if os.getenv("ANTHROPIC_API_KEY"):
        return AnthropicClient(model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5"))
    if os.getenv("GEMINI_API_KEY"):
        return GeminiClient(model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    if os.getenv("HF_MODEL"):
        return HuggingFaceLocalClient(model=os.getenv("HF_MODEL"))
    raise RuntimeError("No model client configured.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples", required=True)
    parser.add_argument("--vector-db", default="multimodal_vector_db")
    parser.add_argument("--out", default="outputs/agentic_metrics.json")
    parser.add_argument("--prompt-variant", default="agentic_multimodal_rag")
    args = parser.parse_args()

    examples = load_examples(args.examples)
    retriever = build_retriever(args.vector_db)
    client = build_client()

    planner = PlannerAgent()
    executor = ExecutorAgent()
    verifier = VerifierAgent()
    memory = AgentMemory()

    orchestrator = MultiAgentOrchestrator(
        planner=planner,
        executor=executor,
        verifier=verifier,
        retriever=retriever,
        memory=memory,
        json_validator=tool_validate_model_json,
        sql_validator=tool_validate_sql,
        doc_loader=None,
        image_processor=None,
    )

    system_prompt = PROMPT_VARIANTS[args.prompt_variant]

    completed = 0
    plan_match = 0
    verification_pass = 0
    grounded = 0
    total_steps = 0
    rows = []

    for ex in examples:
        t0 = time.time()
        session_id = str(uuid.uuid4())
        state = orchestrator.run(
            session_id=session_id,
            query=ex.get("question", ""),
            context=ex.get("context", ""),
            client=client,
            system_prompt=system_prompt,
        )
        latency = round(time.time() - t0, 3)

        expected_steps = set(ex.get("expected_steps", []))
        actual_steps = set(s.action for s in state.step_history)
        matched = expected_steps.issubset(actual_steps)

        verification = state.tool_outputs.get("verification", {})
        is_verified = bool(verification.get("json_ok")) and bool(verification.get("sql_safe"))
        is_grounded = bool(verification.get("grounded"))

        completed += 1 if state.done else 0
        plan_match += 1 if matched else 0
        verification_pass += 1 if is_verified else 0
        grounded += 1 if is_grounded else 0
        total_steps += len(state.step_history)

        rows.append({
            "id": ex.get("id"),
            "done": state.done,
            "latency_s": latency,
            "expected_steps": list(expected_steps),
            "actual_steps": [s.action for s in state.step_history],
            "plan_match": matched,
            "verification": verification,
            "grounded": is_grounded,
            "step_count": len(state.step_history),
        })

    metrics = {
        "evaluated_examples": len(examples),
        "task_completion_rate": completed / max(1, len(examples)),
        "plan_match_rate": plan_match / max(1, len(examples)),
        "verification_pass_rate": verification_pass / max(1, len(examples)),
        "grounded_answer_rate": grounded / max(1, len(examples)),
        "avg_steps_per_task": total_steps / max(1, len(examples)),
        "details": rows,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()