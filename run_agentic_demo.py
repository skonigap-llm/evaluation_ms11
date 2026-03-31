import os
import sys
import uuid
import argparse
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


def build_embedder(cfg):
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
    parser.add_argument("--question", required=True)
    parser.add_argument("--context", default="")
    parser.add_argument("--vector-db", default="multimodal_vector_db")
    args = parser.parse_args()

    client = build_client()
    retriever = build_retriever(args.vector_db)

    orchestrator = MultiAgentOrchestrator(
        planner=PlannerAgent(),
        executor=ExecutorAgent(),
        verifier=VerifierAgent(),
        retriever=retriever,
        memory=AgentMemory(),
        json_validator=tool_validate_model_json,
        sql_validator=tool_validate_sql,
    )

    state = orchestrator.run(
        session_id=str(uuid.uuid4()),
        query=args.question,
        context=args.context,
        client=client,
        system_prompt=PROMPT_VARIANTS["agentic_multimodal_rag"],
    )

    print("\n=== PLAN ===")
    for s in state.plan:
        print(s)

    print("\n=== STEPS ===")
    for s in state.step_history:
        print(f"{s.step_id}. {s.agent} -> {s.action} -> {s.output_data}")

    print("\n=== FINAL ANSWER ===")
    print(state.final_answer)


if __name__ == "__main__":
    main()