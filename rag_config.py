from dataclasses import dataclass


@dataclass
class RAGConfig:
    chunk_size: int = 300
    chunk_overlap: int = 50
    top_k: int = 3
    use_rerank: bool = True
    rerank_top_n: int = 6

    # choose: "local" or "openai"
    embedding_backend: str = "openai"

    local_embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    openai_embed_model: str = "text-embedding-3-small"