from dataclasses import dataclass
import os

@dataclass
class MultimodalConfig:
    chunk_size: int = int(os.getenv("MM_CHUNK_SIZE", "350"))
    chunk_overlap: int = int(os.getenv("MM_CHUNK_OVERLAP", "60"))
    top_k: int = int(os.getenv("MM_TOP_K", "4"))
    use_rerank: bool = os.getenv("MM_USE_RERANK", "false").lower() == "true"
    embedding_backend: str = os.getenv("MM_EMBED_BACKEND", "openai")
    openai_embed_model: str = os.getenv("MM_OPENAI_EMBED_MODEL", "text-embedding-3-small")
    local_embed_model: str = os.getenv("MM_LOCAL_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    vision_backend: str = os.getenv("MM_VISION_BACKEND", "openai")
    vision_model: str = os.getenv("MM_VISION_MODEL", "gpt-4o-mini")
    gen_model: str = os.getenv("MM_GEN_MODEL", "gpt-5.2")
