from __future__ import annotations
from multimodal_config import MultimodalConfig
from multimodal_store import MultimodalFaissStore
from project_embeddings import OpenAIEmbedder, LocalEmbedder

class MultimodalRetriever:
    def __init__(self, vector_db: str):
        self.cfg = MultimodalConfig()
        self.store = MultimodalFaissStore.load(vector_db)
        if self.cfg.embedding_backend == "openai":
            self.embedder = OpenAIEmbedder(self.cfg.openai_embed_model)
        else:
            self.embedder = LocalEmbedder(self.cfg.local_embed_model)

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict]:
        qv = self.embedder.embed([query])
        return self.store.search(qv, top_k=top_k or self.cfg.top_k)
