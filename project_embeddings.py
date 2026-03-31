import os
from typing import List
import numpy as np


class OpenAIEmbedder:
    def __init__(self, model: str = "text-embedding-3-small"):
        from openai import OpenAI
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = model

    def embed(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.array([], dtype="float32")

        response = self.client.embeddings.create(
            model=self.model,
            input=texts
        )
        vectors = [item.embedding for item in response.data]
        return np.array(vectors, dtype="float32")


class LocalEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.array([], dtype="float32")
        vectors = self.model.encode(texts, convert_to_numpy=True)
        return np.array(vectors, dtype="float32")