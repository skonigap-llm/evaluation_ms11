from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import faiss

class MultimodalFaissStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatL2(dim)
        self.meta = []

    def add(self, vectors: np.ndarray, items: list[dict]) -> None:
        if vectors.ndim != 2:
            raise ValueError("Vectors must be 2D.")
        self.index.add(vectors.astype("float32"))
        self.meta.extend(items)

    def search(self, query_vec: np.ndarray, top_k: int = 5) -> list[dict]:
        if query_vec.ndim == 1:
            query_vec = query_vec.reshape(1, -1)
        distances, indices = self.index.search(query_vec.astype("float32"), top_k)
        results = []
        for rank, idx in enumerate(indices[0]):
            if idx < 0 or idx >= len(self.meta):
                continue
            item = dict(self.meta[idx])
            item["rank"] = rank + 1
            item["distance"] = float(distances[0][rank])
            results.append(item)
        return results

    def save(self, out_dir: str | Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(out_dir / "index.faiss"))
        (out_dir / "meta.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, in_dir: str | Path) -> "MultimodalFaissStore":
        in_dir = Path(in_dir)
        index = faiss.read_index(str(in_dir / "index.faiss"))
        meta = json.loads((in_dir / "meta.json").read_text(encoding="utf-8"))
        store = cls(index.d)
        store.index = index
        store.meta = meta
        return store
