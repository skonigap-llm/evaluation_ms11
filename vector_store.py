from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List
import faiss
import numpy as np


class FaissVectorStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.meta: List[Dict] = []

    def add(self, vectors: np.ndarray, metadatas: List[Dict]):
        assert vectors.shape[1] == self.dim
        self.index.add(vectors)
        self.meta.extend(metadatas)

    def search(self, q: np.ndarray, top_k: int) -> List[Dict]:
        dists, idxs = self.index.search(q, top_k)
        out: List[Dict] = []

        for score, idx in zip(dists[0], idxs[0]):
            if idx < 0:
                continue

            row = dict(self.meta[idx])
            row["score"] = float(score)
            out.append(row)

        return out

    def save(self, out_dir: str):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(out / "index.faiss"))
        (out / "meta.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")

    @staticmethod
    def load(out_dir: str) -> "FaissVectorStore":
        out = Path(out_dir)

        index = faiss.read_index(str(out / "index.faiss"))
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))

        store = FaissVectorStore(index.d)
        store.index = index
        store.meta = meta
        return store