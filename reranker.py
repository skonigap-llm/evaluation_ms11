from typing import Dict, List

class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, docs: List[Dict]) -> List[Dict]:
        pairs = [(query, d["text"]) for d in docs]
        scores = self.model.predict(pairs)

        for d, s in zip(docs, scores):
            d["rerank_score"] = float(s)

        return sorted(
            docs,
            key=lambda x: x.get("rerank_score", x.get("score", 0.0)),
            reverse=True,
        )