from __future__ import annotations
import argparse
import json
from pathlib import Path
from difflib import SequenceMatcher
from multimodal_rag import answer_question

def normalize(text: str) -> str:
    return " ".join((text or "").lower().split())

def sim(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize(a), normalize(b)).ratio()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", required=True)
    ap.add_argument("--vector-db", default="multimodal_vector_db")
    ap.add_argument("--out", default="cross_modal_metrics.json")
    args = ap.parse_args()

    rows = [json.loads(line) for line in Path(args.examples).read_text(encoding="utf-8").splitlines() if line.strip()]
    agreement_scores, relevant_hits = [], []

    for ex in rows:
        results = {}
        for modality in ["text", "image", "document"]:
            q = ex["queries"].get(modality)
            if not q:
                continue
            result = answer_question(q, args.vector_db)
            results[modality] = result["answer"]
            relevant_hits.append(1.0 if any(src in " ".join(result["retrieved_chunk_ids"]) for src in ex.get("expected_sources", [])) else 0.0)

        mods = list(results.keys())
        pair_scores = []
        for i in range(len(mods)):
            for j in range(i + 1, len(mods)):
                pair_scores.append(sim(results[mods[i]], results[mods[j]]))
        agreement_scores.append(sum(pair_scores) / len(pair_scores) if pair_scores else 1.0)

    metrics = {
        "evaluated_examples": len(rows),
        "cross_modal_agreement": sum(agreement_scores) / max(1, len(agreement_scores)),
        "expected_source_retrieval_rate": sum(relevant_hits) / max(1, len(relevant_hits)),
        "note": "Agreement uses normalized string similarity across text/image/document answers."
    }

    Path(args.out).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
