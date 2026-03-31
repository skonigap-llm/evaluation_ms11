import argparse
import json
import re
from typing import List, Set

import pandas as pd


SOURCE_PATTERN = re.compile(r"\[source:([^\]]+)\]")


def parse_retrieved_ids(raw) -> Set[str]:
    if raw is None:
        return set()

    if isinstance(raw, float) and pd.isna(raw):
        return set()

    if isinstance(raw, list):
        return set(str(x).strip() for x in raw if str(x).strip())

    text = str(raw).strip()
    if not text:
        return set()

    # Try JSON list first
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return set(str(x).strip() for x in parsed if str(x).strip())
    except Exception:
        pass

    # Fallback: pipe-separated or comma-separated
    if "|" in text:
        return set(x.strip() for x in text.split("|") if x.strip())
    if "," in text:
        return set(x.strip() for x in text.split(",") if x.strip())

    return {text}


def extract_citations(explanation: str) -> List[str]:
    if not isinstance(explanation, str):
        return []
    return SOURCE_PATTERN.findall(explanation)


def main():
    parser = argparse.ArgumentParser(description="Evaluate faithfulness from RAG eval results CSV.")
    parser.add_argument("--eval-results", required=True, help="Path to rag_eval_results.csv")
    parser.add_argument("--out", default="faithfulness_metrics.json", help="Output JSON path")
    args = parser.parse_args()

    df = pd.read_csv(args.eval_results)

    required_cols = {"explanation", "retrieved_chunk_ids"}
    missing = required_cols - set(df.columns)
    if missing:
        result = {
            "evaluated_rows": 0,
            "error": f"Missing required columns: {sorted(missing)}",
            "faithfulness_note": "Your eval CSV must include 'explanation' and 'retrieved_chunk_ids'.",
        }
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(json.dumps(result, indent=2))
        return

    evaluated_rows = 0
    citation_presence = 0
    citation_supported = 0
    uncited_with_retrieval = 0
    rows_with_retrieval = 0

    detailed_rows = []

    for _, row in df.iterrows():
        explanation = row.get("explanation", "")
        retrieved_ids = parse_retrieved_ids(row.get("retrieved_chunk_ids", ""))

        if retrieved_ids:
            rows_with_retrieval += 1

        citations = extract_citations(explanation)
        has_citation = len(citations) > 0
        all_supported = has_citation and all(c in retrieved_ids for c in citations)

        if retrieved_ids or explanation:
            evaluated_rows += 1

        if has_citation:
            citation_presence += 1

        if all_supported:
            citation_supported += 1

        if retrieved_ids and not has_citation:
            uncited_with_retrieval += 1

        detailed_rows.append(
            {
                "example_id": row.get("example_id"),
                "model": row.get("model"),
                "citation_count": len(citations),
                "has_citation": has_citation,
                "all_citations_supported": all_supported,
                "retrieved_count": len(retrieved_ids),
            }
        )

    result = {
        "evaluated_rows": int(evaluated_rows),
        "rows_with_retrieval": int(rows_with_retrieval),
        "citation_presence_rate": citation_presence / max(1, evaluated_rows),
        "citation_support_rate": citation_supported / max(1, evaluated_rows),
        "uncited_with_retrieval_rate": uncited_with_retrieval / max(1, rows_with_retrieval),
        "faithfulness_note": (
            "This is a heuristic faithfulness metric. "
            "It treats source citations in the explanation as evidence of grounding and checks whether "
            "those citations appear in retrieved_chunk_ids. For stronger evaluation, add human review or an LLM judge."
        ),
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()