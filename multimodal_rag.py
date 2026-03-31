from __future__ import annotations
import argparse
import os
from openai import OpenAI
from multimodal_retriever import MultimodalRetriever
from prompts_multimodal import MULTIMODAL_SYSTEM_PROMPT, build_multimodal_user_prompt

def answer_question(question: str, vector_db: str) -> dict:
    retriever = MultimodalRetriever(vector_db)
    hits = retriever.retrieve(question)
    prompt = build_multimodal_user_prompt(question, hits)

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    response = client.responses.create(
        model=os.getenv("MM_GEN_MODEL", "gpt-5.2"),
        input=[
            {"role": "system", "content": MULTIMODAL_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )

    return {
        "question": question,
        "retrieved_chunk_ids": [x["chunk_id"] for x in hits],
        "retrieved_modalities": [x.get("modality", "text") for x in hits],
        "answer": response.output_text.strip(),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", required=True)
    ap.add_argument("--vector-db", default="multimodal_vector_db")
    args = ap.parse_args()

    result = answer_question(args.question, args.vector_db)
    print(result["answer"])
    print("\nRetrieved:", result["retrieved_chunk_ids"])

if __name__ == "__main__":
    main()
