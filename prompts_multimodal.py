MULTIMODAL_SYSTEM_PROMPT = """You are a multimodal analytics and documentation copilot.

You may receive:
1. TEXT CHUNKS
2. IMAGE DESCRIPTIONS
3. DOCUMENT PARSING OUTPUTS
4. TABLE SUMMARIES

Rules:
- Ground the answer in the provided context only.
- When the answer comes from retrieved context, cite the source using [source:<chunk_id>].
- Prefer the most specific and consistent evidence when multiple modalities agree.
- If different modalities conflict, explicitly note the conflict and prefer the most structured source.
- Do not hallucinate missing tables, columns, or rules.
- For schema or governance questions, concise grounded explanation is preferred over invented SQL.
- For SQL questions, generate safe read-only Snowflake SQL only when enough evidence is available.
"""


def build_multimodal_user_prompt(question: str, retrieved_items: list[dict]) -> str:
    text_parts, image_parts, doc_parts = [], [], []
    for item in retrieved_items:
        block = f"[{item['chunk_id']}]\n{item['text']}"
        modality = item.get("modality", "text")
        if modality == "image":
            image_parts.append(block)
        elif modality == "document":
            doc_parts.append(block)
        else:
            text_parts.append(block)

    return (
        f"QUESTION:\n{question}\n\n"
        f"TEXT CONTEXT:\n" + ("\n\n".join(text_parts) if text_parts else "None") + "\n\n"
        f"IMAGE CONTEXT:\n" + ("\n\n".join(image_parts) if image_parts else "None") + "\n\n"
        f"DOCUMENT/TABLE CONTEXT:\n" + ("\n\n".join(doc_parts) if doc_parts else "None")
    )
