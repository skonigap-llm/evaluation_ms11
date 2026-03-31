class ExecutorAgent:
    """
    Runs the main reasoning step with retrieved/tool evidence.
    """

    def execute_reasoning(self, state, client, system_prompt: str):
        evidence_parts = []

        if state.tool_outputs.get("parsed_documents"):
            evidence_parts.append("PARSED_DOCUMENTS:\n" + str(state.tool_outputs["parsed_documents"]))

        if state.tool_outputs.get("image_analysis"):
            evidence_parts.append("IMAGE_ANALYSIS:\n" + str(state.tool_outputs["image_analysis"]))

        if state.retrieved_items:
            retrieved_text = []
            for i, item in enumerate(state.retrieved_items[:5], start=1):
                chunk_id = item.get("chunk_id", f"chunk_{i}")
                text = item.get("text", "")
                retrieved_text.append(f"[{i}] {chunk_id}\n{text}")
            evidence_parts.append("RETRIEVED_EVIDENCE:\n" + "\n\n".join(retrieved_text))

        evidence_block = "\n\n".join(evidence_parts)

        user_msg = (
            f"QUESTION:\n{state.user_query}\n\n"
            f"CONTEXT:\n{state.context}\n\n"
            f"{evidence_block}\n\n"
            f"Instructions:\n"
            f"- Use only the evidence above.\n"
            f"- If evidence is insufficient, say so.\n"
            f"- Keep reasoning grounded.\n"
            f"- Return structured JSON."
        )

        response = client.generate(
            system=system_prompt,
            user=user_msg,
            temperature=0,
        )

        state.tool_outputs["reasoning_response"] = getattr(response, "raw_text", "")
        state.tool_outputs["model_name"] = getattr(response, "model", None)
        state.tool_outputs["latency_s"] = getattr(response, "latency_s", None)
        return state