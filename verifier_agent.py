class VerifierAgent:
    """
    Verifies JSON structure, SQL safety, and grounding.
    """

    def verify(self, state, json_validator, sql_validator):
        raw = state.tool_outputs.get("reasoning_response", "")
        answer_obj, json_log = json_validator(raw)

        verification = {
            "json_ok": bool(json_log.ok),
            "sql_safe": None,
            "grounded": len(state.retrieved_items) > 0,
            "has_final_text": bool(raw.strip()),
        }

        if answer_obj and getattr(answer_obj, "sql", None):
            ok, sql_log = sql_validator(answer_obj.sql, max_rows=500)
            verification["sql_safe"] = bool(sql_log.ok and sql_log.output.get("is_safe"))
        else:
            verification["sql_safe"] = True

        state.tool_outputs["verification"] = verification
        state.tool_outputs["parsed_answer_obj"] = answer_obj.model_dump() if answer_obj else None
        return state