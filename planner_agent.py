from typing import Dict, List


class PlannerAgent:
    """
    Lightweight planning agent.
    Builds a step plan based on query keywords and context.
    """

    def build_plan(self, query: str, context: str = "") -> List[Dict]:
        q = f"{query} {context}".lower()
        plan: List[Dict] = []

        needs_image = any(x in q for x in ["image", "diagram", "screenshot", "figure", "chart"])
        needs_doc = any(x in q for x in ["document", "pdf", "csv", "table", "schema", "doc"])
        needs_sql = any(x in q for x in ["sql", "query", "table", "column", "schema"])

        if needs_doc:
            plan.append({"step": "parse_document", "agent": "tool_agent"})

        if needs_image:
            plan.append({"step": "analyze_image", "agent": "tool_agent"})

        plan.append({"step": "retrieve_context", "agent": "retrieval_agent"})

        if needs_sql:
            plan.append({"step": "reason_over_evidence", "agent": "executor_agent"})
            plan.append({"step": "verify_answer", "agent": "verifier_agent"})
        else:
            plan.append({"step": "reason_over_evidence", "agent": "executor_agent"})
            plan.append({"step": "verify_answer", "agent": "verifier_agent"})

        plan.append({"step": "produce_final_answer", "agent": "executor_agent"})
        return plan