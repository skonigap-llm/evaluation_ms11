from agent_state import AgentState, AgentStep
from agent_tools import retrieve_context


class MultiAgentOrchestrator:
    def __init__(
        self,
        planner,
        executor,
        verifier,
        retriever,
        memory,
        json_validator,
        sql_validator,
        doc_loader=None,
        image_processor=None,
    ):
        self.planner = planner
        self.executor = executor
        self.verifier = verifier
        self.retriever = retriever
        self.memory = memory
        self.json_validator = json_validator
        self.sql_validator = sql_validator
        self.doc_loader = doc_loader
        self.image_processor = image_processor

    def run(self, session_id: str, query: str, context: str, client, system_prompt: str):
        state = AgentState(session_id=session_id, user_query=query, context=context)
        state.plan = self.planner.build_plan(query, context)

        for idx, step in enumerate(state.plan, start=1):
            state.current_step = idx
            action = step["step"]
            output_data = {}

            if action == "parse_document":
                if self.doc_loader and context:
                    try:
                        parsed = self.doc_loader.load(context)
                    except Exception as e:
                        parsed = {"error": str(e)}
                else:
                    parsed = {"info": "No document loader or no document path/context provided"}
                state.tool_outputs["parsed_documents"] = parsed
                output_data = {"parsed_document": True}

            elif action == "analyze_image":
                if self.image_processor and context:
                    try:
                        img = self.image_processor.describe(context)
                    except Exception as e:
                        img = {"error": str(e)}
                else:
                    img = {"info": "No image processor or no image path/context provided"}
                state.tool_outputs["image_analysis"] = img
                output_data = {"image_analysis": True}

            elif action == "retrieve_context":
                retrieved = retrieve_context(self.retriever, f"{query}\n{context}")
                state.retrieved_items = retrieved
                output_data = {"retrieved_count": len(retrieved)}

            elif action == "reason_over_evidence":
                state = self.executor.execute_reasoning(state, client, system_prompt)
                output_data = {"reasoning_done": True}

            elif action == "verify_answer":
                state = self.verifier.verify(state, self.json_validator, self.sql_validator)
                output_data = state.tool_outputs.get("verification", {})

            elif action == "produce_final_answer":
                state.final_answer = {
                    "raw_text": state.tool_outputs.get("reasoning_response", ""),
                    "parsed": state.tool_outputs.get("parsed_answer_obj"),
                    "verification": state.tool_outputs.get("verification", {}),
                    "retrieved_count": len(state.retrieved_items),
                }
                state.done = True
                output_data = {"finalized": True}

            else:
                output_data = {"skipped": True}

            state.step_history.append(
                AgentStep(
                    step_id=idx,
                    agent=step["agent"],
                    action=action,
                    input_data={"query": query, "context": context},
                    output_data=output_data,
                    status="done",
                )
            )

            self.memory.save_state(state)

        return state