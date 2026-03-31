from typing import Dict, Optional
from agent_state import AgentState, AgentStep


class AgentMemory:
    """
    Simple in-memory session store.
    Can later be replaced with Redis, SQLite, or JSON file persistence.
    """

    def __init__(self):
        self._store: Dict[str, AgentState] = {}

    def save_state(self, state: AgentState) -> None:
        self._store[state.session_id] = state

    def load_state(self, session_id: str) -> Optional[AgentState]:
        return self._store.get(session_id)

    def append_step(self, state: AgentState, step: AgentStep) -> AgentState:
        state.step_history.append(step)
        self.save_state(state)
        return state

    def clear_state(self, session_id: str) -> None:
        if session_id in self._store:
            del self._store[session_id]