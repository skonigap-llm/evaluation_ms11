from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class AgentStep:
    step_id: int
    agent: str
    action: str
    input_data: Dict[str, Any]
    output_data: Dict[str, Any]
    status: str = "done"


@dataclass
class AgentState:
    session_id: str
    user_query: str
    context: str = ""
    plan: List[Dict[str, Any]] = field(default_factory=list)
    retrieved_items: List[Dict[str, Any]] = field(default_factory=list)
    tool_outputs: Dict[str, Any] = field(default_factory=dict)
    step_history: List[AgentStep] = field(default_factory=list)
    final_answer: Optional[Dict[str, Any]] = None
    current_step: int = 0
    done: bool = False