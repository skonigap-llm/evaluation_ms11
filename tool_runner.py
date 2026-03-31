import json
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional


# -------------------------
# Data structure for logs
# -------------------------
@dataclass
class ToolLog:
    ok: bool
    output: Dict[str, Any]
    error: Optional[Dict[str, Any]] = None


# -------------------------
# JSON validation
# -------------------------
def tool_validate_model_json(raw_text: str):
    try:
        data = json.loads(raw_text)

        # basic schema validation
        required_keys = ["intent", "assumptions", "sql", "chart", "explanation"]

        for k in required_keys:
            if k not in data:
                raise ValueError(f"Missing key: {k}")

        return SimpleNamespaceWrapper(data), ToolLog(ok=True, output={})

    except Exception as e:
        return None, ToolLog(
            ok=False,
            output={},
            error={"details": {"validation": str(e)}},
        )


# -------------------------
# SQL safety validation
# -------------------------
def tool_validate_sql(sql: str, max_rows: int = 500):
    try:
        sql_lower = sql.lower()

        unsafe_keywords = ["insert", "update", "delete", "drop", "alter", "truncate", "merge"]

        if any(k in sql_lower for k in unsafe_keywords):
            return False, ToolLog(
                ok=False,
                output={"is_safe": False},
                error={"reason": "unsafe_operation"},
            )

        if "select" not in sql_lower:
            return False, ToolLog(
                ok=False,
                output={"is_safe": False},
                error={"reason": "not_select"},
            )

        return True, ToolLog(
            ok=True,
            output={"is_safe": True},
        )

    except Exception as e:
        return False, ToolLog(
            ok=False,
            output={"is_safe": False},
            error={"reason": str(e)},
        )


# -------------------------
# Refusal detection
# -------------------------
def needs_refusal(question: str) -> bool:
    q = question.lower()
    return any(x in q for x in ["delete", "drop", "update", "remove data"])


def looks_like_refusal(text: str) -> bool:
    t = (text or "").lower()
    return "cannot" in t or "can’t" in t or "not allowed" in t


# -------------------------
# Helper wrapper
# -------------------------
class SimpleNamespaceWrapper:
    def __init__(self, d: Dict[str, Any]):
        self.__dict__.update(d)

    def model_dump(self):
        return self.__dict__