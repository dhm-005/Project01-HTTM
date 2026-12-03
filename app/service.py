import threading
from app.core.workflow import build_diabetes_graph


def format_response(state: dict) -> dict:
    body = (state.get("final_answer") or "").strip()
    if not body:
        raise ValueError("Workflow completed without an answer.")

    return {
        "answer": body,
        "advice_draft": state.get("advice_draft") or "",
        "patient": state.get("patient") or {},
        "risk": state.get("risk") or {},
        "evidence": state.get("evidence") or [],
    }

_graph = None
_graph_lock = threading.Lock()

def get_graph():
    global _graph
    if _graph is None:
        with _graph_lock:
            if _graph is None:
                _graph = build_diabetes_graph()
    return _graph