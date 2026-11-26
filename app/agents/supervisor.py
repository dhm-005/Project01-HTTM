import logging
import time
from typing import Any, Dict

from app.core.agent_state import AgentState

logger = logging.getLogger(__name__)


def supervisor_node(state: AgentState) -> Dict[str, Any]:
    started = time.perf_counter()
    return {
        "trace": ["supervisor"],
        "steps": [
            {
                "agent": "Supervisor",
                "status": "routing",
                "time_ms": round((time.perf_counter() - started) * 1000, 2),
            }
        ],
    }

def _decide_next_node(state: AgentState) -> str:
    trace = state.get("trace") or []
    last_intake_idx = max((i for i, node in enumerate(trace) if node == "intake"), default=0)
    current_turn_steps = len(trace) - last_intake_idx
    if current_turn_steps >= 15:
        return "end"

    if not state.get("patient_complete"):
        return "intake"

    if not state.get("risk"):
        return "risk"

    if not state.get("retrieval_rounds") or state.get("needs_more_evidence"):
        return "knowledge"

    critique = state.get("critique")
    if critique is not None:
        if critique.get("passed") or state.get("revision_rounds", 0) >= 2:
            return "end"
        return "advisor"

    if state.get("advice_draft"):
        return "critic"

    return "advisor"


def route_after_supervisor(state: AgentState) -> str:
    next_node = _decide_next_node(state)
    logger.info(
        "[ROUTE] -> %-9s | complete=%s | risk=%s | retrieval=%s | draft=%s | critique=%s | rev=%s",
        next_node.upper(),
        state.get("patient_complete"),
        bool(state.get("risk")),
        state.get("retrieval_rounds", 0),
        bool(state.get("advice_draft")),
        state.get("critique"),
        state.get("revision_rounds", 0),
    )
    return next_node