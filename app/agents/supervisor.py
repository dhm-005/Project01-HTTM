import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

from app.core.agent_state import AgentState

WORKER_NODES = {"intake", "risk", "knowledge", "advisor", "critic"}
Q_TABLE_PATH = Path("app/rl/q_table.json")

# Ánh xạ hành động từ RL (0..5) sang tên node trong LangGraph
RL_ACTION_TO_NODE = {
    0: "intake",
    1: "risk",
    2: "knowledge",   # Truy xuất Neo4j chế độ hẹp
    3: "knowledge",   # Truy xuất Neo4j chế độ mở rộng
    4: "advisor",
    5: "end",
}


@lru_cache(maxsize=1)
def _load_q_table() -> Dict[str, list[float]]:
    q_table = json.loads(Q_TABLE_PATH.read_text(encoding="utf-8"))
    if not isinstance(q_table, dict):
        raise ValueError(f"Invalid Q-table format in {Q_TABLE_PATH}.")
    return q_table


def _encode_state_for_rl(state: AgentState) -> str:
    """Chuyển AgentState hiện tại thành chuỗi key 6 chiều khớp với SimState."""
    themes = state.get("theme") or []
    needs_risk = 1 if "DANH_GIA_NGUY_CO" in themes else 0
    patient_complete = 1 if state.get("patient_complete") else 0
    has_risk = 1 if state.get("risk") else 0

    evidence = state.get("evidence") or []
    if not evidence:
        evidence_level = 0
    elif len(evidence) >= 4 and not state.get("needs_more_evidence"):
        evidence_level = 2
    else:
        evidence_level = 1

    retrieval_rounds = min(state.get("retrieval_rounds", 0), 2)
    critique = state.get("critique") or {}
    critic_passed = 1 if critique.get("passed") else 0

    return f"{needs_risk}_{patient_complete}_{has_risk}_{evidence_level}_{retrieval_rounds}_{critic_passed}"


def _decide_next_node(state: AgentState) -> tuple[str, str]:
    trace = state.get("trace") or []

    # 1. Chống lặp vô hạn trong cùng 1 lượt hỏi
    last_intake_idx = max((i for i, node in enumerate(trace) if node == "intake"), default=0)
    if len(trace) - last_intake_idx >= 15:
        raise RuntimeError("Workflow exceeded the maximum step count.")

    # 2. Luôn chạy Intake đầu tiên ở mỗi lượt hỏi mới để bóc tách chỉ số & phân loại chủ đề
    prev_node = trace[-2] if len(trace) >= 2 else None
    if prev_node not in WORKER_NODES:
        return "intake", "new_turn_intake"

    themes = state.get("theme") or []

    # 3. Nếu Intake báo thiếu thông tin / đang chờ user bổ sung chỉ số -> dừng lại trả lời user
    if "KHONG_DU_THONG_TIN" in themes or state.get("awaiting_input"):
        return "end", "awaiting_user_input"
    if "DANH_GIA_NGUY_CO" in themes and not state.get("patient_complete"):
        return "end", "missing_required_fields"
    if state.get("final_answer") and not state.get("advice_draft"):
        return "end", "intake_answer"
    if "DANH_GIA_NGUY_CO" in themes and not state.get("risk"):
        return "risk", "risk_assessment_required"

    # 4. Nếu Advisor vừa sinh bản nháp mới và chưa qua Critic -> bắt buộc gửi Critic kiểm duyệt
    if state.get("advice_draft") and state.get("critique") is None:
        return "critic", "mandatory_critic_check"

    # 5. Nếu Critic từ chối nhưng đã đạt giới hạn 2 vòng sửa -> dừng để tránh lặp vô hạn
    critique = state.get("critique")
    if critique is not None:
        if not critique.get("passed") and state.get("revision_rounds", 0) >= 2:
            raise RuntimeError("Critic rejected the answer after the maximum revision rounds.")
        if critique.get("passed"):
            return "end", "answer_approved"
        if not state.get("evidence") and any(
            theme in themes for theme in ("BUA_AN", "VAN_DONG", "THAM_KHAM")
        ):
            return "advisor", "critic_rejected_without_evidence"

    non_risk_topic = any(
        theme in themes for theme in ("BUA_AN", "VAN_DONG", "THAM_KHAM")
    )
    if non_risk_topic and not state.get("evidence"):
        if state.get("retrieval_rounds", 0) == 0:
            return "knowledge", "non_risk_topic"
        if not state.get("advice_draft"):
            return "advisor", "non_risk_topic_without_evidence"

    # 6. Tra bảng Q-Table (RL Policy) để chọn hành động tối ưu
    state_key = _encode_state_for_rl(state)
    q_table = _load_q_table()
    if state_key not in q_table:
        rounds = state.get("retrieval_rounds", 0)
        if state.get("needs_more_evidence") and rounds < 2:
            fallback_node = "knowledge"
        elif not state.get("evidence") and rounds < 2 and (
            "DANH_GIA_NGUY_CO" in themes or non_risk_topic
        ):
            fallback_node = "knowledge"
        elif state.get("advice_draft"):
            critique = state.get("critique")
            fallback_node = (
                "critic" if critique is None
                else "advisor" if not critique.get("passed")
                else "end"
            )
        else:
            fallback_node = "advisor"
        return fallback_node, f"q_table_missing_fallback(state={state_key}, route={fallback_node})"

    q_values = q_table[state_key]
    if len(q_values) != len(RL_ACTION_TO_NODE):
        raise ValueError(f"Q-table state {state_key} has an invalid action count.")

    best_action = max(range(len(q_values)), key=lambda a: q_values[a])
    chosen_node = RL_ACTION_TO_NODE[best_action]

    if chosen_node == "risk" and not state.get("patient_complete"):
        raise RuntimeError("Q-table selected Risk before required patient data was complete.")
    if chosen_node == "intake":
        raise RuntimeError("Q-table selected Intake more than once in the same turn.")
    if chosen_node == "knowledge" and state.get("retrieval_rounds", 0) >= 2:
        raise RuntimeError("Q-table selected Knowledge after the retrieval limit.")

    return chosen_node, f"rl_q_table(state={state_key}, action={best_action})"


def supervisor_node(state: AgentState) -> Dict[str, Any]:
    started = time.perf_counter()
    next_node, policy_source = _decide_next_node(state)

    return {
        "trace": ["supervisor"],
        "steps": [
            {
                "agent": "Supervisor",
                "status": f"routing->{next_node} ({policy_source})",
                "time_ms": round((time.perf_counter() - started) * 1000, 2),
            }
        ],
    }


def route_after_supervisor(state: AgentState) -> str:
    next_node, _ = _decide_next_node(state)
    return next_node